"""
This module contains all agent-related routes for the LightRAG API.
Agent mode provides conversational AI with selective RAG tool usage.
"""

import json
import os
from typing import Any, Dict, List, Literal, Optional, cast
from fastapi import APIRouter, Depends, HTTPException
from lightrag.api.utils_api import get_combined_auth_dependency
from lightrag.base import QueryParam
from lightrag.llm.openai import create_openai_async_client
from lightrag.utils import logger
from pydantic import BaseModel, Field

router = APIRouter(tags=["agent"])


class AgentChatRequest(BaseModel):
    """Request model for agent chat"""
    query: str = Field(
        min_length=1,
        description="The user query or message",
    )

    system_prompt: Optional[str] = Field(
        default="You are a helpful AI assistant. You can use the RAG tool to retrieve information when needed.",
        description="System prompt to define the agent's behavior",
    )

    auto_rag: bool = Field(
        default=True,
        description="If True, the agent can automatically use RAG when needed",
    )

    conversation_history: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Previous conversation history for context maintenance",
    )

    stream: bool = Field(
        default=True,
        description="If True, enables streaming output",
    )


class AgentChatResponse(BaseModel):
    """Response model for agent chat"""
    response: str = Field(
        description="The agent's response",
    )
    tool_calls: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="List of tool calls made by the agent (if any)",
    )


class StreamChunkResponse(BaseModel):
    """Response model for streaming chunks in NDJSON format"""
    response: Optional[str] = Field(
        default=None, description="Response content chunk"
    )
    tool_calls: Optional[List[Dict[str, Any]]] = Field(
        default=None, description="Tool calls made by the agent"
    )
    error: Optional[str] = Field(
        default=None, description="Error message if processing fails"
    )


RAG_SEARCH_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "rag_search",
        "description": "Search LightRAG knowledge base when answering requires repository or indexed knowledge.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query for RAG retrieval",
                },
                "mode": {
                    "type": "string",
                    "enum": ["local", "global", "hybrid", "naive", "mix"],
                    "description": "RAG retrieval mode, default is mix",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Top K results for retrieval",
                },
            },
            "required": ["query"],
        },
    },
}


def _normalize_messages(
    system_prompt: Optional[str], conversation_history: List[Dict[str, Any]], query: str
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    for msg in conversation_history:
        role = msg.get("role")
        content = msg.get("content")
        if role in {"user", "assistant", "system"} and isinstance(content, str):
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": query})
    return messages


def _tool_call_to_dict(tool_call: Any) -> Dict[str, Any]:
    function_name = None
    function_arguments = "{}"

    function_obj = getattr(tool_call, "function", None)
    if function_obj is not None:
        function_name = getattr(function_obj, "name", None)
        function_arguments = getattr(function_obj, "arguments", "{}") or "{}"

    return {
        "id": getattr(tool_call, "id", ""),
        "type": getattr(tool_call, "type", "function"),
        "function": {
            "name": function_name,
            "arguments": function_arguments,
        },
    }


def _assistant_message_to_dict(message: Any) -> Dict[str, Any]:
    content = getattr(message, "content", None)
    tool_calls = getattr(message, "tool_calls", None)
    payload: Dict[str, Any] = {
        "role": "assistant",
        "content": content if isinstance(content, str) else "",
    }
    if tool_calls:
        payload["tool_calls"] = [_tool_call_to_dict(tool_call) for tool_call in tool_calls]
    return payload


async def _run_rag_search_tool(
    rag,
    arguments: Dict[str, Any],
    conversation_history: List[Dict[str, Any]],
    system_prompt: Optional[str],
) -> Dict[str, Any]:
    query = str(arguments.get("query", "")).strip()
    if not query:
        return {"error": "Missing required argument: query"}

    mode = str(arguments.get("mode", "mix")).strip().lower() or "mix"
    if mode not in {"local", "global", "hybrid", "naive", "mix"}:
        mode = "mix"

    top_k_raw = arguments.get("top_k")
    try:
        top_k = int(top_k_raw) if top_k_raw is not None else None
    except (TypeError, ValueError):
        top_k = None

    valid_mode = cast(Literal["local", "global", "hybrid", "naive", "mix"], mode)

    param = QueryParam(
        mode=valid_mode,
        stream=False,
        conversation_history=conversation_history,
    )
    if top_k is not None and top_k > 0:
        param.top_k = top_k

    result = await rag.aquery_llm(query, param=param, system_prompt=system_prompt)
    llm_response = result.get("llm_response", {})
    references = result.get("data", {}).get("references", [])

    # Automatically provide a concise overview of what the current knowledge base can answer
    kb_overview_param = QueryParam(
        mode="mix",
        stream=False,
        conversation_history=[],
    )
    kb_overview_result = await rag.aquery_llm(
        "Summarize what topics and document knowledge are currently queryable in this knowledge base. "
        "Return a concise bullet-style overview.",
        param=kb_overview_param,
        system_prompt=system_prompt,
    )
    kb_overview = kb_overview_result.get("llm_response", {}).get("content", "")

    return {
        "tool": "rag_search",
        "arguments": arguments,
        "query": query,
        "mode": mode,
        "answer": llm_response.get("content", ""),
        "references": references,
        "knowledge_base_overview": kb_overview,
    }


async def _chat_completion_with_tools(rag, messages: List[Dict[str, Any]]) -> Any:
    model_name = getattr(rag, "llm_model_name", "gpt-4o-mini")
    base_url = os.getenv("LLM_BINDING_HOST") or os.getenv("OPENAI_API_BASE")
    api_key = (
        os.getenv("LLM_BINDING_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("DASHSCOPE_API_KEY")
    )

    client = create_openai_async_client(api_key=api_key, base_url=base_url)
    try:
        completion = await client.chat.completions.create(
            model=model_name,
            messages=cast(Any, messages),
            tools=cast(Any, [RAG_SEARCH_TOOL]),
            tool_choice=cast(Any, "auto"),
        )
        return completion.choices[0].message
    finally:
        await client.close()


async def _run_agent_tool_loop(
    rag,
    query: str,
    system_prompt: Optional[str],
    conversation_history: List[Dict[str, Any]],
    max_rounds: int = 4,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    messages = _normalize_messages(system_prompt, conversation_history, query)
    executed_tool_calls: List[Dict[str, Any]] = []

    for _ in range(max_rounds):
        assistant_message = await _chat_completion_with_tools(rag, messages)

        tool_calls = getattr(assistant_message, "tool_calls", None)
        if not tool_calls:
            return messages, executed_tool_calls

        messages.append(_assistant_message_to_dict(assistant_message))

        for tool_call in tool_calls:
            call_name = getattr(getattr(tool_call, "function", None), "name", "")
            call_arguments = getattr(
                getattr(tool_call, "function", None), "arguments", "{}"
            )
            try:
                parsed_arguments = json.loads(call_arguments) if call_arguments else {}
            except json.JSONDecodeError:
                parsed_arguments = {}

            if call_name != "rag_search":
                tool_payload = {"error": f"Unsupported tool: {call_name}"}
            else:
                tool_payload = await _run_rag_search_tool(
                    rag=rag,
                    arguments=parsed_arguments,
                    conversation_history=conversation_history,
                    system_prompt=system_prompt,
                )
                # Include knowledge_base_overview in tool calls for frontend display
                tool_call_with_kb = {
                    "name": call_name,
                    "arguments": parsed_arguments,
                    "knowledge_base_overview": tool_payload.get("knowledge_base_overview", "")
                }
                executed_tool_calls.append(tool_call_with_kb)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": getattr(tool_call, "id", ""),
                    "content": json.dumps(tool_payload, ensure_ascii=False),
                }
            )

    return messages, executed_tool_calls


async def _generate_final_answer(
    rag,
    query: str,
    messages: List[Dict[str, Any]],
    stream: bool,
) -> Any:
    return await rag.llm_model_func(
        query,
        stream=stream,
        enable_cot=True,
        messages=messages,
    )


def create_agent_routes(rag, api_key: Optional[str] = None):
    combined_auth = get_combined_auth_dependency(api_key)

    @router.post(
        "/agent/chat",
        response_model=AgentChatResponse,
        dependencies=[Depends(combined_auth)],
        responses={
            200: {
                "description": "Successful agent chat response",
                "content": {
                    "application/json": {
                        "schema": {
                            "type": "object",
                            "properties": {
                                "response": {
                                    "type": "string",
                                    "description": "The agent's response",
                                },
                                "tool_calls": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "name": {"type": "string"},
                                            "arguments": {"type": "object"},
                                        },
                                    },
                                    "description": "Tool calls made by the agent",
                                },
                            },
                            "required": ["response"],
                        },
                    }
                },
            },
            400: {
                "description": "Bad Request - Invalid input parameters",
            },
            500: {
                "description": "Internal Server Error - Agent processing failed",
            },
        },
    )
    async def agent_chat(request: AgentChatRequest):
        """
        Agent chat endpoint with non-streaming response.

        This endpoint provides conversational AI capabilities with the ability to
        intelligently use RAG tools when needed. Unlike the query endpoints,
        agent mode maintains conversation context across multiple turns.

        **Features:**
        - Multi-turn conversation with context maintenance
        - Intelligent RAG tool usage (when auto_rag is enabled)
        - Customizable system prompt for different agent personas

        **Usage Example:**
        ```json
        {
            "query": "What can you tell me about machine learning?",
            "system_prompt": "You are an expert in AI and machine learning.",
            "auto_rag": true,
            "conversation_history": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi! How can I help you?"}
            ],
            "stream": false
        }
        ```

        Args:
            request: The agent chat request containing query and configuration

        Returns:
            AgentChatResponse: The agent's response with optional tool call information

        Raises:
            HTTPException: If processing fails
        """
        try:
            if request.auto_rag:
                try:
                    final_messages, tool_calls = await _run_agent_tool_loop(
                        rag=rag,
                        query=request.query,
                        system_prompt=request.system_prompt,
                        conversation_history=request.conversation_history,
                    )

                    final_response = await _generate_final_answer(
                        rag=rag,
                        query=request.query,
                        messages=final_messages,
                        stream=False,
                    )

                    return AgentChatResponse(
                        response=final_response if isinstance(final_response, str) else "",
                        tool_calls=tool_calls or None,
                    )
                except Exception as tool_error:
                    logger.warning(
                        f"Agent tool-call path failed, fallback to legacy rag path: {tool_error}"
                    )

            messages = _normalize_messages(
                request.system_prompt, request.conversation_history, request.query
            )
            param = QueryParam(
                mode="bypass",
                stream=False,
                conversation_history=messages[:-1] if len(messages) > 1 else [],
            )

            result = await rag.aquery_llm(request.query, param=param)
            llm_response = result.get("llm_response", {})
            response_content = llm_response.get("content", "")

            return AgentChatResponse(
                response=response_content,
                tool_calls=None,
            )

        except Exception as e:
            logger.error(f"Error in agent chat: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    @router.post(
        "/agent/chat/stream",
        dependencies=[Depends(combined_auth)],
        responses={
            200: {
                "description": "Streaming agent chat response",
                "content": {
                    "application/x-ndjson": {
                        "schema": {
                            "type": "string",
                            "format": "ndjson",
                            "description": "Newline-delimited JSON format",
                            "example": '{"response": "Let me"}\n{"response": " search"}\n{"response": " for that..."}',
                        },
                    }
                },
            },
        },
    )
    async def agent_chat_stream(request: AgentChatRequest):
        """
        Agent chat endpoint with streaming response.

        Provides the same functionality as /agent/chat but with real-time
        streaming output for better user experience.

        **Usage Example:**
        ```json
        {
            "query": "Explain neural networks",
            "system_prompt": "You are a helpful AI tutor.",
            "auto_rag": true,
            "conversation_history": [],
            "stream": true
        }
        ```

        Args:
            request: The agent chat request

        Returns:
            StreamingResponse: NDJSON stream of response chunks
        """
        try:
            from fastapi.responses import StreamingResponse

            messages = _normalize_messages(
                request.system_prompt, request.conversation_history, request.query
            )

            async def stream_generator():
                try:
                    if request.auto_rag:
                        try:
                            final_messages, tool_calls = await _run_agent_tool_loop(
                                rag=rag,
                                query=request.query,
                                system_prompt=request.system_prompt,
                                conversation_history=request.conversation_history,
                            )

                            if tool_calls:
                                yield f'{json.dumps({"tool_calls": tool_calls}, ensure_ascii=False)}\n'

                            final_stream = await _generate_final_answer(
                                rag=rag,
                                query=request.query,
                                messages=final_messages,
                                stream=True,
                            )

                            if isinstance(final_stream, str):
                                if final_stream:
                                    yield f'{json.dumps({"response": final_stream}, ensure_ascii=False)}\n'
                            else:
                                async for chunk in final_stream:
                                    if chunk:
                                        yield f'{json.dumps({"response": chunk}, ensure_ascii=False)}\n'
                            return
                        except Exception as tool_error:
                            logger.warning(
                                f"Agent stream tool-call path failed, fallback to bypass stream: {tool_error}"
                            )

                    param = QueryParam(
                        mode="bypass",
                        stream=True,
                        conversation_history=messages[:-1] if len(messages) > 1 else [],
                    )

                    result = await rag.aquery_llm(request.query, param=param)
                    llm_response = result.get("llm_response", {})
                    response_stream = llm_response.get("response_iterator")

                    if response_stream:
                        async for chunk in response_stream:
                            if chunk:
                                yield f'{json.dumps({"response": chunk}, ensure_ascii=False)}\n'

                except Exception as e:
                    logger.error(f"Streaming error in agent chat: {str(e)}")
                    yield f'{json.dumps({"error": str(e)})}\n'

            return StreamingResponse(
                stream_generator(),
                media_type="application/x-ndjson",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "Content-Type": "application/x-ndjson",
                    "X-Accel-Buffering": "no",
                },
            )

        except Exception as e:
            logger.error(f"Error in agent chat stream: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))

    return router
