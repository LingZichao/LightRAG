import Textarea from '@/components/ui/Textarea'
import Input from '@/components/ui/Input'
import Button from '@/components/ui/Button'
import { useCallback, useEffect, useRef, useState } from 'react'
import { throttle } from '@/lib/utils'
import { agentChat, agentChatStream, Message } from '@/api/lightrag'
import { errorMessage } from '@/lib/utils'
import { useSettingsStore } from '@/stores/settings'
import { useDebounce } from '@/hooks/useDebounce'
import { ChatMessage, MessageWithError } from '@/components/retrieval/ChatMessage'
import { EraserIcon, SendIcon, CopyIcon, BotIcon, SearchIcon } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { toast } from 'sonner'
import { copyToClipboard } from '@/utils/clipboard'
import AgentSettings from '@/components/agent/AgentSettings'
import { cn } from '@/lib/utils'

// Helper function to generate unique IDs with browser compatibility
const generateUniqueId = () => {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `id-${Date.now()}-${Math.random().toString(36).substring(2, 9)}`;
};

// LaTeX completeness detection function
const detectLatexCompleteness = (content: string): boolean => {
  const blockLatexMatches = content.match(/\$\$/g) || []
  const hasUnclosedBlock = blockLatexMatches.length % 2 !== 0

  const contentWithoutBlocks = content.replace(/\$\$[\s\S]*?\$\$/g, '')
  const inlineLatexMatches = contentWithoutBlocks.match(/(?<!\$)\$(?!\$)/g) || []
  const hasUnclosedInline = inlineLatexMatches.length % 2 !== 0

  return !hasUnclosedBlock && !hasUnclosedInline
}

// Robust COT parsing function
const parseCOTContent = (content: string) => {
  const thinkStartTag = '<think>'
  const thinkEndTag = '</think>'

  const startMatches: number[] = []
  const endMatches: number[] = []

  let startIndex = 0
  while ((startIndex = content.indexOf(thinkStartTag, startIndex)) !== -1) {
    startMatches.push(startIndex)
    startIndex += thinkStartTag.length
  }

  let endIndex = 0
  while ((endIndex = content.indexOf(thinkEndTag, endIndex)) !== -1) {
    endMatches.push(endIndex)
    endIndex += thinkEndTag.length
  }

  const hasThinkStart = startMatches.length > 0
  const hasThinkEnd = endMatches.length > 0
  const isThinking = hasThinkStart && (startMatches.length > endMatches.length)

  let thinkingContent = ''
  let displayContent = content

  if (hasThinkStart) {
    if (hasThinkEnd && startMatches.length === endMatches.length) {
      const lastStartIndex = startMatches[startMatches.length - 1]
      const lastEndIndex = endMatches[endMatches.length - 1]

      if (lastEndIndex > lastStartIndex) {
        thinkingContent = content.substring(
          lastStartIndex + thinkStartTag.length,
          lastEndIndex
        ).trim()
        displayContent = content.substring(lastEndIndex + thinkEndTag.length).trim()
      }
    } else if (isThinking) {
      const lastStartIndex = startMatches[startMatches.length - 1]
      thinkingContent = content.substring(lastStartIndex + thinkStartTag.length)
      displayContent = ''
    }
  }

  return {
    isThinking,
    thinkingContent,
    displayContent,
    hasValidThinkBlock: hasThinkStart && hasThinkEnd && startMatches.length === endMatches.length
  }
}

// Tool call parsing
const parseToolCalls = (content: string) => {
  const toolCallRegex = /<tool_call>\s*({[\s\S]*?})\s*<\/tool_call>/g
  const toolCalls: Array<{ name: string; arguments: Record<string, any> }> = []
  let match

  while ((match = toolCallRegex.exec(content)) !== null) {
    try {
      const toolCall = JSON.parse(match[1])
      if (toolCall.name && toolCall.arguments) {
        toolCalls.push(toolCall)
      }
    } catch (e) {
      console.error('Failed to parse tool call:', match[1])
    }
  }

  return toolCalls
}

export default function AgentMode() {
  const { t } = useTranslation()
  const currentTab = useSettingsStore.use.currentTab()
  const isAgentTabActive = currentTab === 'agent'

  const [messages, setMessages] = useState<MessageWithError[]>(() => {
    try {
      const history = useSettingsStore.getState().agentHistory || []
      return history.map((msg, index) => {
        try {
          const msgWithError = msg as MessageWithError
          return {
            ...msg,
            id: msgWithError.id || `hist-${Date.now()}-${index}`,
            mermaidRendered: msgWithError.mermaidRendered ?? true,
            latexRendered: msgWithError.latexRendered ?? true,
            toolCalls: msgWithError.toolCalls || []
          }
        } catch (error) {
          console.error('Error processing message:', error)
          return {
            role: 'system',
            content: 'Error loading message',
            id: `error-${Date.now()}-${index}`,
            isError: true,
            mermaidRendered: true
          }
        }
      })
    } catch (error) {
      console.error('Error loading history:', error)
      return []
    }
  })

  const [inputValue, setInputValue] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [isRagLoading, setIsRagLoading] = useState(false)
  const [inputError, setInputError] = useState('')
  const inputRef = useRef<HTMLInputElement | HTMLTextAreaElement>(null)

  const hasMultipleLines = inputValue.includes('\n')

  const handleChange = useCallback((e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    setInputValue(e.target.value)
    if (inputError) setInputError('')
  }, [inputError])

  const adjustTextareaHeight = useCallback((element: HTMLTextAreaElement) => {
    requestAnimationFrame(() => {
      element.style.height = 'auto'
      element.style.height = Math.min(element.scrollHeight, 120) + 'px'
    })
  }, [])

  const scrollToBottom = useCallback(() => {
    programmaticScrollRef.current = true
    requestAnimationFrame(() => {
      if (messagesEndRef.current) {
        messagesEndRef.current.scrollIntoView({ behavior: 'auto' })
      }
    })
  }, [])

  const handleSubmit = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault()
      if (!inputValue.trim() || isLoading) return

      setInputError('')

      // Reset thinking timer state
      thinkingStartTime.current = null
      thinkingProcessed.current = false

      const userMessage: MessageWithError = {
        id: generateUniqueId(),
        content: inputValue,
        role: 'user'
      }

      const assistantMessage: MessageWithError = {
        id: generateUniqueId(),
        content: '',
        role: 'assistant',
        mermaidRendered: false,
        latexRendered: false,
        thinkingTime: null,
        thinkingContent: undefined,
        displayContent: undefined,
        isThinking: false,
        toolCalls: [],
        knowledgeBaseOverview: undefined,
        isRagLoading: false
      }
      let ragToolHintShown = false

      const prevMessages = [...messages]
      setMessages([...prevMessages, userMessage, assistantMessage])

      shouldFollowScrollRef.current = true
      isReceivingResponseRef.current = true

      setTimeout(() => {
        scrollToBottom()
      }, 0)

      setInputValue('')
      setIsLoading(true)

      if (inputRef.current && 'style' in inputRef.current) {
        inputRef.current.style.height = '40px'
      }

      const updateAssistantMessage = (chunk: string, isError?: boolean) => {
        assistantMessage.content += chunk

        // Start thinking timer on first sight of think tag
        if (assistantMessage.content.includes('<think>') && !thinkingStartTime.current) {
          thinkingStartTime.current = Date.now()
        }

        // Check for RAG tool calls
        const toolCalls = parseToolCalls(assistantMessage.content)
        if (toolCalls.length > 0) {
          assistantMessage.toolCalls = toolCalls
          const hasRagCall = toolCalls.some(tc => tc.name === 'rag_search')
          if (hasRagCall && !assistantMessage.isRagLoading) {
            assistantMessage.isRagLoading = true
            setIsRagLoading(true)
          }
        }

        const cotResult = parseCOTContent(assistantMessage.content)
        assistantMessage.isThinking = cotResult.isThinking

        if (cotResult.hasValidThinkBlock && !thinkingProcessed.current) {
          if (thinkingStartTime.current && !assistantMessage.thinkingTime) {
            const duration = (Date.now() - thinkingStartTime.current) / 1000
            assistantMessage.thinkingTime = parseFloat(duration.toFixed(2))
          }
          thinkingProcessed.current = true
        }

        assistantMessage.thinkingContent = cotResult.thinkingContent
        if (cotResult.isThinking) {
          assistantMessage.displayContent = ''
        } else {
          assistantMessage.displayContent = cotResult.displayContent || assistantMessage.content
        }

        // Detect mermaid
        const mermaidBlockRegex = /```mermaid\s+([\s\S]+?)```/g
        let mermaidRendered = false
        let match
        while ((match = mermaidBlockRegex.exec(assistantMessage.content)) !== null) {
          if (match[1] && match[1].trim().length > 10) {
            mermaidRendered = true
            break
          }
        }
        assistantMessage.mermaidRendered = mermaidRendered

        // Detect LaTeX
        const latexRendered = detectLatexCompleteness(assistantMessage.content)
        assistantMessage.latexRendered = latexRendered

        setMessages((prev) => {
          const newMessages = [...prev]
          const lastMessage = newMessages[newMessages.length - 1]
          if (lastMessage && lastMessage.id === assistantMessage.id) {
            Object.assign(lastMessage, {
              content: assistantMessage.content,
              thinkingContent: assistantMessage.thinkingContent,
              displayContent: assistantMessage.displayContent,
              isThinking: assistantMessage.isThinking,
              isError: isError,
              mermaidRendered: assistantMessage.mermaidRendered,
              latexRendered: assistantMessage.latexRendered,
              thinkingTime: assistantMessage.thinkingTime,
              toolCalls: assistantMessage.toolCalls,
              knowledgeBaseOverview: assistantMessage.knowledgeBaseOverview,
              isRagLoading: assistantMessage.isRagLoading
            })
          }
          return newMessages
        })

        if (shouldFollowScrollRef.current) {
          setTimeout(() => {
            scrollToBottom()
          }, 30)
        }
      }

      const handleToolCalls = (toolCalls: Array<{ name: string; arguments: Record<string, any>, knowledge_base_overview?: string }>) => {
        const hasRagCall = toolCalls.some(tc => tc.name === 'rag_search')
        if (!hasRagCall) {
          return
        }

        // Extract knowledge base overview from RAG tool call
        const ragToolCall = toolCalls.find(tc => tc.name === 'rag_search')
        if (ragToolCall?.knowledge_base_overview) {
          assistantMessage.knowledgeBaseOverview = ragToolCall.knowledge_base_overview
        }

        if (!assistantMessage.isRagLoading) {
          assistantMessage.isRagLoading = true
          setIsRagLoading(true)
        }

        if (!ragToolHintShown) {
          ragToolHintShown = true
          const hint = `\n\n🔎 ${t('agentPanel.ragSearching', 'Searching knowledge base...')}\n\n`
          updateAssistantMessage(hint)
        }
      }

      const state = useSettingsStore.getState()
      const agentSettings = state.agentSettings

      // Build conversation history
      const historyMessages: Message[] = prevMessages
        .filter((m) => m.isError !== true && m.role !== 'system')
        .slice(-agentSettings.max_history_turns * 2)
        .map((m) => ({
          role: m.role,
          content: m.content,
          thinkingContent: m.thinkingContent,
          displayContent: m.displayContent
        }))

      const chatParams = {
        query: inputValue,
        system_prompt: agentSettings.system_prompt,
        auto_rag: agentSettings.auto_rag,
        conversation_history: historyMessages,
        stream: true
      }

      try {
        if (state.querySettings.stream) {
          let errorMessage = ''
          await agentChatStream(
            chatParams,
            updateAssistantMessage,
            (error) => {
              errorMessage += error
            },
            handleToolCalls
          )
          if (errorMessage) {
            if (assistantMessage.content) {
              errorMessage = assistantMessage.content + '\n' + errorMessage
            }
            updateAssistantMessage(errorMessage, true)
          }
        } else {
          const response = await agentChat(chatParams)
          const hasRagCall = Boolean(response.tool_calls?.some(tc => tc.name === 'rag_search'))
          if (hasRagCall) {
            updateAssistantMessage(`\n\n🔎 ${t('agentPanel.ragSearching', 'Searching knowledge base...')}\n\n`)
          }
          updateAssistantMessage(response.response)
        }
      } catch (err) {
        updateAssistantMessage(`${t('agentPanel.chat.error')}\n${errorMessage(err)}`, true)
      } finally {
        setIsLoading(false)
        setIsRagLoading(false)
        isReceivingResponseRef.current = false

        // Final COT state validation
        try {
          const finalCotResult = parseCOTContent(assistantMessage.content)
          assistantMessage.isThinking = false
          assistantMessage.isRagLoading = false

          if (finalCotResult.hasValidThinkBlock && thinkingStartTime.current && !assistantMessage.thinkingTime) {
            const duration = (Date.now() - thinkingStartTime.current) / 1000
            assistantMessage.thinkingTime = parseFloat(duration.toFixed(2))
          }

          if (finalCotResult.displayContent !== undefined) {
            assistantMessage.displayContent = finalCotResult.displayContent
          }
        } catch (error) {
          console.error('Error in final COT state validation:', error)
          assistantMessage.isThinking = false
          assistantMessage.isRagLoading = false
        } finally {
          thinkingStartTime.current = null
        }

        // Save history
        try {
          useSettingsStore
            .getState()
            .setAgentHistory([...prevMessages, userMessage, assistantMessage])
        } catch (error) {
          console.error('Error saving agent history:', error)
        }
      }
    },
    [inputValue, isLoading, messages, setMessages, t, scrollToBottom]
  )

  const handleKeyDown = useCallback((e: React.KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && e.shiftKey) {
      e.preventDefault()
      const target = e.target as HTMLInputElement | HTMLTextAreaElement
      const start = target.selectionStart || 0
      const end = target.selectionEnd || 0
      const newValue = inputValue.slice(0, start) + '\n' + inputValue.slice(end)
      setInputValue(newValue)

      setTimeout(() => {
        if (target.setSelectionRange) {
          target.setSelectionRange(start + 1, start + 1)
        }
        if (inputRef.current && inputRef.current.tagName === 'TEXTAREA') {
          adjustTextareaHeight(inputRef.current as HTMLTextAreaElement)
        }
      }, 0)
    } else if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSubmit(e as any)
    }
  }, [inputValue, handleSubmit, adjustTextareaHeight])

  const handlePaste = useCallback((e: React.ClipboardEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    const pastedText = e.clipboardData.getData('text')
    if (pastedText.includes('\n')) {
      e.preventDefault()
      const target = e.target as HTMLInputElement | HTMLTextAreaElement
      const start = target.selectionStart || 0
      const end = target.selectionEnd || 0
      const newValue = inputValue.slice(0, start) + pastedText + inputValue.slice(end)
      setInputValue(newValue)

      setTimeout(() => {
        if (inputRef.current && inputRef.current.setSelectionRange) {
          const newCursorPosition = start + pastedText.length
          inputRef.current.setSelectionRange(newCursorPosition, newCursorPosition)
        }
      }, 0)
    }
  }, [inputValue])

  useEffect(() => {
    if (inputRef.current) {
      const currentElement = inputRef.current
      const cursorPosition = currentElement.selectionStart || inputValue.length
      requestAnimationFrame(() => {
        currentElement.focus()
        if (currentElement.setSelectionRange) {
          currentElement.setSelectionRange(cursorPosition, cursorPosition)
        }
      })
    }
  }, [hasMultipleLines, inputValue.length])

  useEffect(() => {
    if (hasMultipleLines && inputRef.current && inputRef.current.tagName === 'TEXTAREA') {
      adjustTextareaHeight(inputRef.current as HTMLTextAreaElement)
    }
  }, [hasMultipleLines, inputValue, adjustTextareaHeight])

  const shouldFollowScrollRef = useRef(true)
  const thinkingStartTime = useRef<number | null>(null)
  const thinkingProcessed = useRef(false)
  const isFormInteractionRef = useRef(false)
  const programmaticScrollRef = useRef(false)
  const isReceivingResponseRef = useRef(false)
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const messagesContainerRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    return () => {
      if (thinkingStartTime.current) {
        thinkingStartTime.current = null;
      }
    };
  }, []);

  useEffect(() => {
    const container = messagesContainerRef.current;
    if (!container) return;

    const handleWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaY) > 10 && !isFormInteractionRef.current) {
        shouldFollowScrollRef.current = false;
      }
    };

    const handleScroll = throttle(() => {
      if (programmaticScrollRef.current) {
        programmaticScrollRef.current = false;
        return;
      }

      const container = messagesContainerRef.current;
      if (container) {
        const isAtBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 20;
        if (isAtBottom) {
          shouldFollowScrollRef.current = true;
        } else if (!isFormInteractionRef.current && !isReceivingResponseRef.current) {
          shouldFollowScrollRef.current = false;
        }
      }
    }, 30);

    container.addEventListener('wheel', handleWheel as EventListener);
    container.addEventListener('scroll', handleScroll as EventListener);

    return () => {
      container.removeEventListener('wheel', handleWheel as EventListener);
      container.removeEventListener('scroll', handleScroll as EventListener);
    };
  }, []);

  useEffect(() => {
    const form = document.querySelector('form');
    if (!form) return;

    const handleFormMouseDown = () => {
      isFormInteractionRef.current = true;
      setTimeout(() => {
        isFormInteractionRef.current = false;
      }, 500);
    };

    form.addEventListener('mousedown', handleFormMouseDown);
    return () => {
      form.removeEventListener('mousedown', handleFormMouseDown);
    };
  }, []);

  const debouncedMessages = useDebounce(messages, 150)
  useEffect(() => {
    if (shouldFollowScrollRef.current) {
      scrollToBottom()
    }
  }, [debouncedMessages, scrollToBottom])

  const clearMessages = useCallback(() => {
    setMessages([])
    useSettingsStore.getState().setAgentHistory([])
  }, [setMessages])

  const handleCopyMessage = useCallback(async (message: MessageWithError) => {
    let contentToCopy = '';

    if (message.role === 'user') {
      contentToCopy = message.content || '';
    } else {
      const finalDisplayContent = message.displayContent !== undefined
        ? message.displayContent
        : (message.content || '');
      contentToCopy = finalDisplayContent;
    }

    if (!contentToCopy.trim()) {
      toast.error(t('agentPanel.chatMessage.copyEmpty', 'No content to copy'));
      return;
    }

    try {
      const result = await copyToClipboard(contentToCopy);
      if (result.success) {
        toast.success(t('agentPanel.chatMessage.copySuccess', 'Content copied to clipboard'));
      } else {
        toast.error(t('agentPanel.chatMessage.copyFailed', 'Failed to copy content'));
      }
    } catch (err) {
      console.error('Clipboard operation failed:', err);
      toast.error(t('agentPanel.chatMessage.copyError', 'Copy operation failed'));
    }
  }, [t])

  return (
    <div className="flex size-full gap-2 px-2 pb-12 overflow-hidden">
      <div className="flex grow flex-col gap-4">
        {/* Header with status */}
        <div className="flex items-center justify-between px-2 py-1 border-b border-border/40">
          <div className="flex items-center gap-2">
            <BotIcon className="size-5 text-emerald-500" />
            <span className="font-medium">{t('agentPanel.title', 'Agent Mode')}</span>
          </div>
          <div className="flex items-center gap-3">
            {isRagLoading && (
              <div className="flex items-center gap-1 text-xs text-amber-600 dark:text-amber-400">
                <SearchIcon className="size-3 animate-pulse" />
                <span>{t('agentPanel.ragSearching', 'Searching knowledge base...')}</span>
              </div>
            )}
            <div className={cn(
              "flex items-center gap-1 text-xs",
              messages.length > 0 ? "text-emerald-600 dark:text-emerald-400" : "text-muted-foreground"
            )}>
              <span>{t('agentPanel.messages', '{{count}} messages', { count: messages.length })}</span>
            </div>
          </div>
        </div>

        <div className="relative grow">
          <div
            ref={messagesContainerRef}
            className="bg-primary-foreground/60 absolute inset-0 flex flex-col overflow-auto rounded-lg border p-2"
            onClick={() => {
              if (shouldFollowScrollRef.current) {
                shouldFollowScrollRef.current = false;
              }
            }}
          >
            <div className="flex min-h-0 flex-1 flex-col gap-2">
              {messages.length === 0 ? (
                <div className="text-muted-foreground flex h-full items-center justify-center text-lg flex-col gap-4">
                  <BotIcon className="size-12 text-emerald-400/50" />
                  <div className="text-center">
                    <p>{t('agentPanel.startPrompt', 'Start a conversation with the Agent')}</p>
                    <p className="text-sm text-muted-foreground mt-2">
                      {t('agentPanel.startHint', 'The Agent can use RAG tools to retrieve information when needed')}
                    </p>
                  </div>
                </div>
              ) : (
                messages.map((message) => {
                  return (
                    <div
                      key={message.id}
                      className={`flex ${message.role === 'user' ? 'justify-end' : 'justify-start'} items-end gap-2`}
                    >
                      {message.role === 'user' && (
                        <Button
                          onClick={() => handleCopyMessage(message)}
                          className="mb-2 size-6 rounded-md opacity-60 transition-opacity hover:opacity-100 shrink-0"
                          tooltip={t('agentPanel.chatMessage.copyTooltip')}
                          variant="ghost"
                          size="icon"
                        >
                          <CopyIcon className="size-4" />
                        </Button>
                      )}
                      <ChatMessage 
                        message={message} 
                        isTabActive={isAgentTabActive}
                        showToolCalls={true}
                      />
                      {message.role === 'assistant' && (
                        <Button
                          onClick={() => handleCopyMessage(message)}
                          className="mb-2 size-6 rounded-md opacity-60 transition-opacity hover:opacity-100 shrink-0"
                          tooltip={t('agentPanel.chatMessage.copyTooltip')}
                          variant="ghost"
                          size="icon"
                        >
                          <CopyIcon className="size-4" />
                        </Button>
                      )}
                    </div>
                  );
                })
              )}
              <div ref={messagesEndRef} className="pb-1" />
            </div>
          </div>
        </div>

        <form
          onSubmit={handleSubmit}
          className="flex shrink-0 items-center gap-2"
          autoComplete="on"
          method="post"
          action="#"
          role="search"
        >
          <input type="submit" style={{ display: 'none' }} tabIndex={-1} />
          <Button
            type="button"
            variant="outline"
            onClick={clearMessages}
            disabled={isLoading}
            size="sm"
          >
            <EraserIcon />
            {t('agentPanel.chat.clear')}
          </Button>
          <div className="flex-1 relative">
            <label htmlFor="agent-input" className="sr-only">
              {t('agentPanel.chat.placeholder')}
            </label>
            {hasMultipleLines ? (
              <Textarea
                ref={inputRef as React.RefObject<HTMLTextAreaElement>}
                id="agent-input"
                autoComplete="on"
                className="w-full min-h-[40px] max-h-[120px] overflow-y-auto"
                value={inputValue}
                onChange={handleChange}
                onKeyDown={handleKeyDown}
                onPaste={handlePaste}
                placeholder={t('agentPanel.chat.placeholder')}
                disabled={isLoading}
                rows={1}
                style={{
                  resize: 'none',
                  height: 'auto',
                  minHeight: '40px',
                  maxHeight: '120px'
                }}
                onInput={(e: React.FormEvent<HTMLTextAreaElement>) => {
                  const target = e.target as HTMLTextAreaElement
                  requestAnimationFrame(() => {
                    target.style.height = 'auto'
                    target.style.height = Math.min(target.scrollHeight, 120) + 'px'
                  })
                }}
              />
            ) : (
              <Input
                ref={inputRef as React.RefObject<HTMLInputElement>}
                id="agent-input"
                autoComplete="on"
                className="w-full"
                value={inputValue}
                onChange={handleChange}
                onKeyDown={handleKeyDown}
                onPaste={handlePaste}
                placeholder={t('agentPanel.chat.placeholder')}
                disabled={isLoading}
              />
            )}
            {inputError && (
              <div className="absolute left-0 top-full mt-1 text-xs text-red-500">{inputError}</div>
            )}
          </div>
          <Button type="submit" variant="default" disabled={isLoading} size="sm">
            <SendIcon />
            {t('agentPanel.chat.send')}
          </Button>
        </form>
      </div>
      <AgentSettings />
    </div>
  )
}
