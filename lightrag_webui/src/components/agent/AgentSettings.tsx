import { useCallback, useMemo } from 'react'
import Textarea from '@/components/ui/Textarea'
import Input from '@/components/ui/Input'
import Checkbox from '@/components/ui/Checkbox'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card'
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/Tooltip'
import { useSettingsStore } from '@/stores/settings'
import { useTranslation } from 'react-i18next'
import { RotateCcw } from 'lucide-react'

export default function AgentSettings() {
  const { t } = useTranslation()
  const agentSettings = useSettingsStore((state) => state.agentSettings)

  const handleChange = useCallback((key: keyof typeof agentSettings, value: any) => {
    useSettingsStore.getState().updateAgentSettings({ [key]: value })
  }, [])

  // Default values for reset functionality
  const defaultValues = useMemo(() => ({
    system_prompt: 'You are a helpful AI assistant. You can use the RAG tool to retrieve information when needed.',
    auto_rag: true,
    max_history_turns: 10
  }), [])

  const handleReset = useCallback((key: keyof typeof defaultValues) => {
    handleChange(key, defaultValues[key])
  }, [handleChange, defaultValues])

  // Reset button component
  const ResetButton = ({ onClick, title }: { onClick: () => void; title: string }) => (
    <TooltipProvider>
      <Tooltip>
        <TooltipTrigger asChild>
          <button
            type="button"
            onClick={onClick}
            className="mr-1 p-1 rounded hover:bg-gray-100 dark:hover:bg-gray-800 transition-colors"
            title={title}
          >
            <RotateCcw className="h-3 w-3 text-gray-500 hover:text-gray-700 dark:text-gray-400 dark:hover:text-gray-200" />
          </button>
        </TooltipTrigger>
        <TooltipContent side="left">
          <p>{title}</p>
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  )

  return (
    <Card className="flex shrink-0 flex-col w-[280px]">
      <CardHeader className="px-4 pt-4 pb-2">
        <CardTitle>{t('agentPanel.settings.title', 'Agent Settings')}</CardTitle>
        <CardDescription className="sr-only">
          {t('agentPanel.settings.description', 'Configure Agent behavior and parameters')}
        </CardDescription>
      </CardHeader>
      <CardContent className="m-0 flex grow flex-col p-0 text-xs">
        <div className="relative size-full">
          <div className="absolute inset-0 flex flex-col gap-2 overflow-auto px-2 pr-2">
            {/* System Prompt */}
            <>
              <TooltipProvider>
                <Tooltip>
                  <TooltipTrigger asChild>
                    <label htmlFor="system_prompt" className="ml-1 cursor-help flex items-center justify-between">
                      <span>{t('agentPanel.settings.systemPrompt', 'System Prompt')}</span>
                      <ResetButton
                        onClick={() => handleReset('system_prompt')}
                        title={t('agentPanel.settings.resetToDefault', 'Reset to default')}
                      />
                    </label>
                  </TooltipTrigger>
                  <TooltipContent side="left">
                    <p>{t('agentPanel.settings.systemPromptTooltip', 'Define the AI assistant\'s role and behavior')}</p>
                  </TooltipContent>
                </Tooltip>
              </TooltipProvider>
              <Textarea
                id="system_prompt"
                value={agentSettings.system_prompt}
                onChange={(e) => handleChange('system_prompt', e.target.value)}
                placeholder={t('agentPanel.settings.systemPromptPlaceholder', 'Enter system prompt...')}
                className="min-h-[100px] resize-none text-xs"
              />
            </>

            {/* Auto RAG */}
            <>
              <div className="flex items-center gap-2">
                <TooltipProvider>
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <label htmlFor="auto_rag" className="flex-1 ml-1 cursor-help">
                        {t('agentPanel.settings.autoRag', 'Auto RAG')}
                      </label>
                    </TooltipTrigger>
                    <TooltipContent side="left">
                      <p>{t('agentPanel.settings.autoRagTooltip', 'Allow Agent to automatically use RAG when needed')}</p>
                    </TooltipContent>
                  </Tooltip>
                </TooltipProvider>
                <Checkbox
                  className="mr-10 cursor-pointer"
                  id="auto_rag"
                  checked={agentSettings.auto_rag}
                  onCheckedChange={(checked) => handleChange('auto_rag', checked)}
                />
              </div>
            </>

            {/* Max History Turns */}
            <>
              <TooltipProvider>
                <Tooltip>
                  <TooltipTrigger asChild>
                    <label htmlFor="max_history_turns" className="ml-1 cursor-help flex items-center justify-between">
                      <span>{t('agentPanel.settings.maxHistoryTurns', 'Max History Turns')}</span>
                      <ResetButton
                        onClick={() => handleReset('max_history_turns')}
                        title={t('agentPanel.settings.resetToDefault', 'Reset to default')}
                      />
                    </label>
                  </TooltipTrigger>
                  <TooltipContent side="left">
                    <p>{t('agentPanel.settings.maxHistoryTurnsTooltip', 'Maximum number of conversation turns to keep in context')}</p>
                  </TooltipContent>
                </Tooltip>
              </TooltipProvider>
              <Input
                id="max_history_turns"
                type="number"
                value={agentSettings.max_history_turns}
                onChange={(e) => {
                  const value = e.target.value
                  handleChange('max_history_turns', value === '' ? '' : parseInt(value) || 0)
                }}
                onBlur={(e) => {
                  const value = e.target.value
                  if (value === '' || isNaN(parseInt(value))) {
                    handleChange('max_history_turns', 10)
                  }
                }}
                min={1}
                max={50}
                placeholder={t('agentPanel.settings.maxHistoryTurnsPlaceholder', '10')}
                className="h-9 flex-1 pr-2 [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none [-moz-appearance:textfield]"
              />
            </>

            {/* Info Section */}
            <div className="mt-4 p-3 bg-muted/50 rounded-md">
              <h4 className="font-medium mb-2">{t('agentPanel.settings.aboutTitle', 'About Agent Mode')}</h4>
              <p className="text-muted-foreground text-xs leading-relaxed">
                {t('agentPanel.settings.aboutDescription', 
                  'Agent mode maintains conversation context across multiple turns. The Agent can intelligently decide when to use RAG tools to retrieve information from the knowledge base.'
                )}
              </p>
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}
