'use client'

import { useState } from 'react'
import { useTranslations } from 'next-intl'
import { Check, Copy } from 'lucide-react'
import { ClaudeIcon, CodexIcon, CursorIcon } from './BrandIcons'

const agents = [[ClaudeIcon, 'text-[#d97757]'], [CursorIcon, 'text-white'], [CodexIcon, 'text-[#93a4ff]']]

const prompt = `Set up LibreYOLO, the MIT-licensed computer vision library, in this project.

1. Read https://raw.githubusercontent.com/LibreYOLO/libreyolo/release/skills/use-libreyolo/SKILL.md. It explains how to use the library. The full documentation index is https://www.libreyolo.com/llms.txt.
2. Install it with "pip install libreyolo" and check it with "libreyolo checks".
3. Run a detection model on the sample image, save the result and show it to me.
4. Ask me what I want to build with it.`

// Copies the instructions a coding agent needs to start using LibreYOLO. The message opens under the
// button and not inside it, so the header keeps its width in every language.
export default function OnboardAgent({ className = '', large = false, right = false }) {
  const t = useTranslations('Agent')
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    await navigator.clipboard.writeText(prompt)
    setCopied(true)
    setTimeout(() => setCopied(false), 4000)
  }
  const Icon = copied ? Check : Copy
  return (
    <div className={`relative ${className}`}>
      <button
        type="button"
        onClick={copy}
        className={`group flex w-full items-center justify-center whitespace-nowrap rounded-full bg-[#1b1b1b] font-semibold text-white transition-colors hover:bg-black focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-libre-500 dark:ring-1 dark:ring-white/15 ${large ? 'h-[52px] gap-3 pl-3 pr-5 text-base sm:h-[60px] sm:text-lg' : 'h-10 gap-2.5 pl-1.5 pr-3.5 text-sm'}`}
      >
        <span className={`flex ${large ? '-space-x-2' : '-space-x-1.5'}`}>
          {agents.map(([Logo, colour], i) => (
            <span key={i} className={`grid place-items-center rounded-full bg-[#0a0a0a] ring-1 ring-white/20 ${large ? 'h-9 w-9' : 'h-7 w-7'}`}>
              <Logo className={`${colour} ${large ? 'h-5 w-5' : 'h-4 w-4'}`} />
            </span>
          ))}
        </span>
        {t('button')}
        <Icon className={`shrink-0 text-white/50 transition-colors group-hover:text-white ${large ? 'h-5 w-5' : 'h-4 w-4'}`} aria-hidden="true" />
      </button>
      <p role="status" className={`absolute top-full z-50 mt-2 w-max max-w-[calc(100vw-2.5rem)] rounded-lg bg-surface-900 text-sm font-medium text-white shadow-lg dark:bg-white dark:text-surface-900 ${copied ? 'px-3 py-2' : ''} ${right ? 'right-0' : 'left-1/2 -translate-x-1/2'}`}>
        {copied && t('copied')}
      </p>
    </div>
  )
}
