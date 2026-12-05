'use client'

import { Suspense, useEffect } from 'react'
import { usePathname, useSearchParams } from 'next/navigation'

const POSTHOG_KEY = process.env.NEXT_PUBLIC_POSTHOG_KEY
const POSTHOG_REGION = process.env.NEXT_PUBLIC_POSTHOG_REGION === 'us' ? 'us' : 'eu'

let posthogPromise = null

function getPostHog() {
  if (!posthogPromise) {
    posthogPromise = import('posthog-js').then(({ default: posthog }) => {
      posthog.init(POSTHOG_KEY, {
        api_host: '/ingest',
        ui_host: POSTHOG_REGION === 'us' ? 'https://us.posthog.com' : 'https://eu.posthog.com',
        persistence: 'memory',
        capture_pageview: false,
        capture_pageleave: true,
        autocapture: false,
        disable_session_recording: true,
      })
      return posthog
    })
  }
  return posthogPromise
}

function PostHogPageView() {
  const pathname = usePathname()
  const searchParams = useSearchParams()
  const search = searchParams?.toString() || ''

  useEffect(() => {
    if (!POSTHOG_KEY || !pathname) return
    let cancelled = false
    const url = window.location.origin + pathname + (search ? `?${search}` : '')
    getPostHog().then((posthog) => {
      if (!cancelled) {
        posthog.capture('$pageview', { $current_url: url })
      }
    })
    return () => {
      cancelled = true
    }
  }, [pathname, search])

  return null
}

export default function PostHogProvider() {
  if (!POSTHOG_KEY) return null
  return (
    <Suspense fallback={null}>
      <PostHogPageView />
    </Suspense>
  )
}
