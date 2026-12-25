import createNextIntlPlugin from 'next-intl/plugin'

const withNextIntl = createNextIntlPlugin('./src/i18n/request.js')

const securityHeaders = [
  { key: 'X-Content-Type-Options', value: 'nosniff' },
  { key: 'Referrer-Policy', value: 'strict-origin-when-cross-origin' },
  { key: 'X-Frame-Options', value: 'SAMEORIGIN' },
  { key: 'Permissions-Policy', value: 'camera=(), microphone=(), geolocation=()' },
  { key: 'Strict-Transport-Security', value: 'max-age=63072000; includeSubDomains' },
]

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // Preserve the public pathname through Proxy. Otherwise the local server can
  // combine next-intl's English rewrite with its canonical redirect into a loop.
  skipProxyUrlNormalize: true,
  // Required for PostHog reverse proxy endpoints (e.g. /ingest/e/) which use trailing slashes.
  skipTrailingSlashRedirect: true,
  turbopack: {
    root: '.',
  },
  // The Speridlabs Idol gallery objects (about 40 MB) and the Idol vs
  // TripoSplat vs TRELLIS objects (about 90 MB) are static files the browser
  // fetches; no server function reads them.
  outputFileTracingExcludes: {
    '*': ['public/idol-gallery/**', 'public/idol-vs/**'],
  },
  // First-party reverse proxy for PostHog so analytics stay reliable behind
  // ad-blockers and in regions where third-party analytics domains are blocked.
  async rewrites() {
    const region = process.env.NEXT_PUBLIC_POSTHOG_REGION === 'us' ? 'us' : 'eu'
    return [
      {
        source: '/ingest/static/:path*',
        destination: `https://${region}-assets.i.posthog.com/static/:path*`,
      },
      {
        source: '/ingest/:path*',
        destination: `https://${region}.i.posthog.com/:path*`,
      },
    ]
  },
  async headers() {
    return [
      {
        source: '/(.*)',
        headers: securityHeaders,
      },
    ]
  },
  // Hand-written pages that predate the docs tree, or are placeholders and
  // past events. Each goes to the page that now covers its subject, in every
  // locale.
  async redirects() {
    const moved = {
      '/docs/librevlm': '/docs/reference/vlm-api',
      '/docs/experimental': '/docs/tasks',
      '/science': '/docs/licensing',
      '/datasets': '/docs/train/datasets',
      '/cursor-hackathon': '/docs/quickstart',
    }
    const locales = 'en|zh|es|it|pt|fr|ru|id|vi|de|pl|ja|ko|uk'
    const go = (from, to, permanent = true) => [
      { source: from, destination: to, permanent },
      { source: `/:locale(${locales})${from}`, destination: `/:locale${to}`, permanent },
    ]
    // Temporary: /benchmarks gets a better destination later.
    return [...Object.entries(moved).flatMap(([from, to]) => go(from, to)), ...go('/benchmarks', '/models', false)]
  },
}

export default withNextIntl(nextConfig)
