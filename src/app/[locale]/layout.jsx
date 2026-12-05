import '../globals.css'
import Script from 'next/script'
import Navbar from '@/components/Navbar'
import Footer from '@/components/Footer'
import PostHogProvider from '@/components/PostHogProvider'
import { Outfit, JetBrains_Mono } from 'next/font/google'
import { Analytics } from '@vercel/analytics/next'
import { NextIntlClientProvider, hasLocale } from 'next-intl'
import { getTranslations, setRequestLocale } from 'next-intl/server'
import { notFound } from 'next/navigation'
import { routing, localeHtmlLang } from '@/i18n/routing'
import { buildAlternates, ogLocale, localeUrl, SITE_URL, OG_IMAGE } from '@/i18n/metadata'
import { getModelStats, getExportFormats } from '@/lib/models-index'

const cfAnalyticsToken = process.env.NEXT_PUBLIC_CF_ANALYTICS_TOKEN

const outfit = Outfit({
  subsets: ['latin'],
  display: 'swap',
  variable: '--font-outfit',
  weight: ['400', '500', '600', '700'],
})

const jetbrainsMono = JetBrains_Mono({
  subsets: ['latin'],
  display: 'swap',
  variable: '--font-jetbrains',
  weight: ['400', '500'],
})

export function generateStaticParams() {
  return routing.locales.map((locale) => ({ locale }))
}

export async function generateMetadata({ params }) {
  const { locale } = await params
  const t = await getTranslations({ locale, namespace: 'Metadata' })

  return {
    metadataBase: new URL(SITE_URL),
    title: {
      default: t('defaultTitle'),
      template: `%s | LibreYOLO`,
    },
    description: t('description'),
    keywords: t('keywords').split('|'),
    authors: [{ name: 'LibreYOLO Team' }],
    alternates: buildAlternates('/', locale),
    openGraph: {
      title: t('defaultTitle'),
      description: t('description'),
      url: localeUrl('/', locale),
      siteName: 'LibreYOLO',
      locale: ogLocale(locale),
      type: 'website',
      images: [OG_IMAGE],
    },
    twitter: {
      card: 'summary_large_image',
      title: t('defaultTitle'),
      description: t('twitterDescription'),
      images: [OG_IMAGE.url],
    },
    icons: {
      icon: [
        { url: '/favicon.svg', type: 'image/svg+xml' },
        { url: '/icon-128.png', type: 'image/png', sizes: '128x128' },
      ],
      apple: '/apple-touch-icon.png',
    },
  }
}

const modelStats = getModelStats()
const exportLabels = getExportFormats().map((f) => f.label).join(', ')

const jsonLd = {
  '@context': 'https://schema.org',
  '@type': 'SoftwareApplication',
  '@id': `${SITE_URL}/#software`,
  name: 'LibreYOLO',
  softwareVersion: modelStats.version,
  description: `MIT-licensed Python computer vision library to train, run, quantize, and export ${modelStats.families} model families across ${modelStats.tasks} tasks, including RF-DETR, D-FINE, DEIM, EdgeCrafter, YOLOv9, RT-DETR, SAM 3, Depth Anything 3, OCR, VLMs, restoration, image and 3D generation, and robot policies.`,
  url: SITE_URL,
  applicationCategory: 'DeveloperApplication',
  operatingSystem: 'Windows, macOS, Linux',
  license: 'https://opensource.org/license/mit',
  featureList: [
    `${modelStats.families} model families across ${modelStats.tasks} computer vision tasks under one Python API and CLI`,
    'State-of-the-art detectors including RF-DETR, D-FINE, DEIM, EdgeCrafter, RT-DETR v1/v2/v4, YOLOv9, YOLOX, and YOLO-NAS',
    'Segmentation (SAM, SAM 2, SAM 3, RF-DETR, SegFormer, EoMT), pose, oriented boxes, 3D detection, depth, optical flow, OCR, VLMs, restoration, matting, image and 3D generation, and robot policies',
    'Built-in PyTorch quantization (fp16, bf16, fp8, int8, w4a16, w4a8, nvfp4, mxfp4, int2) with unlabeled calibration, QAT, QAD, and QDQ INT8 ONNX export',
    `Export to ${exportLabels}, plus Hailo static ONNX, NVIDIA Triton serving, and DeepStream configs`,
    'MIT-licensed library code with no AGPL dependencies',
  ],
  offers: {
    '@type': 'Offer',
    price: '0',
    priceCurrency: 'USD',
  },
  sameAs: [
    'https://github.com/LibreYOLO/libreyolo',
    'https://pypi.org/project/libreyolo/',
    'https://huggingface.co/LibreYOLO',
  ],
}

export default async function LocaleLayout({ children, params }) {
  const { locale } = await params
  if (!hasLocale(routing.locales, locale)) {
    notFound()
  }
  setRequestLocale(locale)

  return (
    <html
      lang={localeHtmlLang[locale]}
      className={`${outfit.variable} ${jetbrainsMono.variable}`}
      suppressHydrationWarning
    >
      <head>
        <script
          type="application/ld+json"
          dangerouslySetInnerHTML={{ __html: JSON.stringify(jsonLd) }}
        />
        <script dangerouslySetInnerHTML={{ __html: `
          (function() {
            var t = localStorage.getItem('theme');
            var dark = t === 'dark' || (t !== 'light' && window.matchMedia('(prefers-color-scheme: dark)').matches);
            if (dark) {
              document.documentElement.classList.add('dark');
            }
          })();
        `}} />
      </head>
      <body>
        <NextIntlClientProvider>
          <div className="min-h-screen flex flex-col font-sans">
            <Navbar />
            <main className="flex-1">
              {children}
            </main>
            <Footer />
          </div>
          <Analytics />
          <PostHogProvider />
          {cfAnalyticsToken && (
            <Script
              src="https://static.cloudflareinsights.com/beacon.min.js"
              type="module"
              data-cf-beacon={JSON.stringify({ token: cfAnalyticsToken })}
              strategy="afterInteractive"
            />
          )}
        </NextIntlClientProvider>
      </body>
    </html>
  )
}
