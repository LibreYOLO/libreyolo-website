import { ImageResponse } from 'next/og'
import fs from 'fs'
import path from 'path'
import { getModelStats } from '@/lib/models-index'

export const size = { width: 1200, height: 630 }
export const contentType = 'image/png'
export const alt = 'LibreYOLO: The MIT-Licensed YOLO Library'

export default function OpenGraphImage() {
  const stats = getModelStats()
  const logoData = fs.readFileSync(path.join(process.cwd(), 'public', 'logo.png'))
  const logoSrc = `data:image/png;base64,${logoData.toString('base64')}`

  return new ImageResponse(
    (
      <div
        style={{
          width: '100%',
          height: '100%',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          backgroundColor: '#020617',
          fontFamily: 'sans-serif',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 36 }}>
          <img src={logoSrc} width={180} height={180} style={{ borderRadius: 24 }} />
          <div style={{ display: 'flex', flexDirection: 'column' }}>
            <div style={{ fontSize: 92, fontWeight: 700, color: '#ffffff', lineHeight: 1.1 }}>
              LibreYOLO
            </div>
            <div style={{ fontSize: 36, color: '#67e8f9', marginTop: 8 }}>
              The MIT-licensed YOLO library
            </div>
          </div>
        </div>
        <div
          style={{
            fontSize: 26,
            color: '#94a3b8',
            marginTop: 48,
            maxWidth: 900,
            textAlign: 'center',
          }}
        >
          {`Train, run, quantize and export ${stats.families} model families across ${stats.tasks} tasks.`}
        </div>
        <div style={{ fontSize: 24, color: '#0891b2', marginTop: 36 }}>libreyolo.com</div>
      </div>
    ),
    { ...size }
  )
}
