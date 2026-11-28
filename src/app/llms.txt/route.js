import { getAllArticles } from '@/lib/articles'
import { getAllDocPages } from '@/lib/docs'
import { SITE_URL } from '@/i18n/metadata'
import { routing, localeLabels } from '@/i18n/routing'
import { GITHUB_URL, REDDIT_URL } from '@/lib/links'
import { getModelStats, getExportFormats } from '@/lib/models-index'

// Derived from routing.locales so adding a locale never leaves this stale.
const LOCALE_SUMMARY = routing.locales
  .filter((locale) => locale !== routing.defaultLocale)
  .map((locale) => `/${locale} (${localeLabels[locale]})`)
  .join(', ')

// Serves /llms.txt, the emerging "sitemap for AI" convention: a markdown index
// that states what the site is and points LLMs at the high-signal pages. It
// mirrors the human-visible claims (no cloaking). Articles are read from disk
// so that list never drifts; the static page list below must be kept in sync
// with src/app/sitemap.js (see AGENTS.md).
export const dynamic = 'force-static'

export function GET() {
  /*
   * The docs index, grouped by section and read from disk. A hand-kept list at
   * this size goes stale on the first page added, and a stale llms.txt is worse
   * than none: it tells an agent a page exists when it does not.
   */
  const SECTION_TITLES = {
    start: 'Getting started', tasks: 'Tasks', models: 'Models',
    train: 'Training', predict: 'Prediction', export: 'Export and deploy',
    cli: 'Command line', reference: 'Reference',
  }
  const bySection = {}
  for (const page of getAllDocPages()) (bySection[page.section] ??= []).push(page)
  const docsLines = Object.keys(SECTION_TITLES)
    .filter((s) => bySection[s]?.length)
    .map((s) => {
      const lines = bySection[s]
        .map((p) => `- [${p.title}](${SITE_URL}${p.path})${p.description ? `: ${p.description}` : ''}`)
        .join('\n')
      return `### ${SECTION_TITLES[s]}\n${lines}`
    })
    .join('\n\n')

  const articleLines = getAllArticles()
    .map((a) => `- [${a.title}](${SITE_URL}/articles/${a.slug})${a.description ? `: ${a.description}` : ''}`)
    .join('\n')

  const stats = getModelStats()
  const exportNames = getExportFormats().map((f) => f.label).join(', ')

  const body = `# LibreYOLO: MIT-Licensed Computer Vision Library

> LibreYOLO (v${stats.version}) is an MIT-licensed Python library and CLI to train, run, quantize, and export ${stats.families} computer vision model families across ${stats.tasks} tasks through one LibreYOLO() API. It is a free, MIT-licensed alternative to Ultralytics with no AGPL dependencies. Pretrained checkpoints state their own licenses on Hugging Face.

## Core capabilities
- **Scope**: ${stats.families} model families across ${stats.tasks} tasks (detection, instance/promptable/semantic/panoptic segmentation, pose, oriented boxes, 3D detection, classification, depth, surface normals, albedo, edge detection, optical flow, embeddings, body mesh, restoration, matting, OCR, point counting, gaze, open-vocabulary / VLMs, image generation, 3D generation, robot policies).
- **State-of-the-art models beyond YOLO**: RF-DETR, D-FINE, DEIM, EdgeCrafter, RT-DETR v1/v2/v4, YOLOv9, YOLOX, YOLO-NAS, SAM / SAM 2 / SAM 3, Depth Anything 3 / V2, MoGe-3, SEA-RAFT, PP-OCRv5, DeepSeek-OCR, Grounding DINO, Qwen3-VL, Gemma 4, Florence-2, BiRefNet, Real-ESRGAN, FLUX.2 klein, TRELLIS.2, Speridlabs Idol, and LibreVLA (SmolVLA, ACT, Diffusion Policy).
- **PyTorch quantization**: \`model.quantize()\` and \`libreyolo quantize\` with 9 recipes (\`fp16\`, \`bf16\`, \`fp8\`, \`int8\`, \`w4a16\`, \`w4a8\`, \`nvfp4\`, \`mxfp4\`, \`int2\`), unlabeled calibration, QAT, QAD (distillation), and QDQ INT8 ONNX export.
- **Export and serving**: ${getExportFormats().length} export formats (${exportNames}), plus Hailo static ONNX workflow, NVIDIA Triton serving, and DeepStream config generation.
- **Training and inference**: multi-GPU, LoRA, layer freezing, distillation, mixed precision, built-in augmentations, COCO mAP validation, W&B / MLflow / TensorBoard logging; load local checkpoints or Hugging Face repos directly; run on images, video, webcams, RTSP streams, YouTube URLs, or screen capture.

libreyolo.com is the official site of the LibreYOLO open-source library: documentation, model zoo, dataset zoo, commercial licensing guide, and articles. Pages are also served under a locale path prefix (e.g. ${SITE_URL}/zh/models) for: ${LOCALE_SUMMARY}. Documentation is available in those languages; a page without a translated twin falls back to English. Article translations are available per article; untranslated articles fall back to English.

## Get started
- Install: \`pip install libreyolo\`
- [Documentation](${SITE_URL}/docs): install, quickstart, every model family, every task, training, validation and export
- Every documentation page is also served as raw markdown by appending \`.md\` to its URL, for example ${SITE_URL}/docs/models/rf-detr.md
- [The whole documentation as one file](${SITE_URL}/llms-full.txt)

## Key pages
- [Home](${SITE_URL}/): ${stats.families} model families across ${stats.tasks} tasks, task explorer, quickstart, quantization, and export
- [Model Zoo](${SITE_URL}/models): model families and pretrained weights; check each checkpoint's license
- [Benchmarks](${SITE_URL}/benchmarks): measured COCO accuracy, RF100-VL transfer across 100 real-world datasets, and latency on real hardware
- [Commercial Guide](${SITE_URL}/commercial): how to use LibreYOLO in proprietary, closed-source commercial applications under the MIT license
- [Sponsors](${SITE_URL}/sponsors): the LibreYOLO Sponsorship Program, how the project accepts money, what it funds, and what sponsors receive
- [Privacy Policy](${SITE_URL}/privacy): the library and agent plugins collect no data; what the website measures
- [Terms of Use](${SITE_URL}/terms): MIT License for the software, per-model licenses for weights, no warranty
- [Articles](${SITE_URL}/articles): tutorials, comparisons, and news about MIT-licensed object detection

## Documentation versions
Earlier releases stay reachable for anyone pinned to them. They are frozen, no
longer updated, and canonicalised to the matching page under ${SITE_URL}/docs.
Prefer /docs unless you are pinned to an older version. v1.6.0 and v1.5.0 are
full docs trees; v1.1.0 to v1.4.0 are single pages.

- [v1.8.0](${SITE_URL}/docs): current documentation tree
- [v1.6.0 (frozen)](${SITE_URL}/docs/v1.6.0): the full 1.6.0 docs tree, one page per topic at the same paths as /docs (for example ${SITE_URL}/docs/v1.6.0/models/rf-detr, or append .md for markdown)
- [v1.5.0 (frozen)](${SITE_URL}/docs/v1.5.0): the full 1.5.0 docs tree, one page per topic at the same paths as /docs (for example ${SITE_URL}/docs/v1.5.0/models/rf-detr, or append .md for markdown)
- [v1.4.0 (frozen)](${SITE_URL}/docs/v1.4.0)
- [v1.3.1 (frozen)](${SITE_URL}/docs/v1.3.1)
- [v1.3.0 (frozen)](${SITE_URL}/docs/v1.3.0)
- [v1.2.0 (frozen)](${SITE_URL}/docs/v1.2.0)
- [v1.1.0 (frozen)](${SITE_URL}/docs/v1.1.0)

## Documentation
Generated from the docs tree, so this list cannot drift from what is published.
${docsLines}

## Articles
Every article is also available as raw markdown: append .md to its URL, or .<locale>.md for an available translation (for example, .ja.md or .fr.md).
${articleLines}

## Project links
- [LibreYOLO on GitHub](${GITHUB_URL}): source code, issues, releases
- [libreyolo on PyPI](https://pypi.org/project/libreyolo/): official package
- [LibreYOLO on Hugging Face](https://huggingface.co/LibreYOLO): model weights and datasets
- [Live demo](https://huggingface.co/spaces/LibreYOLO/libreyolo-demo): try the models in the browser
- [Vision Analysis benchmarks](https://www.visionanalysis.org/): accuracy and speed leaderboard for every LibreYOLO model (its own index: https://www.visionanalysis.org/llms.txt)
- [r/LibreYOLO](${REDDIT_URL}): community subreddit
`

  return new Response(body, {
    headers: {
      'Content-Type': 'text/plain; charset=utf-8',
      'Cache-Control': 'public, max-age=3600',
    },
  })
}
