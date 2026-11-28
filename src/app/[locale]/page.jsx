import { setRequestLocale } from "next-intl/server";
import LegacyHome from "@/components/home/LegacyHome";
import TaskExplorer from "@/components/home/TaskExplorer";
import { getModelIndex, getModelStats, getExportFormats } from "@/lib/models-index";
import { buildPageMetadata, SITE_URL } from "@/i18n/metadata";
export async function generateMetadata({ params }) {
  const { locale } = await params;
  if (locale !== "en") return {};
  const stats = getModelStats();
  const exportCount = getExportFormats().length;
  return buildPageMetadata({
    title: "LibreYOLO | The MIT-Licensed YOLO & Computer Vision Library",
    description: `Free, MIT-licensed YOLO and computer vision Python library with ${stats.families} model families across ${stats.tasks} tasks: RF-DETR, D-FINE, DEIM, EdgeCrafter, YOLOv9, YOLOX, SAM 3, Depth Anything 3, OCR, VLMs, PyTorch quantization, and ${exportCount} export formats.`,
    path: "/",
    locale,
  });
}

export default async function Home({ params }) {
  const { locale } = await params;
  setRequestLocale(locale);
  if (locale !== "en") return <LegacyHome />;
  const structuredData = {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "WebSite",
        "@id": `${SITE_URL}/#website`,
        url: `${SITE_URL}/`,
        name: "LibreYOLO",
        inLanguage: "en",
      },
      {
        "@type": "WebPage",
        "@id": `${SITE_URL}/#webpage`,
        url: `${SITE_URL}/`,
        name: "LibreYOLO | The MIT-Licensed YOLO Library",
        description: `An MIT-licensed YOLO and computer vision Python library with ${getModelStats().families} model families across ${getModelStats().tasks} tasks, including RF-DETR, D-FINE, DEIM, EdgeCrafter, YOLOv9, quantization, and ${getExportFormats().length} export formats.`,
        isPartOf: { "@id": `${SITE_URL}/#website` },
        about: { "@id": `${SITE_URL}/#software` },
        inLanguage: "en",
      },
    ],
  };
  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{
          __html: JSON.stringify(structuredData).replace(/</g, "\\u003c"),
        }}
      />
      <LegacyHome
        quickstartTabs
        afterSupport={<TaskExplorer tasks={getModelIndex()} />}
      />
    </>
  );
}
