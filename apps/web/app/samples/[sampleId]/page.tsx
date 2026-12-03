import { SampleInspector } from "@/components/sample-inspector";
import { getEmbeddingAtlases, getPublicSampleById } from "@/lib/research-data";
import { notFound } from "next/navigation";

export const dynamic = "force-dynamic";
type Props = { params: Promise<{ sampleId: string }> };

export default async function SampleDetail({ params }: Props) {
  const { sampleId } = await params;
  const sample = await getPublicSampleById(sampleId);
  if (!sample) notFound();
  return (
    <SampleInspector
      sample={sample}
      embeddingRuns={await getEmbeddingAtlases()}
    />
  );
}
