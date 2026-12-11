import { redirect } from "next/navigation";

type Props = { params: Promise<{ sampleId: string }> };

export default async function ExplorerSampleRedirect({ params }: Props) {
  const { sampleId } = await params;
  redirect(`/samples/${encodeURIComponent(sampleId)}`);
}
