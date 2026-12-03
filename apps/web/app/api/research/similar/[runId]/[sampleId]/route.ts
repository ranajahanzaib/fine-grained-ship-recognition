import { NextResponse } from "next/server";
import { readFile } from "node:fs/promises";
import path from "node:path";

export const dynamic = "force-dynamic";
type Context = { params: Promise<{ runId: string; sampleId: string }> };
type Point = { sample_id: string };
type Artifact = {
  run_id?: string;
  sample_count?: number;
  embedding_dimensions?: number;
  model_checkpoint_sha256?: string;
  retrieval?: {
    vectors?: string;
    groups?: string;
    dtype?: string;
    metric?: string;
    same_group_excluded?: boolean;
  };
};

export async function GET(_request: Request, { params }: Context) {
  const { runId, sampleId } = await params;
  if (
    !/^[a-zA-Z0-9._-]{1,120}$/.test(runId) ||
    !/^[a-f0-9]{24}$/.test(sampleId)
  )
    return NextResponse.json(
      { error: "Invalid run or sample identifier" },
      { status: 400 },
    );
  const root = path.resolve(process.cwd(), "../../artifacts/embeddings");
  const directory = path.resolve(root, runId);
  if (!directory.startsWith(`${root}${path.sep}`))
    return NextResponse.json(
      { error: "Invalid run identifier" },
      { status: 400 },
    );
  try {
    const [metadataText, pointsText, groupsText] = await Promise.all([
      readFile(path.join(directory, "embeddings.json"), "utf8"),
      readFile(path.join(directory, "embedding-points.json"), "utf8"),
      readFile(path.join(directory, "embedding-groups.json"), "utf8"),
    ]);
    const metadata = JSON.parse(metadataText) as Artifact;
    const points = JSON.parse(pointsText) as Point[];
    const groups = JSON.parse(groupsText) as string[];
    const count = metadata.sample_count ?? 0;
    const dimensions = metadata.embedding_dimensions ?? 0;
    const retrieval = metadata.retrieval;
    if (
      metadata.run_id !== runId ||
      !retrieval ||
      retrieval.dtype !== "float32-le" ||
      retrieval.metric !== "cosine" ||
      retrieval.same_group_excluded !== true ||
      retrieval.vectors !== "embedding-vectors.f32" ||
      retrieval.groups !== "embedding-groups.json" ||
      count < 1 ||
      count > 100000 ||
      dimensions < 1 ||
      dimensions > 8192 ||
      points.length !== count ||
      groups.length !== count
    )
      return NextResponse.json(
        { error: "Similarity artifact is malformed" },
        { status: 422 },
      );
    const queryIndex = points.findIndex(
      (point) => point.sample_id === sampleId,
    );
    if (queryIndex < 0)
      return NextResponse.json(
        { error: "Sample is not part of this embedding run" },
        { status: 404 },
      );
    const vectors = await readFile(path.join(directory, retrieval.vectors));
    if (
      vectors.length !== count * dimensions * 4 ||
      vectors.length > 512 * 1024 * 1024
    )
      return NextResponse.json(
        { error: "Embedding matrix has an invalid size" },
        { status: 422 },
      );
    const values = new Float32Array(
      vectors.buffer,
      vectors.byteOffset,
      vectors.length / 4,
    );
    const queryOffset = queryIndex * dimensions;
    let queryNorm = 0;
    for (let d = 0; d < dimensions; d += 1)
      queryNorm += values[queryOffset + d] ** 2;
    if (!Number.isFinite(queryNorm) || queryNorm <= 0)
      return NextResponse.json(
        { error: "Query embedding is invalid" },
        { status: 422 },
      );
    const neighbors: { sample_id: string; cosine_similarity: number }[] = [];
    for (let i = 0; i < count; i += 1) {
      if (i === queryIndex || groups[i] === groups[queryIndex]) continue;
      let dot = 0;
      let norm = 0;
      for (let d = 0; d < dimensions; d += 1) {
        const value = values[i * dimensions + d];
        if (!Number.isFinite(value))
          return NextResponse.json(
            { error: "Embedding matrix contains invalid values" },
            { status: 422 },
          );
        dot += values[queryOffset + d] * value;
        norm += value * value;
      }
      if (norm > 0)
        neighbors.push({
          sample_id: points[i].sample_id,
          cosine_similarity: dot / Math.sqrt(queryNorm * norm),
        });
    }
    neighbors.sort(
      (a, b) =>
        b.cosine_similarity - a.cosine_similarity ||
        a.sample_id.localeCompare(b.sample_id),
    );
    return NextResponse.json(
      {
        run_id: runId,
        sample_id: sampleId,
        model_checkpoint_sha256: metadata.model_checkpoint_sha256 ?? null,
        metric: "cosine",
        group_excluded: true,
        neighbors: neighbors.slice(0, 8),
      },
      { headers: { "Cache-Control": "private, max-age=60" } },
    );
  } catch {
    return NextResponse.json(
      { error: "Similar-sample retrieval is unavailable for this run" },
      { status: 404 },
    );
  }
}
