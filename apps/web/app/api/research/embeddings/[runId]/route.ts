import { NextResponse } from "next/server";
import { readFile } from "node:fs/promises";
import path from "node:path";

export const dynamic = "force-dynamic";
type Context = { params: Promise<{ runId: string }> };
export async function GET(_request: Request, { params }: Context) {
  const { runId } = await params;
  if (!/^[a-zA-Z0-9._-]{1,120}$/.test(runId))
    return NextResponse.json(
      { error: "Invalid run identifier" },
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
    const [metadata, pointsText] = await Promise.all([
      readFile(path.join(directory, "embeddings.json"), "utf8"),
      readFile(path.join(directory, "embedding-points.json"), "utf8"),
    ]);
    const metadataJson = JSON.parse(metadata) as {
      run_id?: string;
      sample_count?: number;
    };
    if (metadataJson.run_id !== runId)
      return NextResponse.json(
        { error: "Embedding artifact does not match its run directory" },
        { status: 409 },
      );
    const points = JSON.parse(pointsText);
    if (
      !Array.isArray(points) ||
      points.length > 100000 ||
      points.length !== metadataJson.sample_count
    )
      return NextResponse.json(
        {
          error:
            "Embedding point artifact is malformed or exceeds the read limit",
        },
        { status: 422 },
      );
    return NextResponse.json(
      { run_id: runId, points },
      { headers: { "Cache-Control": "private, max-age=60" } },
    );
  } catch {
    return NextResponse.json(
      { error: "Embedding points are unavailable for this run" },
      { status: 404 },
    );
  }
}
