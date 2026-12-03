import {
  getPublicSampleById,
  resolveProcessedSamplePath,
} from "@/lib/research-data";
import { NextResponse } from "next/server";
import { readFile, stat } from "node:fs/promises";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";
type Context = { params: Promise<{ sampleId: string }> };

export async function GET(_request: Request, { params }: Context) {
  const { sampleId } = await params;
  if (!/^[a-f0-9]{24}$/.test(sampleId))
    return NextResponse.json(
      { error: "Invalid sample identifier." },
      { status: 400 },
    );
  if (!(await getPublicSampleById(sampleId)))
    return NextResponse.json(
      { error: "Sample is not in the public sample index." },
      { status: 404 },
    );

  try {
    const resolvedFile = await resolveProcessedSamplePath(sampleId);
    const fileInfo = await stat(resolvedFile);
    if (!fileInfo.isFile() || fileInfo.size > 4 * 1024 * 1024 + 65536)
      return NextResponse.json(
        { error: "Processed sample exceeds the supported array size." },
        { status: 413 },
      );
    const values = await readFile(resolvedFile);
    return new NextResponse(values, {
      headers: {
        "Content-Type": "application/x-npy",
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
      },
    });
  } catch (error) {
    const code =
      error && typeof error === "object" && "code" in error ? error.code : null;
    return NextResponse.json(
      {
        error:
          code === "ENOENT"
            ? "Processed sample is unavailable."
            : "Unable to load the processed sample.",
      },
      { status: code === "ENOENT" ? 404 : 400 },
    );
  }
}
