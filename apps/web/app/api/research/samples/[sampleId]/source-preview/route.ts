import { getPublicSampleById, researchDataRoot } from "@/lib/research-data";
import { NextResponse } from "next/server";
import { readFile, realpath, stat } from "node:fs/promises";
import path from "node:path";

export const dynamic = "force-dynamic";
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
  const previewRoot = path.resolve(researchDataRoot(), "source-previews");
  const candidate = path.join(previewRoot, `${sampleId}.png`);
  try {
    const [resolvedRoot, resolvedFile] = await Promise.all([
      realpath(previewRoot),
      realpath(candidate),
    ]);
    if (!resolvedFile.startsWith(`${resolvedRoot}${path.sep}`))
      return NextResponse.json(
        { error: "Source preview path is invalid." },
        { status: 400 },
      );
    const fileInfo = await stat(resolvedFile);
    if (!fileInfo.isFile() || fileInfo.size > 16 * 1024 * 1024)
      return NextResponse.json(
        { error: "Source preview exceeds the supported image size." },
        { status: 413 },
      );
    const preview = await readFile(resolvedFile);
    return new NextResponse(preview, {
      headers: {
        "Content-Type": "image/png",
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
            ? "Source TIFF display preview is unavailable. Run preprocessing to generate local previews."
            : "Unable to load the source TIFF display preview.",
      },
      { status: code === "ENOENT" ? 404 : 400 },
    );
  }
}
