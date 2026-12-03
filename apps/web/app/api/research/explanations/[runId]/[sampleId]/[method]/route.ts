import { NextResponse } from "next/server";
import { readFile, realpath, stat } from "node:fs/promises";
import path from "node:path";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";
type Context = {
  params: Promise<{ runId: string; sampleId: string; method: string }>;
};
const allowedMethods = new Set([
  "integrated_gradients",
  "occlusion",
  "grad_cam",
  "grad_cam_pp",
]);

export async function GET(_request: Request, { params }: Context) {
  const { runId, sampleId, method } = await params;
  if (
    !/^[a-zA-Z0-9._-]{1,120}$/.test(runId) ||
    !/^[a-f0-9]{24}$/.test(sampleId) ||
    !allowedMethods.has(method)
  )
    return new NextResponse(null, { status: 400 });
  const root = path.resolve(process.cwd(), "../../artifacts/explanations");
  try {
    const resolvedRoot = await realpath(root);
    const candidate = path.join(
      resolvedRoot,
      runId,
      `${sampleId}-${method}-overlay.png`,
    );
    const resolvedFile = await realpath(candidate);
    if (!resolvedFile.startsWith(`${resolvedRoot}${path.sep}`))
      return new NextResponse(null, { status: 400 });
    const fileStat = await stat(resolvedFile);
    if (!fileStat.isFile() || fileStat.size > 16 * 1024 * 1024)
      return new NextResponse(null, { status: 413 });
    const image = await readFile(resolvedFile);
    return new NextResponse(image, {
      headers: {
        "Content-Type": "image/png",
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
      },
    });
  } catch {
    return new NextResponse(null, { status: 404 });
  }
}
