import { researchDataRoot } from "@/lib/research-data";
import { NextResponse } from "next/server";
import { readFile } from "node:fs/promises";
import path from "node:path";

export const dynamic = "force-dynamic";
type Context = { params: Promise<{ sampleId: string }> };
export async function GET(_request: Request, { params }: Context) {
  const { sampleId } = await params;
  if (!/^[a-f0-9]{24}$/.test(sampleId))
    return new NextResponse("Invalid sample identifier", { status: 400 });
  try {
    const image = await readFile(
      path.join(researchDataRoot(), "thumbnails", `${sampleId}.png`),
    );
    return new NextResponse(image, {
      headers: {
        "Content-Type": "image/png",
        "Cache-Control": "private, max-age=300",
        "X-Content-Type-Options": "nosniff",
      },
    });
  } catch {
    return new NextResponse(null, { status: 404 });
  }
}
