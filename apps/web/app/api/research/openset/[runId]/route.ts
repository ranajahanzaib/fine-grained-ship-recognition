import { researchArtifactsRoot } from "@/lib/research-data";
import { NextResponse } from "next/server";
import { readFile, stat } from "node:fs/promises";
import path from "node:path";

export const dynamic = "force-dynamic";
type Context = { params: Promise<{ runId: string }> };

export async function GET(_request: Request, { params }: Context) {
  const { runId } = await params;
  if (
    !/^[A-Za-z0-9][A-Za-z0-9_.-]{1,127}$/.test(runId) ||
    runId.includes("..")
  ) {
    return NextResponse.json(
      { error: "Invalid experiment identifier" },
      { status: 400 },
    );
  }
  const reportPath = path.join(
    researchArtifactsRoot(),
    runId,
    "open_set_validation.json",
  );
  try {
    const info = await stat(reportPath);
    if (info.size > 8_000_000)
      return NextResponse.json(
        { error: "Validation score artifact exceeds the response limit" },
        { status: 413 },
      );
    const report = JSON.parse(await readFile(reportPath, "utf8")) as unknown;
    return NextResponse.json(report, {
      headers: {
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
      },
    });
  } catch {
    return NextResponse.json(
      { error: "Open-set validation artifact not found" },
      { status: 404 },
    );
  }
}
