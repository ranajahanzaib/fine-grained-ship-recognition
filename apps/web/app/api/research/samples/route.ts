import { getPublicSamplePage } from "@/lib/research-data";
import { NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic";
export async function GET(request: NextRequest) {
  const params = request.nextUrl.searchParams;
  const offset = Math.max(
    0,
    Number.parseInt(params.get("offset") ?? "0", 10) || 0,
  );
  const limit = Math.min(
    100,
    Math.max(1, Number.parseInt(params.get("limit") ?? "40", 10) || 40),
  );
  const query = (params.get("q") ?? "").slice(0, 80);
  const shipOnly = params.get("ship") === "true";
  const split = params.get("split") ?? "";
  const page = await getPublicSamplePage({
    offset,
    limit,
    query,
    shipOnly,
    split,
  });
  return NextResponse.json(page, {
    headers: { "Cache-Control": "private, max-age=30" },
  });
}
