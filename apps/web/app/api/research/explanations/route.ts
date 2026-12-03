import { NextResponse } from "next/server";
import { readdir, readFile, realpath } from "node:fs/promises";
import path from "node:path";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const methods = [
  "integrated_gradients",
  "occlusion",
  "grad_cam",
  "grad_cam_pp",
] as const;
type Method = (typeof methods)[number];
type Explanation = {
  schema_version?: string;
  sample_id?: string;
  method?: string;
  model_version?: string;
  target_class_id?: number;
  predicted_class_id?: number;
  overlay?: string;
  overlay_description?: string;
  limitations?: string[];
};

export async function GET(request: Request) {
  const url = new URL(request.url);
  const runId = url.searchParams.get("run_id") ?? "";
  const sampleId = url.searchParams.get("sample_id") ?? "";
  if (
    !/^[a-zA-Z0-9._-]{1,120}$/.test(runId) ||
    !/^[a-f0-9]{24}$/.test(sampleId)
  )
    return NextResponse.json(
      { error: "A valid run_id and canonical sample_id are required." },
      { status: 400 },
    );
  const root = path.resolve(process.cwd(), "../../artifacts/explanations");
  try {
    const resolvedRoot = await realpath(root);
    const runDirectory = await realpath(path.join(resolvedRoot, runId));
    if (!runDirectory.startsWith(`${resolvedRoot}${path.sep}`))
      return NextResponse.json(
        { error: "Explanation path is invalid." },
        { status: 400 },
      );
    const names = await readdir(runDirectory);
    const entries = await Promise.all(
      methods.map(async (method) => {
        if (!names.includes(`${sampleId}-${method}.json`)) return null;
        try {
          const metadata = JSON.parse(
            await readFile(
              path.join(runDirectory, `${sampleId}-${method}.json`),
              "utf8",
            ),
          ) as Explanation;
          if (
            metadata.sample_id !== sampleId ||
            metadata.method !== method ||
            metadata.model_version !== runId ||
            metadata.overlay !== `${sampleId}-${method}-overlay.png`
          )
            return null;
          return {
            method: method as Method,
            target_class_id: metadata.target_class_id ?? null,
            predicted_class_id: metadata.predicted_class_id ?? null,
            overlay_description: metadata.overlay_description ?? null,
            limitations: metadata.limitations ?? [],
            image_url: `/api/research/explanations/${encodeURIComponent(runId)}/${sampleId}/${method}`,
          };
        } catch {
          return null;
        }
      }),
    );
    return NextResponse.json(
      {
        run_id: runId,
        sample_id: sampleId,
        methods: entries.filter(
          (entry): entry is NonNullable<typeof entry> => entry !== null,
        ),
      },
      { headers: { "Cache-Control": "private, no-store" } },
    );
  } catch {
    return NextResponse.json(
      { run_id: runId, sample_id: sampleId, methods: [] },
      { headers: { "Cache-Control": "private, no-store" } },
    );
  }
}
