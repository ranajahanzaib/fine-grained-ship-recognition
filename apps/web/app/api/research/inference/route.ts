import { readNpyFloat32, resizeBilinear } from "@/lib/processed-array.mjs";
import {
  getPublicSampleById,
  resolveProcessedSamplePath,
} from "@/lib/research-data";
import { NextResponse } from "next/server";
import { readFile, stat } from "node:fs/promises";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

type ModelInfo = {
  model_id: string | null;
  model_version: string | null;
  task: string;
  contract_version: string;
  input_shape: number[];
  supported_classes: number[];
  open_set_method: string | null;
};
type InferenceRequest = { model_id?: string };

function apiBase() {
  return (process.env.SAR_INFERENCE_API_URL ?? "http://127.0.0.1:8080").replace(
    /\/$/,
    "",
  );
}

async function currentModel(): Promise<{
  model: ModelInfo | null;
  reason: string | null;
}> {
  try {
    const response = await fetch(`${apiBase()}/api/v1/models/current`, {
      cache: "no-store",
      signal: AbortSignal.timeout(2500),
    });
    if (!response.ok) {
      await response.body?.cancel();
      return {
        model: null,
        reason:
          response.status === 503
            ? "No model is configured in the inference service."
            : "The inference service is unavailable.",
      };
    }
    const model = (await response.json()) as ModelInfo;
    if (
      !Array.isArray(model.input_shape) ||
      model.input_shape.length !== 3 ||
      model.input_shape[0] !== 1 ||
      model.input_shape[1] !== model.input_shape[2] ||
      model.input_shape[1] < 1 ||
      model.input_shape[1] > 1024
    ) {
      return {
        model: null,
        reason: "The configured model has an unsupported input contract.",
      };
    }
    return { model, reason: null };
  } catch {
    return {
      model: null,
      reason:
        "The inference service is not reachable from the web application.",
    };
  }
}

async function configuredModels(): Promise<ModelInfo[]> {
  try {
    const response = await fetch(`${apiBase()}/api/v1/models`, {
      cache: "no-store",
      signal: AbortSignal.timeout(2500),
    });
    if (!response.ok) return [];
    const models = (await response.json()) as ModelInfo[];
    return Array.isArray(models)
      ? models.filter(
          (model) =>
            Array.isArray(model.input_shape) &&
            model.input_shape.length === 3 &&
            model.input_shape[0] === 1 &&
            model.input_shape[1] === model.input_shape[2] &&
            model.input_shape[1] > 0 &&
            model.input_shape[1] <= 1024,
        )
      : [];
  } catch {
    return [];
  }
}

export async function GET() {
  const [status, models] = await Promise.all([
    currentModel(),
    configuredModels(),
  ]);
  return NextResponse.json(
    {
      available: status.model !== null,
      model: status.model,
      models,
      reason: status.reason,
    },
    {
      headers: { "Cache-Control": "private, no-store" },
    },
  );
}

export async function POST(request: Request) {
  let rawBody: Uint8Array;
  try {
    if (!request.body) throw new Error("Request body is empty.");
    const reader = request.body.getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > 4096) {
        await reader.cancel();
        return NextResponse.json(
          { error: "Request body exceeds the 4 KiB limit." },
          { status: 413 },
        );
      }
      chunks.push(value);
    }
    rawBody = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      rawBody.set(chunk, offset);
      offset += chunk.byteLength;
    }
  } catch {
    return NextResponse.json(
      { error: "Request body must be valid JSON." },
      { status: 400 },
    );
  }
  let body: unknown;
  try {
    body = JSON.parse(new TextDecoder().decode(rawBody));
  } catch {
    return NextResponse.json(
      { error: "Request body must be valid JSON." },
      { status: 400 },
    );
  }
  const sampleId =
    body && typeof body === "object"
      ? (body as { sample_id?: unknown }).sample_id
      : null;
  if (typeof sampleId !== "string" || !/^[a-f0-9]{24}$/.test(sampleId)) {
    return NextResponse.json(
      { error: "A canonical sample_id is required." },
      { status: 400 },
    );
  }
  const sample = await getPublicSampleById(sampleId);
  if (!sample)
    return NextResponse.json(
      { error: "Sample is not in the public sample index." },
      { status: 404 },
    );
  const modelId = (body as InferenceRequest).model_id;
  if (
    modelId !== undefined &&
    (typeof modelId !== "string" || !/^[a-zA-Z0-9._:-]{1,128}$/.test(modelId))
  )
    return NextResponse.json(
      { error: "model_id is invalid." },
      { status: 400 },
    );
  const models = await configuredModels();
  const model = modelId
    ? models.find((candidate) => candidate.model_id === modelId)
    : models[0];
  if (!model)
    return NextResponse.json(
      {
        error: modelId
          ? "Requested model is not configured."
          : "No model is available.",
      },
      { status: modelId ? 404 : 503 },
    );

  try {
    const resolvedFile = await resolveProcessedSamplePath(sampleId);
    const fileInfo = await stat(resolvedFile);
    if (!fileInfo.isFile() || fileInfo.size > 4 * 1024 * 1024 + 65536)
      return NextResponse.json(
        { error: "Processed sample exceeds the supported array size." },
        { status: 413 },
      );
    const parsed = readNpyFloat32(await readFile(resolvedFile));
    const side = model.input_shape[1];
    const pixels = resizeBilinear(parsed.values, parsed.side, side);
    const upstream = await fetch(`${apiBase()}/api/v1/inference`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pixels, model_id: model.model_id }),
      cache: "no-store",
      signal: AbortSignal.timeout(30_000),
    });
    const payload: unknown = await upstream.json().catch(() => null);
    if (!upstream.ok) {
      const error =
        payload &&
        typeof payload === "object" &&
        "error" in payload &&
        typeof payload.error === "string"
          ? payload.error
          : "Inference request failed.";
      return NextResponse.json(
        { error },
        {
          status: upstream.status === 503 ? 503 : 502,
          headers: { "Cache-Control": "private, no-store" },
        },
      );
    }
    return NextResponse.json(
      {
        sample,
        prediction: payload,
        preprocessing: {
          source_side: parsed.side,
          model_side: side,
          representation: "normalized intensity",
          resize: "bilinear, half-pixel centers",
        },
      },
      { headers: { "Cache-Control": "private, no-store" } },
    );
  } catch (error) {
    const message =
      error instanceof Error
        ? error.message
        : "Unable to load the processed sample.";
    const statusCode = message.includes("ENOENT") ? 404 : 400;
    return NextResponse.json(
      {
        error:
          statusCode === 404 ? "Processed sample is unavailable." : message,
      },
      { status: statusCode, headers: { "Cache-Control": "private, no-store" } },
    );
  }
}
