"use client";

import { SimilarSamples } from "@/components/similar-samples";
import { readNpyFloat32 } from "@/lib/processed-array.mjs";
import type { EmbeddingAtlas, SampleRecord } from "@/lib/research-data";
import {
  ArrowLeft,
  Download,
  Maximize,
  Minus,
  Plus,
  RotateCcw,
} from "lucide-react";
import Image from "next/image";
import Link from "next/link";
import type { PointerEvent } from "react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

type Palette = "gray" | "inverse" | "viridis" | "inferno";
type Point = { x: number; y: number };
const PALETTES: Record<
  Exclude<Palette, "gray" | "inverse">,
  [number, number, number][]
> = {
  viridis: [
    [68, 1, 84],
    [59, 82, 139],
    [33, 145, 140],
    [94, 201, 98],
    [253, 231, 37],
  ],
  inferno: [
    [0, 0, 4],
    [87, 15, 109],
    [187, 55, 84],
    [249, 142, 8],
    [252, 255, 164],
  ],
};

function paletteColor(
  value: number,
  palette: Palette,
): [number, number, number] {
  const level = Math.max(0, Math.min(1, value));
  if (palette === "gray") {
    const channel = Math.round(level * 255);
    return [channel, channel, channel];
  }
  if (palette === "inverse") {
    const channel = Math.round((1 - level) * 255);
    return [channel, channel, channel];
  }
  const stops = PALETTES[palette];
  const scaled = level * (stops.length - 1);
  const index = Math.min(stops.length - 2, Math.floor(scaled));
  const fraction = scaled - index;
  return [0, 1, 2].map((channel) =>
    Math.round(
      stops[index][channel] * (1 - fraction) +
        stops[index + 1][channel] * fraction,
    ),
  ) as [number, number, number];
}

export function SampleInspector({
  sample,
  embeddingRuns,
}: {
  sample: SampleRecord;
  embeddingRuns: EmbeddingAtlas[];
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const displayRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef({ scale: 1, left: 0, top: 0 });
  const dragRef = useRef<{ pointer: Point; pan: Point } | null>(null);
  const [image, setImage] = useState<{
    side: number;
    values: Float32Array;
  } | null>(null);
  const [loadError, setLoadError] = useState("");
  const [previewAvailable, setPreviewAvailable] = useState(true);
  const [palette, setPalette] = useState<Palette>("gray");
  const [minimum, setMinimum] = useState(0);
  const [maximum, setMaximum] = useState(1);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<Point>({ x: 0, y: 0 });
  const [pixel, setPixel] = useState<{
    x: number;
    y: number;
    value: number;
  } | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch(`/api/research/samples/${sample.sample_id}/array`, {
      signal: controller.signal,
      cache: "no-store",
    })
      .then(async (response) => {
        if (!response.ok) {
          const payload = (await response.json().catch(() => null)) as {
            error?: string;
          } | null;
          throw new Error(
            payload?.error ?? "Processed image data is unavailable.",
          );
        }
        return response.arrayBuffer();
      })
      .then((buffer) => {
        if (!controller.signal.aborted) setImage(readNpyFloat32(buffer));
      })
      .catch((error) => {
        if (!controller.signal.aborted)
          setLoadError(
            error instanceof Error
              ? error.message
              : "Processed image data is unavailable.",
          );
      });
    return () => controller.abort();
  }, [sample.sample_id]);

  const histogram = useMemo(() => {
    if (!image) return [];
    const bins = Array.from({ length: 64 }, () => 0);
    for (const value of image.values)
      bins[Math.min(63, Math.floor(value * 64))] += 1;
    return bins;
  }, [image]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !image) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const width = Math.round(rect.width * dpr);
    const height = Math.round(rect.height * dpr);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const context = canvas.getContext("2d");
    if (!context) return;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.fillStyle = "#101a1f";
    context.fillRect(0, 0, rect.width, rect.height);
    const raster = document.createElement("canvas");
    raster.width = image.side;
    raster.height = image.side;
    const rasterContext = raster.getContext("2d");
    if (!rasterContext) return;
    const pixels = rasterContext.createImageData(image.side, image.side);
    const span = Math.max(1e-6, maximum - minimum);
    for (let index = 0; index < image.values.length; index += 1) {
      const [red, green, blue] = paletteColor(
        (image.values[index] - minimum) / span,
        palette,
      );
      const offset = index * 4;
      pixels.data[offset] = red;
      pixels.data[offset + 1] = green;
      pixels.data[offset + 2] = blue;
      pixels.data[offset + 3] = 255;
    }
    rasterContext.putImageData(pixels, 0, 0);
    const scale =
      Math.min(rect.width / image.side, rect.height / image.side) * zoom;
    const left = (rect.width - image.side * scale) / 2 + pan.x;
    const top = (rect.height - image.side * scale) / 2 + pan.y;
    viewRef.current = { scale, left, top };
    context.imageSmoothingEnabled = false;
    context.drawImage(
      raster,
      left,
      top,
      image.side * scale,
      image.side * scale,
    );
  }, [image, maximum, minimum, palette, pan, zoom]);

  useEffect(() => {
    draw();
    const canvas = canvasRef.current;
    if (!canvas) return;
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [draw]);

  function inspectPointer(event: PointerEvent<HTMLCanvasElement>) {
    if (!image) return;
    const box = event.currentTarget.getBoundingClientRect();
    const local = { x: event.clientX - box.left, y: event.clientY - box.top };
    const drag = dragRef.current;
    if (drag && event.buttons === 1) {
      setPan({
        x: drag.pan.x + local.x - drag.pointer.x,
        y: drag.pan.y + local.y - drag.pointer.y,
      });
      return;
    }
    const view = viewRef.current;
    const x = Math.floor((local.x - view.left) / view.scale);
    const y = Math.floor((local.y - view.top) / view.scale);
    if (x >= 0 && y >= 0 && x < image.side && y < image.side)
      setPixel({ x, y, value: image.values[y * image.side + x] });
    else setPixel(null);
  }

  function downloadPng() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `sar-${sample.sample_id}-normalized-intensity.png`;
      anchor.click();
      URL.revokeObjectURL(url);
    }, "image/png");
  }

  return (
    <div className="page">
      <div className="eyebrow">Workspace / image inspection</div>
      <div className="heading sample-detail-heading">
        <div>
          <h1>SAR sample inspection</h1>
          <p>
            Review the local processed intensity array and acquisition metadata.
          </p>
        </div>
        <Link className="button" href="/samples">
          <ArrowLeft size={14} />
          Back to explorer
        </Link>
      </div>
      <div className="sample-inspection-layout">
        <section className="panel sample-viewer-panel">
          <div className="panelhead">
            <div>
              <div className="paneltitle">Normalized intensity viewer</div>
              <div className="panelsub">
                Processed model input · source SAR values are not calibrated
                backscatter
              </div>
            </div>
            <span className="tag">
              {image ? `${image.side} × ${image.side}` : "IMAGE"}
            </span>
          </div>
          <div className="sample-viewer-toolbar">
            <label className="openset-field">
              Display palette
              <select
                aria-label="Display palette"
                value={palette}
                onChange={(event) => setPalette(event.target.value as Palette)}
              >
                <option value="gray">Grayscale</option>
                <option value="inverse">Inverse grayscale</option>
                <option value="viridis">Viridis</option>
                <option value="inferno">Inferno</option>
              </select>
            </label>
            <label className="window-control">
              Low window{" "}
              <input
                aria-label="Low intensity window"
                type="range"
                min="0"
                max="0.98"
                step="0.01"
                value={minimum}
                onChange={(event) =>
                  setMinimum(
                    Math.min(Number(event.target.value), maximum - 0.01),
                  )
                }
              />
              <output>{minimum.toFixed(2)}</output>
            </label>
            <label className="window-control">
              High window{" "}
              <input
                aria-label="High intensity window"
                type="range"
                min="0.02"
                max="1"
                step="0.01"
                value={maximum}
                onChange={(event) =>
                  setMaximum(
                    Math.max(Number(event.target.value), minimum + 0.01),
                  )
                }
              />
              <output>{maximum.toFixed(2)}</output>
            </label>
            <div className="viewer-actions">
              <button
                className="button"
                type="button"
                aria-label="Zoom out"
                onClick={() => setZoom((value) => Math.max(1, value / 1.25))}
              >
                <Minus size={14} />
              </button>
              <span>{zoom.toFixed(1)}×</span>
              <button
                className="button"
                type="button"
                aria-label="Zoom in"
                onClick={() => setZoom((value) => Math.min(8, value * 1.25))}
              >
                <Plus size={14} />
              </button>
              <button
                className="button"
                type="button"
                onClick={() => {
                  setZoom(1);
                  setPan({ x: 0, y: 0 });
                  setMinimum(0);
                  setMaximum(1);
                }}
              >
                <RotateCcw size={14} />
                Reset
              </button>
              <button
                className="button"
                type="button"
                aria-label="Fullscreen image"
                onClick={() => displayRef.current?.requestFullscreen()}
              >
                <Maximize size={14} />
              </button>
              <button
                className="button"
                type="button"
                onClick={downloadPng}
                disabled={!image}
              >
                <Download size={14} />
                Export PNG
              </button>
            </div>
          </div>
          <div className="sample-dual-view" ref={displayRef}>
            <section className="sample-image-pane">
              <div className="sample-image-pane-title">
                Source TIFF display stretch
              </div>
              <div
                className="sample-source-frame"
                onPointerDown={(event) => {
                  event.currentTarget.setPointerCapture(event.pointerId);
                  const box = event.currentTarget.getBoundingClientRect();
                  dragRef.current = {
                    pointer: {
                      x: event.clientX - box.left,
                      y: event.clientY - box.top,
                    },
                    pan,
                  };
                }}
                onPointerMove={(event) => {
                  const drag = dragRef.current;
                  if (!drag || event.buttons !== 1) return;
                  const box = event.currentTarget.getBoundingClientRect();
                  setPan({
                    x: drag.pan.x + event.clientX - box.left - drag.pointer.x,
                    y: drag.pan.y + event.clientY - box.top - drag.pointer.y,
                  });
                }}
                onPointerUp={() => {
                  dragRef.current = null;
                }}
                onPointerCancel={() => {
                  dragRef.current = null;
                }}
                onWheel={(event) => {
                  event.preventDefault();
                  setZoom((value) =>
                    Math.max(
                      1,
                      Math.min(8, value * (event.deltaY < 0 ? 1.15 : 1 / 1.15)),
                    ),
                  );
                }}
              >
                {previewAvailable ? (
                  <Image
                    fill
                    unoptimized
                    sizes="(max-width: 700px) 100vw, 45vw"
                    src={`/api/research/samples/${sample.sample_id}/source-preview`}
                    alt={`Source TIFF display preview ${sample.sample_id}; display-stretched grayscale, not calibrated backscatter`}
                    onError={() => setPreviewAvailable(false)}
                    draggable={false}
                    style={{
                      transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                    }}
                  />
                ) : (
                  <div className="recognition-placeholder">
                    Source TIFF display preview unavailable. Run preprocessing
                    to generate it.
                  </div>
                )}
              </div>
              <div className="sample-image-note">
                8-bit grayscale preview · not used for model input · independent
                display stretch
              </div>
            </section>
            <section className="sample-image-pane">
              <div className="sample-image-pane-title">
                Processed model input · normalized intensity
              </div>
              {loadError ? (
                <div className="panelbody">
                  <div className="callout error" role="alert">
                    {loadError}
                  </div>
                </div>
              ) : !image ? (
                <div className="chartempty">
                  <strong>Loading processed image…</strong>
                  <span>The source TIFF remains unchanged on disk.</span>
                </div>
              ) : (
                <div className="sample-canvas-wrap">
                  <canvas
                    ref={canvasRef}
                    aria-label="Normalized intensity SAR image. Move pointer to inspect pixel coordinates and intensity."
                    onPointerDown={(event) => {
                      event.currentTarget.setPointerCapture(event.pointerId);
                      const box = event.currentTarget.getBoundingClientRect();
                      dragRef.current = {
                        pointer: {
                          x: event.clientX - box.left,
                          y: event.clientY - box.top,
                        },
                        pan,
                      };
                    }}
                    onPointerMove={inspectPointer}
                    onPointerUp={() => {
                      dragRef.current = null;
                    }}
                    onPointerCancel={() => {
                      dragRef.current = null;
                    }}
                    onPointerLeave={() => {
                      if (!dragRef.current) setPixel(null);
                    }}
                    onWheel={(event) => {
                      event.preventDefault();
                      setZoom((value) =>
                        Math.max(
                          1,
                          Math.min(
                            8,
                            value * (event.deltaY < 0 ? 1.15 : 1 / 1.15),
                          ),
                        ),
                      );
                    }}
                  />
                  <div className="sample-viewer-status">
                    <span>
                      {pixel
                        ? `x ${pixel.x} · y ${pixel.y} · normalized intensity ${pixel.value.toFixed(5)}`
                        : "Drag either view to pan · scroll or use controls to zoom"}
                    </span>
                    <span>
                      {pixel
                        ? `${(pixel.value * 100).toFixed(2)}%`
                        : "No physical scale available"}
                    </span>
                  </div>
                </div>
              )}
            </section>
          </div>
          {image && (
            <div className="sample-histogram panelbody">
              <div className="paneltitle">Pixel intensity distribution</div>
              <svg
                viewBox="0 0 640 110"
                role="img"
                aria-label="Histogram of normalized image intensity values"
              >
                <line x1="0" y1="98" x2="640" y2="98" />
                <polyline
                  points={histogram
                    .map(
                      (count, index) =>
                        `${index * 10 + 5},${98 - (count / Math.max(1, ...histogram)) * 82}`,
                    )
                    .join(" ")}
                />
              </svg>
              <div className="histogram-axis">
                <span>0.0 normalized intensity</span>
                <span>1.0</span>
              </div>
            </div>
          )}
        </section>
        <aside className="sample-metadata-column">
          <section className="panel">
            <div className="panelhead">
              <div>
                <div className="paneltitle">Sample record</div>
                <div className="panelsub">Public metadata index</div>
              </div>
            </div>
            <dl className="sample-record">
              <dt>Sample ID</dt>
              <dd>
                <code>{sample.sample_id}</code>
              </dd>
              <dt>Reference label</dt>
              <dd>
                {sample.is_ship
                  ? `Ship · category ${sample.category_id ?? "unavailable"} · subtype ${sample.subcategory_id ?? "unavailable"}`
                  : "Non-ship"}
              </dd>
              <dt>Source dimensions</dt>
              <dd>
                {sample.image_width && sample.image_height
                  ? `${sample.image_width} × ${sample.image_height}`
                  : "Unavailable"}
              </dd>
              <dt>Pixel type / bands</dt>
              <dd>
                {sample.image_dtype ?? "Unavailable"} ·{" "}
                {sample.channel_count ?? "Unavailable"}
              </dd>
              <dt>Vessel dimensions</dt>
              <dd>
                {sample.vessel_length_m !== null
                  ? `${sample.vessel_length_m} m × ${sample.vessel_width_m ?? "unavailable"} m`
                  : "Unavailable"}
              </dd>
              <dt>Polarization</dt>
              <dd>{sample.polarization_mode ?? "Unavailable"}</dd>
              <dt>Scene-center look angle</dt>
              <dd>
                {sample.scene_center_look_angle_deg !== null
                  ? `${sample.scene_center_look_angle_deg}°`
                  : "Unavailable"}
              </dd>
              <dt>Dataset partition</dt>
              <dd>
                {sample.split_id
                  ? `${sample.split_id.replaceAll("_", " ")} · ${sample.split_protocol ?? "protocol unavailable"}`
                  : "Unavailable until a split is generated"}
              </dd>
              <dt>Prediction / model version</dt>
              <dd>
                Run the configured model in the{" "}
                <Link href="/recognition">recognition workspace</Link>
              </dd>
              <dt>Quality flags</dt>
              <dd>
                {sample.quality_flags?.length
                  ? sample.quality_flags.join(", ")
                  : "None recorded"}
              </dd>
            </dl>
          </section>
          <section className="panel sample-method-note">
            <div className="panelhead">
              <div className="paneltitle">Display notes</div>
            </div>
            <div className="panelbody info">
              The viewer renders the preprocessed normalized-intensity array
              used by the model workflow. Palette and window changes affect
              display only; they do not modify the stored array or inference
              input. No vessel outlines, physical scale, or attribution overlays
              are inferred.
            </div>
          </section>
        </aside>
      </div>
      <SimilarSamples sampleId={sample.sample_id} runs={embeddingRuns} />
    </div>
  );
}
