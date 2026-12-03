"use client";

import { Empty } from "@/components/empty";
import type { EmbeddingAtlas, EmbeddingPoint } from "@/lib/research-data";
import Image from "next/image";
import { useEffect, useMemo, useRef, useState } from "react";

function classColor(id: number) {
  return `hsl(${(id * 137.508) % 360} 54% 42%)`;
}
const EMPTY_POINTS: EmbeddingPoint[] = [];
type Extent = { minX: number; maxX: number; minY: number; maxY: number };
function pointCoordinates(
  point: EmbeddingPoint,
  projection: string,
): [number, number] | null {
  if (point.projections && Object.hasOwn(point.projections, projection))
    return point.projections[projection];
  return projection === "pca" && point.x !== null && point.y !== null
    ? [point.x, point.y]
    : null;
}
function pointPosition(
  point: EmbeddingPoint,
  projection: string,
  extent: Extent,
  width: number,
  height: number,
) {
  const coordinates = pointCoordinates(point, projection);
  if (!coordinates) return null;
  const { minX, maxX, minY, maxY } = extent;
  const x =
    26 +
    ((coordinates[0] - minX) / Math.max(maxX - minX, 1e-12)) * (width - 52);
  const y =
    height -
    24 -
    ((coordinates[1] - minY) / Math.max(maxY - minY, 1e-12)) * (height - 48);
  return [x, y] as const;
}

export function FeatureAtlas({ atlases }: { atlases: EmbeddingAtlas[] }) {
  const [runId, setRunId] = useState(atlases[0]?.run_id ?? "");
  const [projection, setProjection] = useState(() => {
    const initial = atlases[0];
    return (
      Object.entries(initial?.projections ?? {}).find(
        ([, info]) => info.status === "available",
      )?.[0] ?? "pca"
    );
  });
  const [classId, setClassId] = useState("all");
  const [split, setSplit] = useState("all");
  const [correctness, setCorrectness] = useState("all");
  const [knownStatus, setKnownStatus] = useState("all");
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<EmbeddingPoint | null>(null);
  const [loaded, setLoaded] = useState<{
    runId: string;
    points: EmbeddingPoint[];
    error?: string;
  } | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const atlas = atlases.find((item) => item.run_id === runId) ?? atlases[0];
  const availableProjections = atlas
    ? atlas.projections
      ? Object.entries(atlas.projections)
          .filter(([, info]) => info.status === "available")
          .map(([name]) => name)
      : atlas.pca_status === "fitted_on_training_embeddings_only"
        ? ["pca"]
        : []
    : [];
  useEffect(() => {
    let active = true;
    fetch(`/api/research/embeddings/${encodeURIComponent(runId)}`)
      .then(async (response) => {
        if (!response.ok)
          throw new Error("Embedding point artifact could not be loaded.");
        return response.json() as Promise<{
          run_id: string;
          points: EmbeddingPoint[];
        }>;
      })
      .then((payload) => {
        if (active && payload.run_id === runId)
          setLoaded({ runId, points: payload.points });
      })
      .catch((error) => {
        if (active)
          setLoaded({
            runId,
            points: [],
            error:
              error instanceof Error
                ? error.message
                : "Embedding point artifact unavailable.",
          });
      });
    return () => {
      active = false;
    };
  }, [runId]);
  const points = loaded?.runId === runId ? loaded.points : EMPTY_POINTS;
  const classes = useMemo(
    () =>
      [...new Set(points.map((point) => point.true_class_id))].sort(
        (a, b) => a - b,
      ),
    [points],
  );
  const visible = useMemo(() => {
    if (!atlas) return [];
    const needle = query.trim().toLowerCase();
    return points.filter(
      (point) =>
        pointCoordinates(point, projection) !== null &&
        (classId === "all" || point.true_class_id === Number(classId)) &&
        (split === "all" || point.split_id === split) &&
        (correctness === "all" ||
          (correctness === "correct" ? point.correct : !point.correct)) &&
        (knownStatus === "all" ||
          (knownStatus === "known"
            ? point.known_class !== false
            : point.known_class === false)) &&
        (!needle || point.sample_id.includes(needle)),
    );
  }, [
    atlas,
    points,
    classId,
    split,
    correctness,
    knownStatus,
    query,
    projection,
  ]);
  const extent = useMemo<Extent>(
    () =>
      visible.reduce(
        (value, point) => {
          const coordinates = pointCoordinates(point, projection)!;
          return {
            minX: Math.min(value.minX, coordinates[0]),
            maxX: Math.max(value.maxX, coordinates[0]),
            minY: Math.min(value.minY, coordinates[1]),
            maxY: Math.max(value.maxY, coordinates[1]),
          };
        },
        { minX: Infinity, maxX: -Infinity, minY: Infinity, maxY: -Infinity },
      ),
    [visible, projection],
  );
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext("2d");
    if (!context) return;
    const draw = () => {
      const rect = canvas.getBoundingClientRect(),
        ratio = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(rect.width * ratio));
      canvas.height = Math.max(1, Math.round(rect.height * ratio));
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, rect.width, rect.height);
      context.fillStyle = "#f6f8f7";
      context.fillRect(0, 0, rect.width, rect.height);
      for (const point of visible) {
        const position = pointPosition(
          point,
          projection,
          extent,
          rect.width,
          rect.height,
        );
        if (!position) continue;
        const [x, y] = position;
        context.beginPath();
        context.arc(
          x,
          y,
          selected?.sample_id === point.sample_id ? 5 : 3.1,
          0,
          Math.PI * 2,
        );
        context.fillStyle = classColor(point.true_class_id);
        context.globalAlpha = point.split_id === "test" ? 0.84 : 0.46;
        context.fill();
        context.globalAlpha = 1;
        if (selected?.sample_id === point.sample_id) {
          context.lineWidth = 1.6;
          context.strokeStyle = "#172d35";
          context.stroke();
        }
      }
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [visible, selected, extent, projection]);
  const choosePoint = (event: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect(),
      x = event.clientX - rect.left,
      y = event.clientY - rect.top;
    let nearest: EmbeddingPoint | null = null,
      distance = 15;
    for (const point of visible) {
      const pos = pointPosition(
        point,
        projection,
        extent,
        rect.width,
        rect.height,
      );
      if (!pos) continue;
      const next = Math.hypot(pos[0] - x, pos[1] - y);
      if (next < distance) {
        distance = next;
        nearest = point;
      }
    }
    if (nearest) setSelected(nearest);
  };
  if (!atlas)
    return (
      <Empty
        kind="data"
        title="No model embeddings yet"
        text="Train a flat classifier, then run the embeddings workflow. The atlas uses saved model features and will not create a simulated point cloud."
      />
    );
  const active =
    selected && points.some((point) => point.sample_id === selected.sample_id)
      ? selected
      : null;
  return (
    <div className="atlas-layout">
      <section className="panel atlas-panel">
        <div className="toolbar atlas-controls">
          <label className="openset-field">
            Experiment
            <select
              value={runId}
              onChange={(event) => {
                const next = atlases.find(
                  (item) => item.run_id === event.target.value,
                );
                setRunId(event.target.value);
                setProjection(
                  Object.entries(next?.projections ?? {}).find(
                    ([, info]) => info.status === "available",
                  )?.[0] ?? "pca",
                );
                setSelected(null);
              }}
            >
              {atlases.map((item) => (
                <option key={item.run_id}>{item.run_id}</option>
              ))}
            </select>
          </label>
          <label className="openset-field">
            True category
            <select
              value={classId}
              onChange={(event) => setClassId(event.target.value)}
            >
              <option value="all">All categories</option>
              {classes.map((id) => (
                <option key={id} value={id}>
                  Category {id}
                </option>
              ))}
            </select>
          </label>
          <label className="openset-field">
            Partition
            <select
              value={split}
              onChange={(event) => setSplit(event.target.value)}
            >
              <option value="all">All partitions</option>
              {[
                "train",
                "validation",
                "calibration",
                "test",
                ...(atlas.open_set
                  ? ["unknown_validation", "unknown_test"]
                  : []),
              ].map((value) => (
                <option key={value} value={value}>
                  {value.replaceAll("_", " ")}
                </option>
              ))}
            </select>
          </label>
          <label className="openset-field">
            Projection
            <select
              aria-label="Embedding projection"
              value={projection}
              onChange={(event) => {
                setProjection(event.target.value);
                setSelected(null);
              }}
            >
              {availableProjections.map((value) => (
                <option key={value} value={value}>
                  {value.toUpperCase()}
                </option>
              ))}
            </select>
          </label>
          <label className="openset-field">
            Prediction
            <select
              value={correctness}
              onChange={(event) => setCorrectness(event.target.value)}
            >
              <option value="all">All</option>
              <option value="correct">Correct</option>
              <option value="incorrect">Incorrect</option>
            </select>
          </label>
          {atlas.open_set ? (
            <label className="openset-field">
              Class status
              <select
                value={knownStatus}
                onChange={(event) => setKnownStatus(event.target.value)}
              >
                <option value="all">Known and unknown</option>
                <option value="known">Known classes</option>
                <option value="unknown">Held-out unknown classes</option>
              </select>
            </label>
          ) : null}
          <input
            className="searchbox"
            aria-label="Search sample ID"
            placeholder="Find sample ID"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </div>
        {loaded?.runId !== runId ? (
          <div className="info">Loading saved embedding points…</div>
        ) : loaded.error ? (
          <Empty
            kind="data"
            title="Embedding artifact unavailable"
            text={loaded.error}
          />
        ) : availableProjections.length ? (
          <>
            <canvas
              ref={canvasRef}
              className="embedding-canvas"
              onClick={choosePoint}
              aria-label={`${projection.toUpperCase()} projection of model embeddings; click a point to inspect its SAR chip`}
            />
            <div className="atlas-legend">
              {classes.map((id) => (
                <span key={id}>
                  <i style={{ background: classColor(id) }} />
                  Category {id}
                </span>
              ))}
              <span>
                <i className="test-key" />
                Test partition
              </span>
            </div>
            <div className="info">
              Each point is a real model embedding.{" "}
              {atlas.projections?.[projection]?.fit_scope === "train_only"
                ? `${projection.toUpperCase()} is fitted on train features only and transforms held-out samples.`
                : projection === "pca"
                  ? "PCA is fitted on training features only."
                  : `${projection.toUpperCase()} is an exploratory projection fitted on ${atlas.projections?.[projection]?.fit_sample_count?.toLocaleString() ?? "a subset of"} displayed samples.`}{" "}
              A 2D projection does not measure physical vessel similarity.{" "}
              {visible.length.toLocaleString()} points shown of{" "}
              {points.length.toLocaleString()}.
            </div>
          </>
        ) : (
          <Empty
            kind="data"
            title="Projection unavailable"
            text={atlas.projections?.[projection]?.reason ?? atlas.pca_status}
          />
        )}
      </section>
      <aside className="panel atlas-inspector">
        <div className="panelhead">
          <div>
            <div className="paneltitle">Selected sample</div>
            <div className="panelsub">Linked SAR image and model output</div>
          </div>
        </div>
        <div className="panelbody">
          {active ? (
            <>
              <div className="atlas-image">
                <Image
                  src={`/api/research/samples/${active.sample_id}/thumbnail`}
                  alt={`SAR sample ${active.sample_id}`}
                  width={400}
                  height={300}
                  unoptimized
                />
              </div>
              <div className="tablewrap">
                <table className="table">
                  <tbody>
                    <tr>
                      <th>Sample</th>
                      <td>{active.sample_id}</td>
                    </tr>
                    <tr>
                      <th>True class</th>
                      <td>
                        {active.true_class_id}
                        {active.known_class === false
                          ? " · held-out unknown"
                          : ""}
                      </td>
                    </tr>
                    <tr>
                      <th>Predicted</th>
                      <td>{active.predicted_class_id}</td>
                    </tr>
                    <tr>
                      <th>Partition</th>
                      <td>{active.split_id}</td>
                    </tr>
                    <tr>
                      <th>Confidence</th>
                      <td>{active.confidence.toFixed(3)}</td>
                    </tr>
                    {atlas.open_set ? (
                      <tr>
                        <th>Unknown score</th>
                        <td>
                          {active.unknown_score?.toFixed(3) ?? "—"}
                          {active.predicted_unknown === true
                            ? " · rejected"
                            : active.predicted_unknown === false
                              ? " · accepted"
                              : ""}
                        </td>
                      </tr>
                    ) : null}
                    <tr>
                      <th>Polarization</th>
                      <td>{active.polarization_mode ?? "Unavailable"}</td>
                    </tr>
                    <tr>
                      <th>Length</th>
                      <td>
                        {active.vessel_length_m === null
                          ? "Unavailable"
                          : `${active.vessel_length_m} m`}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <Empty
              kind="image"
              title="Select a point"
              text="Click a projected sample to inspect its thumbnail and recorded attributes."
            />
          )}
        </div>
      </aside>
    </div>
  );
}
