"use client";

import type { SampleRecord } from "@/lib/research-data";
import Image from "next/image";
import { useEffect, useMemo, useState } from "react";

type ModelInfo = {
  model_id: string | null;
  model_version: string | null;
  task: string;
  contract_version: string;
  input_shape: number[];
  supported_classes: number[];
  open_set_method: string | null;
};
type ModelStatus = {
  available: boolean;
  model: ModelInfo | null;
  models: ModelInfo[];
  reason: string | null;
};
type SamplePage = { samples: SampleRecord[]; total: number };
type ClassProbability = { class_id: number; probability: number };
type Prediction = {
  class_id: number;
  probabilities: ClassProbability[];
  predicted_status: string;
  open_set_score: number | null;
  open_set_method: string | null;
  open_set_threshold: number | null;
  model_id: string | null;
  model_version: string | null;
  hierarchy?: {
    object_status: string;
    category_id: number;
    subcategory_id: string | null;
    subcategory_probability: number | null;
    subcategory_probabilities: { class_id: string; probability: number }[];
    resolution: string;
    min_subcategory_confidence: number;
  };
};
type Result = {
  sample: SampleRecord;
  prediction: Prediction;
  preprocessing: {
    source_side: number;
    model_side: number;
    representation: string;
    resize: string;
  };
};
type Explanation = {
  method: string;
  target_class_id: number | null;
  predicted_class_id: number | null;
  overlay_description: string | null;
  limitations: string[];
  image_url: string;
};

export function RecognitionLab() {
  const [samples, setSamples] = useState<SampleRecord[]>([]);
  const [sampleStatus, setSampleStatus] = useState<
    "loading" | "ready" | "empty" | "error"
  >("loading");
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [selectedModel, setSelectedModel] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [comparison, setComparison] = useState<Result[]>([]);
  const [explanations, setExplanations] = useState<Explanation[]>([]);
  const [explanationMethod, setExplanationMethod] = useState("");
  const [explanationsLoading, setExplanationsLoading] = useState(false);
  const [error, setError] = useState("");
  const [running, setRunning] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/research/samples?limit=100", { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok)
          throw new Error("The local sample index could not be read.");
        return response.json() as Promise<SamplePage>;
      })
      .then((page) => {
        setSamples(page.samples);
        setSelectedId(page.samples[0]?.sample_id ?? "");
        setSampleStatus(page.samples.length ? "ready" : "empty");
      })
      .catch((reason) => {
        if (reason.name !== "AbortError") {
          setSampleStatus("error");
          setError(reason.message);
        }
      });
    fetch("/api/research/inference", { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok)
          throw new Error("Inference status could not be read.");
        return response.json() as Promise<ModelStatus>;
      })
      .then((status) => {
        setModelStatus(status);
        setSelectedModel(status.models?.[0]?.model_id ?? "");
      })
      .catch((reason) => {
        if (reason.name !== "AbortError")
          setModelStatus({
            available: false,
            model: null,
            models: [],
            reason: "Inference service status is unavailable.",
          });
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const runId = result?.prediction.model_id;
    if (!result || !runId) return;
    const controller = new AbortController();
    fetch(
      `/api/research/explanations?run_id=${encodeURIComponent(runId)}&sample_id=${encodeURIComponent(result.sample.sample_id)}`,
      { signal: controller.signal },
    )
      .then(async (response) => {
        if (!response.ok)
          throw new Error("Saved explanation metadata is unavailable.");
        return response.json() as Promise<{ methods: Explanation[] }>;
      })
      .then((payload) => {
        if (!controller.signal.aborted) {
          setExplanations(payload.methods);
          setExplanationMethod(payload.methods[0]?.method ?? "");
        }
      })
      .catch((reason) => {
        if (reason.name !== "AbortError") {
          setExplanations([]);
          setExplanationMethod("");
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setExplanationsLoading(false);
      });
    return () => controller.abort();
  }, [result]);

  const selectedSample =
    samples.find((sample) => sample.sample_id === selectedId) ?? null;
  const ranked = useMemo(
    () =>
      result
        ? [...result.prediction.probabilities].sort(
            (a, b) => b.probability - a.probability,
          )
        : [],
    [result],
  );
  const rankedSubcategories = useMemo(
    () =>
      result?.prediction.hierarchy
        ? [...result.prediction.hierarchy.subcategory_probabilities].sort(
            (a, b) => b.probability - a.probability,
          )
        : [],
    [result],
  );
  async function infer() {
    if (!selectedId || !modelStatus?.available) return;
    setRunning(true);
    setError("");
    setResult(null);
    setComparison([]);
    setExplanations([]);
    setExplanationMethod("");
    setExplanationsLoading(true);
    let runHasId = false;
    try {
      const response = await fetch("/api/research/inference", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sample_id: selectedId,
          model_id: selectedModel || undefined,
        }),
      });
      const payload = (await response.json()) as Result | { error: string };
      if (!response.ok)
        throw new Error(
          "error" in payload ? payload.error : "Inference failed.",
        );
      const value = payload as Result;
      runHasId = Boolean(value.prediction.model_id);
      setResult(value);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Inference failed.");
    } finally {
      setRunning(false);
      if (!runHasId) setExplanationsLoading(false);
    }
  }
  async function compareModels() {
    if (!selectedId || !modelStatus?.models?.length) return;
    setRunning(true);
    setError("");
    setResult(null);
    setComparison([]);
    setExplanations([]);
    setExplanationMethod("");
    setExplanationsLoading(false);
    try {
      const values: Result[] = [];
      for (const model of modelStatus.models) {
        const response = await fetch("/api/research/inference", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sample_id: selectedId,
            model_id: model.model_id ?? undefined,
          }),
        });
        const payload = (await response.json()) as Result | { error: string };
        if (!response.ok)
          throw new Error(
            "error" in payload
              ? payload.error
              : `Inference failed for ${model.model_id ?? model.task}.`,
          );
        values.push(payload as Result);
      }
      setComparison(values);
    } catch (reason) {
      setError(
        reason instanceof Error ? reason.message : "Model comparison failed.",
      );
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="recognition-workspace">
      <section className="panel recognition-panel">
        <div className="panelhead">
          <div>
            <div className="paneltitle">Inference input</div>
            <div className="panelsub">
              Only locally indexed samples with validated normalized intensity
              arrays are eligible.
            </div>
          </div>
          <span className={`tag ${modelStatus?.available ? "" : "warning"}`}>
            {modelStatus?.available ? "MODEL READY" : "MODEL UNAVAILABLE"}
          </span>
        </div>
        <div className="recognition-input">
          <div className="recognition-preview">
            {selectedSample ? (
              <Image
                src={`/api/research/samples/${selectedSample.sample_id}/thumbnail`}
                alt={`Normalized intensity SAR sample ${selectedSample.sample_id}`}
                fill
                sizes="(max-width: 800px) 100vw, 45vw"
                unoptimized
                onError={(event) => {
                  event.currentTarget.style.visibility = "hidden";
                }}
              />
            ) : (
              <div className="recognition-placeholder">
                {sampleStatus === "loading"
                  ? "Loading local sample index…"
                  : sampleStatus === "empty"
                    ? "No local samples available"
                    : "Sample index unavailable"}
              </div>
            )}
          </div>
          <div className="recognition-controls">
            <label className="openset-field" htmlFor="recognition-sample">
              Indexed SAR sample
            </label>
            <select
              id="recognition-sample"
              value={selectedId}
              onChange={(event) => {
                setSelectedId(event.target.value);
                setResult(null);
                setComparison([]);
                setExplanations([]);
                setExplanationMethod("");
                setExplanationsLoading(false);
                setError("");
              }}
              disabled={sampleStatus !== "ready"}
            >
              {samples.map((sample) => (
                <option key={sample.sample_id} value={sample.sample_id}>
                  {sample.sample_id} · {sample.is_ship ? "ship" : "non-ship"} ·
                  C{sample.category_id ?? "—"} / S{sample.subcategory_id ?? "—"}
                </option>
              ))}
            </select>
            {selectedSample && (
              <dl className="recognition-metadata">
                <dt>Sample ID</dt>
                <dd>{selectedSample.sample_id}</dd>
                <dt>Reference label</dt>
                <dd>
                  {selectedSample.is_ship
                    ? `Ship · category ${selectedSample.category_id ?? "—"} · subtype ${selectedSample.subcategory_id ?? "—"}`
                    : "Non-ship"}
                </dd>
                <dt>Source dimensions</dt>
                <dd>
                  {selectedSample.image_width && selectedSample.image_height
                    ? `${selectedSample.image_width} × ${selectedSample.image_height}`
                    : "Unavailable"}
                </dd>
                <dt>Polarization</dt>
                <dd>{selectedSample.polarization_mode ?? "Unavailable"}</dd>
              </dl>
            )}
            <label className="openset-field" htmlFor="recognition-model">
              Model
            </label>
            <select
              id="recognition-model"
              value={selectedModel}
              onChange={(event) => {
                setSelectedModel(event.target.value);
                setResult(null);
                setComparison([]);
              }}
              disabled={!modelStatus?.models?.length || running}
            >
              {(modelStatus?.models ?? []).map((model, index) => (
                <option
                  key={model.model_id ?? `default-${index}`}
                  value={model.model_id ?? ""}
                >
                  {model.model_id ?? model.task} ·{" "}
                  {model.model_version ?? "version not set"} ·{" "}
                  {model.input_shape[1]} px
                </option>
              ))}
            </select>
            <div className="recognition-model-info">
              <div className="eyebrow">Configured models</div>
              {(modelStatus?.models?.length ?? 0) > 0 ? (
                <span>
                  {modelStatus?.models?.length} verified model contract
                  {modelStatus?.models?.length === 1 ? "" : "s"} available
                </span>
              ) : (
                <span>
                  {modelStatus?.reason ?? "Checking local inference service…"}
                </span>
              )}
            </div>
            <button
              className="button primary"
              type="button"
              disabled={!selectedId || !modelStatus?.available || running}
              onClick={infer}
            >
              {running ? "Running inference…" : "Run inference"}
            </button>
            {(modelStatus?.models?.length ?? 0) > 1 && (
              <button
                className="button"
                type="button"
                disabled={!selectedId || running}
                onClick={compareModels}
              >
                {running
                  ? "Comparing models…"
                  : "Compare all configured models"}
              </button>
            )}
            {error && (
              <div className="callout error" role="alert">
                {error}
              </div>
            )}
            <p className="recognition-caveat">
              Inference uses the selected model and stored normalized intensity
              array. Comparison runs every configured model against the same
              sample; models with different input sizes are resized to their own
              contracts.
            </p>
          </div>
        </div>
      </section>

      <section className="panel recognition-panel">
        <div className="panelhead">
          <div>
            <div className="paneltitle">Prediction inspection</div>
            <div className="panelsub">
              Model outputs are shown as recorded; an uncalibrated score is not
              an unknown-class probability.
            </div>
          </div>
          {result && (
            <span className="tag">
              {result.prediction.predicted_status
                .replaceAll("_", " ")
                .toUpperCase()}
            </span>
          )}
        </div>
        {comparison.length > 0 ? (
          <div className="recognition-results">
            <div className="recognition-model-comparison">
              {comparison.map((item) => (
                <article
                  className="recognition-summary"
                  key={`${item.prediction.model_id}-${item.prediction.model_version}`}
                >
                  <span className="eyebrow">
                    {item.prediction.model_id ??
                      item.prediction.model_version ??
                      "Model"}
                  </span>
                  <strong>
                    {item.prediction.hierarchy
                      ? `Category ${item.prediction.hierarchy.category_id}`
                      : `Class ${item.prediction.class_id}`}
                  </strong>
                  <span>
                    {item.prediction.model_version ?? "Version not set"} ·{" "}
                    {item.prediction.predicted_status.replaceAll("_", " ")}
                  </span>
                  <div className="eyebrow">Top class scores</div>
                  {[...item.prediction.probabilities]
                    .sort((a, b) => b.probability - a.probability)
                    .slice(0, 5)
                    .map((score) => (
                      <span key={score.class_id}>
                        Class {score.class_id}:{" "}
                        {(score.probability * 100).toFixed(2)}%
                      </span>
                    ))}
                  {item.prediction.open_set_score !== null && (
                    <span>
                      Open-set score:{" "}
                      {item.prediction.open_set_score.toFixed(5)} (
                      {item.prediction.open_set_method})
                    </span>
                  )}
                  <span>
                    Input: {item.preprocessing.source_side} →{" "}
                    {item.preprocessing.model_side}px
                  </span>
                </article>
              ))}
            </div>
            <div className="info">
              Each result is a model output for this sample. Scores are
              comparable only when class definitions and calibration protocols
              match.
            </div>
          </div>
        ) : !result ? (
          <div className="recognition-empty">
            Run a configured model on an indexed sample to inspect its output.
          </div>
        ) : (
          <div className="recognition-results">
            <div className="recognition-summary">
              <span className="eyebrow">Predicted class</span>
              <strong>
                {result.prediction.hierarchy
                  ? `Category ${result.prediction.hierarchy.category_id}`
                  : `Class ${result.prediction.class_id}`}
              </strong>
              <span>
                {result.prediction.model_id ?? "Model ID not set"} ·{" "}
                {result.prediction.model_version ?? "Version not set"}
              </span>
            </div>
            {result.prediction.hierarchy && (
              <div className="recognition-summary">
                <span className="eyebrow">Taxonomy resolution</span>
                <strong>
                  {result.prediction.hierarchy.subcategory_id ??
                    `Category ${result.prediction.hierarchy.category_id} only`}
                </strong>
                <span>
                  {result.prediction.hierarchy.object_status} ·{" "}
                  {result.prediction.hierarchy.resolution}
                  {result.prediction.hierarchy.subcategory_probability === null
                    ? ""
                    : ` · parent-conditional child confidence ${(result.prediction.hierarchy.subcategory_probability * 100).toFixed(2)}%`}{" "}
                  · minimum child confidence{" "}
                  {(
                    result.prediction.hierarchy.min_subcategory_confidence * 100
                  ).toFixed(1)}
                  %
                </span>
              </div>
            )}
            {result.prediction.open_set_score !== null && (
              <div className="recognition-summary">
                <span className="eyebrow">Open-set score</span>
                <strong>{result.prediction.open_set_score.toFixed(5)}</strong>
                <span>
                  {result.prediction.open_set_method} · threshold{" "}
                  {result.prediction.open_set_threshold?.toFixed(5) ?? "—"}
                </span>
              </div>
            )}
            <div className="recognition-probabilities">
              <div className="eyebrow">Ranked class scores</div>
              {ranked.slice(0, 10).map((item, index) => (
                <div className="recognition-probability" key={item.class_id}>
                  <span>
                    {index + 1}. Class {item.class_id}
                  </span>
                  <span>{(item.probability * 100).toFixed(2)}%</span>
                  <i>
                    <b
                      style={{
                        width: `${Math.max(0, Math.min(100, item.probability * 100))}%`,
                      }}
                    />
                  </i>
                </div>
              ))}
            </div>
            {result.prediction.hierarchy && (
              <div className="recognition-probabilities">
                <div className="eyebrow">
                  Subtype scores · globally normalized
                </div>
                {rankedSubcategories.slice(0, 10).map((item, index) => (
                  <div className="recognition-probability" key={item.class_id}>
                    <span>
                      {index + 1}. {item.class_id}
                    </span>
                    <span>{(item.probability * 100).toFixed(2)}%</span>
                    <i>
                      <b
                        style={{
                          width: `${Math.max(0, Math.min(100, item.probability * 100))}%`,
                        }}
                      />
                    </i>
                  </div>
                ))}
              </div>
            )}
            <section className="recognition-explanation">
              <div className="eyebrow">Attribution overlay</div>
              {!result.prediction.model_id ? (
                <div className="info">
                  This model has no run identifier for saved explanations.
                </div>
              ) : explanationsLoading ? (
                <div className="info">
                  Checking saved explanation artifacts…
                </div>
              ) : explanations.length ? (
                <>
                  <label
                    className="openset-field"
                    htmlFor="recognition-explanation-method"
                  >
                    Method
                  </label>
                  <select
                    id="recognition-explanation-method"
                    value={explanationMethod}
                    onChange={(event) =>
                      setExplanationMethod(event.target.value)
                    }
                  >
                    {explanations.map((item) => (
                      <option key={item.method} value={item.method}>
                        {item.method.replaceAll("_", " ")}
                      </option>
                    ))}
                  </select>
                  {(() => {
                    const item = explanations.find(
                      (value) => value.method === explanationMethod,
                    );
                    return item ? (
                      <>
                        <Image
                          src={item.image_url}
                          alt={`${item.method.replaceAll("_", " ")} attribution overlay for sample ${result.sample.sample_id}`}
                          width={640}
                          height={640}
                          unoptimized
                        />
                        <div className="info">
                          {item.overlay_description ??
                            "Display-only attribution overlay."}{" "}
                          Target class {item.target_class_id ?? "—"} · model
                          prediction {item.predicted_class_id ?? "—"}.
                        </div>
                        <div className="info">
                          Attribution highlights model sensitivity and is not a
                          segmentation mask or causal explanation.
                        </div>
                      </>
                    ) : null;
                  })()}
                </>
              ) : (
                <div className="info">
                  No saved explanation artifact is available for this sample and
                  model.
                </div>
              )}
            </section>
            <div className="info">
              Preprocessing: {result.preprocessing.source_side} →{" "}
              {result.preprocessing.model_side} px,{" "}
              {result.preprocessing.representation},{" "}
              {result.preprocessing.resize}.
            </div>
            {result.prediction.hierarchy && (
              <div className="info">
                Selected subtype confidence is conditional on the predicted
                category. The list of subtype scores is globally normalized.
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
