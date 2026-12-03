"use client";

import { Empty } from "@/components/empty";
import type {
  ExperimentReport,
  OpenSetMethodReport,
  OpenSetReport,
} from "@/lib/research-data";
import { useEffect, useMemo, useState } from "react";

type Run = ExperimentReport & {
  metrics: NonNullable<ExperimentReport["metrics"]> & {
    open_set: OpenSetReport;
  };
};
type ValidationData = {
  schema_version: string;
  score_direction: string;
  methods: Record<
    string,
    {
      known_scores: number[];
      unknown_scores: number[];
      selected_threshold: number;
    }
  >;
};
type Loaded = { runId: string; payload?: ValidationData; error?: string };

const pct = (value: number) => `${(value * 100).toFixed(1)}%`;
const EMPTY_SCORES: number[] = [];

function CurvePanel({
  title,
  xLabel,
  yLabel,
  points,
}: {
  title: string;
  xLabel: string;
  yLabel: string;
  points: { x: number; y: number }[];
}) {
  if (!points.length)
    return (
      <section className="panel">
        <div className="panelhead">
          <div className="paneltitle">{title}</div>
        </div>
        <div className="panelbody">
          <Empty
            title="Curve unavailable"
            text="The selected run has no compatible held-out curve data."
          />
        </div>
      </section>
    );
  const coordinates = points
    .map(
      (point) =>
        `${40 + Math.max(0, Math.min(1, point.x)) * 520},${170 - Math.max(0, Math.min(1, point.y)) * 140}`,
    )
    .join(" ");
  return (
    <section className="panel">
      <div className="panelhead">
        <div>
          <div className="paneltitle">{title}</div>
          <div className="panelsub">Frozen held-out test partition</div>
        </div>
        <span className="tag">TEST CURVE</span>
      </div>
      <div className="panelbody">
        <svg
          viewBox="0 0 600 220"
          role="img"
          aria-label={`${title}: ${yLabel} versus ${xLabel}`}
          style={{ width: "100%", height: "auto" }}
        >
          <line x1="40" x2="560" y1="170" y2="170" stroke="#ccd7db" />
          <line x1="40" x2="40" y1="30" y2="170" stroke="#ccd7db" />
          <polyline
            points={coordinates}
            fill="none"
            stroke="#167e88"
            strokeWidth="3"
            strokeLinejoin="round"
          />
          {points.map((point, index) => (
            <circle
              key={index}
              cx={40 + Math.max(0, Math.min(1, point.x)) * 520}
              cy={170 - Math.max(0, Math.min(1, point.y)) * 140}
              r="2.6"
              fill="#167e88"
            >
              <title>{`${xLabel}: ${point.x.toFixed(3)} · ${yLabel}: ${point.y.toFixed(3)}`}</title>
            </circle>
          ))}
          <text
            x="300"
            y="208"
            textAnchor="middle"
            fill="#73818a"
            fontSize="12"
          >
            {xLabel}
          </text>
          <text
            x="12"
            y="100"
            textAnchor="middle"
            fill="#73818a"
            fontSize="12"
            transform="rotate(-90 12 100)"
          >
            {yLabel}
          </text>
        </svg>
      </div>
    </section>
  );
}

export function OpenSetLab({ runs }: { runs: Run[] }) {
  const [runId, setRunId] = useState(runs[0]?.run_id ?? "");
  const [methodState, setMethodState] = useState("max_softmax");
  const [thresholdDraft, setThresholdDraft] = useState<{
    runId: string;
    method: string;
    value: number;
  } | null>(null);
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const run = runs.find((item) => item.run_id === runId) ?? runs[0];
  const report = run?.metrics.open_set;
  const availableMethods = Object.entries(report?.methods ?? {})
    .filter(([, value]) => value.status !== "unavailable")
    .map(([name]) => name);
  const method = availableMethods.includes(methodState)
    ? methodState
    : (availableMethods[0] ?? "max_softmax");

  useEffect(() => {
    if (!runId) return;
    let active = true;
    fetch(`/api/research/openset/${encodeURIComponent(runId)}`)
      .then(async (response) => {
        if (!response.ok)
          throw new Error("Validation score artifact could not be loaded.");
        return response.json() as Promise<ValidationData>;
      })
      .then((payload) => {
        if (active) setLoaded({ runId, payload });
      })
      .catch((error) => {
        if (active)
          setLoaded({
            runId,
            error:
              error instanceof Error
                ? error.message
                : "Unable to load validation scores.",
          });
      });
    return () => {
      active = false;
    };
  }, [runId]);

  const source =
    loaded?.runId === runId ? loaded.payload?.methods?.[method] : undefined;
  const known = source?.known_scores ?? EMPTY_SCORES;
  const unknown = source?.unknown_scores ?? EMPTY_SCORES;
  const selectedMethod = report?.methods[method];
  const savedThreshold =
    selectedMethod && "threshold_selection" in selectedMethod
      ? selectedMethod.threshold_selection.threshold
      : 0;
  const threshold =
    thresholdDraft?.runId === runId && thresholdDraft.method === method
      ? thresholdDraft.value
      : savedThreshold;
  const bounds = useMemo(() => {
    const values = [...known, ...unknown];
    if (!values.length) return { min: 0, max: 1, step: 0.01 };
    const low = Math.min(...values),
      high = Math.max(...values),
      span = high - low || Math.max(Math.abs(low), 1);
    return {
      min: low - span * 0.05,
      max: high + span * 0.05,
      step: span / 500 || 0.01,
    };
  }, [known, unknown]);
  const validation = {
    knownFalseRejection: known.length
      ? known.filter((score) => score > threshold).length / known.length
      : 0,
    unknownRecall: unknown.length
      ? unknown.filter((score) => score > threshold).length / unknown.length
      : 0,
  };
  const balanced =
    (2 - validation.knownFalseRejection + validation.unknownRecall) / 2;
  const histogram = useMemo(() => {
    const values = [...known, ...unknown];
    if (!values.length) return null;
    const low = Math.min(...values),
      high = Math.max(...values),
      range = high - low || 1,
      bins = Array.from({ length: 28 }, () => ({ known: 0, unknown: 0 }));
    const fill = (scores: number[], key: "known" | "unknown") =>
      scores.forEach((score) => {
        const index = Math.min(27, Math.floor(((score - low) / range) * 28));
        bins[index][key] += 1 / scores.length;
      });
    fill(known, "known");
    fill(unknown, "unknown");
    return { low, high: high === low ? low + 1 : high, bins };
  }, [known, unknown]);

  if (!run || !report)
    return (
      <Empty
        kind="data"
        title="No open-set runs recorded"
        text="Generate a split with disjoint unknown validation and test categories, then train with the unknown-category-heldout-v1 protocol. No fixture metrics are included."
      />
    );

  const thresholdX = histogram
    ? 40 +
      Math.max(
        0,
        Math.min(
          1,
          (threshold - histogram.low) / (histogram.high - histogram.low),
        ),
      ) *
        540
    : 40;
  const testMetrics =
    selectedMethod && "test" in selectedMethod ? selectedMethod.test : null;
  const oscrPoints =
    testMetrics?.oscr_curve?.map((point) => ({
      x: point.false_positive_rate,
      y: point.correct_classification_rate,
    })) ?? [];
  const riskCoveragePoints =
    testMetrics?.risk_coverage_curve?.map((point) => ({
      x: point.coverage,
      y: point.risk,
    })) ?? [];
  return (
    <div className="openset-lab">
      <div className="toolbar openset-controls">
        <label className="openset-field">
          Experiment
          <select
            value={runId}
            onChange={(event) => {
              setRunId(event.target.value);
              setThresholdDraft(null);
            }}
          >
            {runs.map((item) => (
              <option key={item.run_id} value={item.run_id}>
                {item.run_id} · {item.architecture}
              </option>
            ))}
          </select>
        </label>
        <label className="openset-field">
          Rejection score
          <select
            value={method}
            onChange={(event) => {
              setMethodState(event.target.value);
              setThresholdDraft(null);
            }}
          >
            {availableMethods.map((value) => (
              <option key={value} value={value}>
                {value.replaceAll("_", " ")}
              </option>
            ))}
          </select>
        </label>
        <span className="tag">{report.protocol}</span>
      </div>
      {loaded?.runId === runId && loaded.error ? (
        <div className="callout">{loaded.error}</div>
      ) : null}
      {source && histogram ? (
        <>
          <div className="openset-summary">
            <div className="card metric">
              <div className="metrichead">KNOWN VALIDATION</div>
              <div className="metricval">{known.length.toLocaleString()}</div>
              <div className="metricnote">
                Known categories · separate vessels
              </div>
            </div>
            <div className="card metric">
              <div className="metrichead">UNKNOWN VALIDATION</div>
              <div className="metricval">{unknown.length.toLocaleString()}</div>
              <div className="metricnote">
                Held-out categories{" "}
                {report.unknown_validation_categories.join(", ")}
              </div>
            </div>
            <div className="card metric">
              <div className="metrichead">VALIDATION BALANCED ACCURACY</div>
              <div className="metricval">{balanced.toFixed(3)}</div>
              <div className="metricnote">Exploratory threshold</div>
            </div>
            <div className="card metric">
              <div className="metrichead">SAVED THRESHOLD</div>
              <div className="metricval mono" style={{ fontSize: 18 }}>
                {savedThreshold.toPrecision(4)}
              </div>
              <div className="metricnote">Selected by validation protocol</div>
            </div>
          </div>
          <section className="panel openset-chart-panel">
            <div className="panelhead">
              <div>
                <div className="paneltitle">Validation score distributions</div>
                <div className="panelsub">
                  Larger scores indicate more unknown · density normalized
                  within each group
                </div>
              </div>
              <span className="tag">VALIDATION ONLY</span>
            </div>
            <div className="panelbody">
              <svg
                className="openset-histogram"
                viewBox="0 0 600 210"
                role="img"
                aria-label={`${method.replaceAll("_", " ")} score distribution for known and unknown validation samples`}
              >
                <line x1="40" x2="580" y1="170" y2="170" stroke="#ccd7db" />
                {histogram.bins.map((bin, index) => {
                  const x = 40 + index * (540 / 28),
                    width = 540 / 28 - 1;
                  return (
                    <g key={index}>
                      <rect
                        x={x}
                        y={170 - bin.known * 140}
                        width={width / 2}
                        height={bin.known * 140}
                        fill="#167e88"
                        opacity=".78"
                      />
                      <rect
                        x={x + width / 2}
                        y={170 - bin.unknown * 140}
                        width={width / 2}
                        height={bin.unknown * 140}
                        fill="#d69a42"
                        opacity=".8"
                      />
                    </g>
                  );
                })}
                <line
                  x1={thresholdX}
                  x2={thresholdX}
                  y1="18"
                  y2="173"
                  stroke="#263a43"
                  strokeWidth="2"
                  strokeDasharray="5 4"
                />
                <text x="40" y="195" fill="#73818a" fontSize="11">
                  {histogram.low.toPrecision(3)}
                </text>
                <text
                  x="580"
                  y="195"
                  fill="#73818a"
                  fontSize="11"
                  textAnchor="end"
                >
                  {histogram.high.toPrecision(3)}
                </text>
              </svg>
              <div className="openset-legend">
                <span>
                  <i className="known-key" />
                  Known validation
                </span>
                <span>
                  <i className="unknown-key" />
                  Unknown validation
                </span>
                <span>
                  <i className="threshold-key" />
                  Current threshold
                </span>
              </div>
              <label className="threshold-control">
                Explore validation threshold{" "}
                <strong className="mono">{threshold.toPrecision(5)}</strong>
                <input
                  type="range"
                  aria-label="Explore validation rejection threshold"
                  min={bounds.min}
                  max={bounds.max}
                  step={bounds.step}
                  value={threshold}
                  onChange={(event) =>
                    setThresholdDraft({
                      runId,
                      method,
                      value: Number(event.target.value),
                    })
                  }
                />
              </label>
              <div className="openset-rates">
                <span>
                  Known false rejection{" "}
                  <strong>{pct(validation.knownFalseRejection)}</strong>
                </span>
                <span>
                  Unknown validation recall{" "}
                  <strong>{pct(validation.unknownRecall)}</strong>
                </span>
                <span>
                  Balanced accuracy <strong>{balanced.toFixed(3)}</strong>
                </span>
              </div>
              <div className="info openset-note">
                The slider explores validation data only and does not overwrite
                the selected operating threshold. Thresholds are not selected
                from test performance.
              </div>
            </div>
          </section>
          <section className="panel openset-test-panel">
            <div className="panelhead">
              <div>
                <div className="paneltitle">
                  Frozen held-out test evaluation
                </div>
                <div className="panelsub">
                  Unknown test categories{" "}
                  {report.unknown_test_categories.join(", ")} · disjoint from
                  threshold-selection categories
                </div>
              </div>
              <span className="tag">SAVED OPERATING POINT</span>
            </div>
            <div className="tablewrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>Score method</th>
                    <th>Unknown AUROC</th>
                    <th>Unknown AUPR</th>
                    <th>FPR @ 95% TPR</th>
                    <th>OSCR AUC</th>
                    <th>Known false rejection</th>
                    <th>Unknown recall</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(report.methods)
                    .filter(
                      (
                        entry,
                      ): entry is [
                        string,
                        Extract<OpenSetMethodReport, { test: unknown }>,
                      ] => "test" in entry[1],
                    )
                    .map(([name, metrics]) => (
                      <tr key={name}>
                        <td>{name.replaceAll("_", " ")}</td>
                        <td>{metrics.test.unknown_auroc.toFixed(3)}</td>
                        <td>{metrics.test.unknown_aupr.toFixed(3)}</td>
                        <td>{metrics.test.fpr_at_95_unknown_tpr.toFixed(3)}</td>
                        <td>{metrics.test.oscr_auc?.toFixed(3) ?? "—"}</td>
                        <td>{pct(metrics.test.known_false_rejection_rate)}</td>
                        <td>{pct(metrics.test.unknown_rejection_recall)}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
            {Object.entries(report.methods)
              .filter(
                (
                  entry,
                ): entry is [
                  string,
                  Extract<OpenSetMethodReport, { status: "unavailable" }>,
                ] => entry[1].status === "unavailable",
              )
              .map(([name, value]) => (
                <div className="info" key={name}>
                  {name.replaceAll("_", " ")} unavailable: {value.reason}
                </div>
              ))}
            <div className="panelbody info">
              Test thresholds were fixed using known validation samples and
              separate held-out unknown validation categories. The unknown flag
              indicates mismatch with known training categories; it does not
              identify the actual class.
            </div>
          </section>
          <div className="gridmain">
            <CurvePanel
              title="Open-set classification rate"
              xLabel="Unknown false-positive rate"
              yLabel="Correct known classification rate"
              points={oscrPoints}
            />
            <CurvePanel
              title="Selective risk and coverage"
              xLabel="Known coverage"
              yLabel="Known error risk"
              points={riskCoveragePoints}
            />
          </div>
        </>
      ) : (
        <div className="panel">
          <div className="panelbody">
            <Empty
              title="Loading validation score artifact"
              text="The threshold laboratory reads validation scores from the selected local experiment."
            />
          </div>
        </div>
      )}
    </div>
  );
}
