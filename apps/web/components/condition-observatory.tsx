"use client";

import { Empty } from "@/components/empty";
import type { ConditionReport } from "@/lib/research-data";
import { useMemo, useState } from "react";

const labels: Record<string, string> = {
  polarization_mode: "Polarization mode",
  scene_center_look_angle_deg: "Scene-center look angle (degrees)",
  vessel_length_m: "AIS-reported vessel length (m)",
  vessel_width_m: "AIS-reported vessel width (m)",
  vessel_aspect_ratio: "AIS-reported length / width",
  normalized_intensity_mean: "Normalized intensity mean",
  normalized_intensity_std: "Normalized intensity standard deviation",
  normalized_intensity_p95_minus_p5: "Normalized intensity contrast (p95 − p5)",
};
export function ConditionObservatory({
  reports,
}: {
  reports: ConditionReport[];
}) {
  const [runId, setRunId] = useState(reports[0]?.run_id ?? "");
  const report = reports.find((item) => item.run_id === runId) ?? reports[0];
  const conditions = useMemo(
    () => Object.entries(report?.conditions ?? {}),
    [report],
  );
  const [condition, setCondition] = useState(conditions[0]?.[0] ?? "");
  const selected = conditions.some(([key]) => key === condition)
    ? condition
    : (conditions[0]?.[0] ?? "");
  const analysis = report?.conditions[selected];
  if (!report)
    return (
      <Empty
        kind="data"
        title="No condition report yet"
        text="Run analyze-conditions on an experiment with held-out predictions and a sample manifest. No synthetic condition data is shown."
      />
    );
  const bins = analysis?.bins ?? [];
  const maxSupport = Math.max(1, ...bins.map((bin) => bin.sample_count));
  const width = Math.max(520, bins.length * 125 + 84),
    height = 285,
    top = 20,
    bottom = 54,
    left = 56,
    right = 15,
    plotHeight = height - top - bottom,
    plotWidth = width - left - right;
  return (
    <div>
      <div className="toolbar observatory-controls">
        <label className="openset-field">
          Experiment
          <select
            value={report.run_id}
            onChange={(event) => setRunId(event.target.value)}
          >
            {reports.map((item) => (
              <option key={item.run_id}>{item.run_id}</option>
            ))}
          </select>
        </label>
        <label className="openset-field">
          Condition
          <select
            value={selected}
            onChange={(event) => setCondition(event.target.value)}
          >
            {conditions.map(([key]) => (
              <option key={key} value={key}>
                {labels[key] ?? key}
              </option>
            ))}
          </select>
        </label>
        <span className="tag">
          {report.sample_count.toLocaleString()} TEST SAMPLES
        </span>
      </div>
      {analysis ? (
        <>
          <div className="info">
            {report.interpretation}
            {analysis.note ? ` ${analysis.note}.` : ""}
          </div>
          <div className="condition-chart-scroll">
            <svg
              className="condition-chart"
              viewBox={`0 0 ${width} ${height}`}
              role="img"
              aria-label={`Held-out accuracy by ${labels[selected] ?? selected}`}
            >
              {[0, 0.25, 0.5, 0.75, 1].map((value) => {
                const y = top + (1 - value) * plotHeight;
                return (
                  <g key={value}>
                    <line
                      x1={left}
                      y1={y}
                      x2={width - right}
                      y2={y}
                      stroke="#e4e9e7"
                    />
                    <text
                      x={left - 8}
                      y={y + 4}
                      textAnchor="end"
                      className="chart-axis"
                    >
                      {value.toFixed(2)}
                    </text>
                  </g>
                );
              })}
              {bins.map((bin, index) => {
                const slot = plotWidth / bins.length,
                  x = left + index * slot + slot / 2,
                  y = top + (1 - bin.accuracy) * plotHeight,
                  lower =
                    top +
                    (1 - bin.group_bootstrap_accuracy_ci95[0]) * plotHeight,
                  upper =
                    top +
                    (1 - bin.group_bootstrap_accuracy_ci95[1]) * plotHeight;
                return (
                  <g key={bin.bin}>
                    <line
                      x1={x}
                      y1={upper}
                      x2={x}
                      y2={lower}
                      stroke="#253e46"
                      strokeWidth="2"
                    />
                    <line
                      x1={x - 6}
                      y1={upper}
                      x2={x + 6}
                      y2={upper}
                      stroke="#253e46"
                    />
                    <line
                      x1={x - 6}
                      y1={lower}
                      x2={x + 6}
                      y2={lower}
                      stroke="#253e46"
                    />
                    <circle
                      cx={x}
                      cy={y}
                      r="6"
                      fill="#16868b"
                      stroke="white"
                      strokeWidth="2"
                    >
                      <title>
                        {bin.bin}: accuracy {bin.accuracy.toFixed(3)},
                        group-bootstrap 95% interval{" "}
                        {bin.group_bootstrap_accuracy_ci95
                          .map((v) => v.toFixed(3))
                          .join("–")}
                        , n={bin.sample_count}
                      </title>
                    </circle>
                    <text
                      x={x}
                      y={height - bottom + 18}
                      textAnchor="middle"
                      className="chart-label"
                    >
                      {bin.bin.length > 19
                        ? `${bin.bin.slice(0, 17)}…`
                        : bin.bin}
                    </text>
                    <rect
                      x={x - 22}
                      y={top + plotHeight + 22}
                      width="44"
                      height="5"
                      rx="2"
                      fill="#d5e5e2"
                    />
                    <rect
                      x={x - 22}
                      y={top + plotHeight + 22}
                      width={(44 * bin.sample_count) / maxSupport}
                      height="5"
                      rx="2"
                      fill="#748e8b"
                    />
                    <text
                      x={x}
                      y={height - 8}
                      textAnchor="middle"
                      className="chart-count"
                    >
                      n={bin.sample_count} · {bin.independent_group_count}{" "}
                      groups
                    </text>
                  </g>
                );
              })}
              <text
                x="14"
                y={top + plotHeight / 2}
                textAnchor="middle"
                transform={`rotate(-90 14 ${top + plotHeight / 2})`}
                className="chart-axis"
              >
                Accuracy
              </text>
            </svg>
          </div>
          <div className="openset-legend">
            <span>
              <i className="accuracy-key" />
              Accuracy
            </span>
            <span>
              Whiskers: group-bootstrap 95% interval · bar: relative sample
              support
            </span>
          </div>
          <p className="info">
            Missing condition values: {analysis.missing_test_samples}. Interval
            resampling unit: vessel group where verified, otherwise sample. Bins
            with few groups have unstable intervals. Confidence intervals are
            descriptive and do not remove acquisition or class confounding.
          </p>
          <div className="tablewrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Condition bin</th>
                  <th>Samples</th>
                  <th>Independent groups</th>
                  <th>Accuracy</th>
                  <th>95% group interval</th>
                  <th>Macro class recall</th>
                </tr>
              </thead>
              <tbody>
                {bins.map((bin) => (
                  <tr key={bin.bin}>
                    <td>{bin.bin}</td>
                    <td>{bin.sample_count}</td>
                    <td>{bin.independent_group_count}</td>
                    <td>{bin.accuracy.toFixed(3)}</td>
                    <td>
                      {bin.group_bootstrap_accuracy_ci95
                        .map((value) => value.toFixed(3))
                        .join(" – ")}
                    </td>
                    <td>{bin.macro_class_recall.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <Empty
          kind="data"
          title="Condition analysis unavailable"
          text={
            report.unavailable[selected]?.reason ??
            "No bins could be computed for this condition."
          }
        />
      )}
    </div>
  );
}
