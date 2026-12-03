import { Empty } from "@/components/empty";
import { getBenchmarkReports } from "@/lib/research-data";

export const dynamic = "force-dynamic";

function score(value: number | null | undefined) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(3)
    : "—";
}
function count(value: number | null | undefined) {
  return typeof value === "number" ? value.toLocaleString() : "—";
}
function milliseconds(value: number | null | undefined) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${(value * 1000).toFixed(2)} ms`
    : "—";
}

export default async function ModelBenchmark() {
  const reports = await getBenchmarkReports();
  return (
    <div className="page">
      <div className="eyebrow">Analysis / controlled model benchmark</div>
      <div className="heading">
        <div>
          <h1>Model benchmark</h1>
          <p>
            Compare category recognition across recorded runs on the same
            dataset and immutable test split.
          </p>
        </div>
      </div>
      {!reports.length ? (
        <section className="panel">
          <div className="panelbody">
            <Empty
              kind="data"
              title="No benchmark report is available"
              text="Run benchmark-runs with compatible experiment directories to summarize recorded test predictions. The platform does not fill this view with reference or fixture results."
            />
          </div>
        </section>
      ) : (
        reports.map((report, index) => (
          <div key={`${report.split_manifest_sha256}-${index}`}>
            <div className="cards" style={{ marginTop: 14 }}>
              <div className="card metric">
                <div className="metrichead">TEST SAMPLES</div>
                <div className="metricval">{count(report.sample_count)}</div>
                <div className="metricnote">Matched category predictions</div>
              </div>
              <div className="card metric">
                <div className="metrichead">VESSEL / SAMPLE GROUPS</div>
                <div className="metricval">
                  {count(report.independent_group_count)}
                </div>
                <div className="metricnote">Bootstrap units</div>
              </div>
              <div className="card metric">
                <div className="metrichead">CONFIGURATIONS</div>
                <div className="metricval">{report.configurations.length}</div>
                <div className="metricnote">Controlled run settings</div>
              </div>
              <div className="card metric">
                <div className="metrichead">BOOTSTRAP</div>
                <div className="metricval" style={{ fontSize: 17 }}>
                  {count(report.bootstrap_replicates)}
                </div>
                <div className="metricnote">Seed and group resamples</div>
              </div>
            </div>
            <section className="panel" style={{ marginTop: 14 }}>
              <div className="panelhead">
                <div>
                  <div className="paneltitle">Recorded category accuracy</div>
                  <div className="panelsub">
                    Dataset {report.sample_manifest_sha256.slice(0, 12)} · split{" "}
                    {report.split_manifest_sha256.slice(0, 12)}
                  </div>
                </div>
                <span className="tag">
                  {report.configurations.length} CONFIGURATIONS
                </span>
              </div>
              {report.configurations.length ? (
                <div className="tablewrap">
                  <table className="table">
                    <thead>
                      <tr>
                        <th>Architecture / task</th>
                        <th>Input</th>
                        <th>Budget</th>
                        <th>Seeds</th>
                        <th>Mean accuracy</th>
                        <th>Seed SD</th>
                        <th>Seed + group 95% interval</th>
                        <th>Median latency / sample</th>
                        <th>Throughput</th>
                        <th>Trade-off</th>
                      </tr>
                    </thead>
                    <tbody>
                      {report.configurations.map((item, runIndex) => {
                        const config = item.configuration;
                        const frontier =
                          report.efficiency_pareto_frontier_run_groups ?? [];
                        const onFrontier = frontier.some((group) =>
                          group.some((runId) => item.run_ids.includes(runId)),
                        );
                        return (
                          <tr
                            key={`${config.architecture}-${config.task}-${runIndex}`}
                          >
                            <td>
                              {config.architecture ?? "—"}
                              <br />
                              <small>{config.task ?? config.label_field}</small>
                            </td>
                            <td>
                              {config.input_size
                                ? `${config.input_size} px`
                                : "—"}
                            </td>
                            <td>
                              {config.parameter_count
                                ? `${count(config.parameter_count)} params`
                                : config.feature_count
                                  ? `${count(config.feature_count)} features`
                                  : "—"}
                              <br />
                              <small>
                                {config.max_epochs
                                  ? `${config.max_epochs} max epochs`
                                  : ""}
                              </small>
                            </td>
                            <td>
                              {item.seeds.join(", ") || "—"}
                              <br />
                              <small>{item.run_count} runs</small>
                            </td>
                            <td>{score(item.seed_mean_accuracy)}</td>
                            <td>{score(item.seed_standard_deviation)}</td>
                            <td>
                              {item.seed_and_group_bootstrap_accuracy_ci95
                                ? `${score(item.seed_and_group_bootstrap_accuracy_ci95[0])}–${score(item.seed_and_group_bootstrap_accuracy_ci95[1])}`
                                : (item.interval_unavailable_reason ??
                                  "Unavailable")}
                            </td>
                            <td>
                              {milliseconds(
                                item.efficiency
                                  ?.median_latency_seconds_per_sample ?? null,
                              )}
                              <br />
                              <small>
                                {item.efficiency
                                  ? `${milliseconds(item.efficiency.p95_latency_seconds_per_sample)} p95`
                                  : item.efficiency_unavailable_reason}
                              </small>
                            </td>
                            <td>
                              {item.efficiency
                                ? `${item.efficiency.mean_throughput_samples_per_second.toFixed(1)} samples/s`
                                : "—"}
                            </td>
                            <td>
                              {item.efficiency
                                ? onFrontier
                                  ? "Pareto frontier"
                                  : "Dominated"
                                : "Not profiled"}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="panelbody">
                  <Empty
                    kind="data"
                    title="No compatible configurations"
                    text="The benchmark report contains no compatible run groups."
                  />
                </div>
              )}
            </section>
            <div className="callout" style={{ marginTop: 12 }}>
              Bootstrap units: {report.bootstrap_unit}.{" "}
              {report.samples_using_fallback_units
                ? `${count(report.samples_using_fallback_units)} samples used sample-level units because vessel identity was unavailable. `
                : ""}
              Latency profiles compare only matching hardware, runtime, and
              input shapes.{" "}
              {report.efficiency_comparison_context
                ? `Comparison context: ${report.efficiency_comparison_context}. `
                : "No common profiling context is available across configurations. "}
              Intervals describe these matched test artifacts; they do not
              establish scene-held-out or cross-satellite performance.
            </div>
            {report.limitations.map((item) => (
              <p className="recognition-caveat" key={item}>
                {item}
              </p>
            ))}
          </div>
        ))
      )}
    </div>
  );
}
