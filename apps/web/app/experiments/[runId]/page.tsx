import { Empty } from "@/components/empty";
import { buildReproductionCommand } from "@/lib/reproduction-command.mjs";
import { experimentMetric, getExperimentById } from "@/lib/research-data";
import Link from "next/link";
import { notFound } from "next/navigation";

export const dynamic = "force-dynamic";
type Props = { params: Promise<{ runId: string }> };

function fmt(value: number | null | undefined, digits = 3) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(digits)
    : "—";
}

export default async function ExperimentDetail({ params }: Props) {
  const { runId } = await params;
  const run = await getExperimentById(runId);
  if (!run) notFound();

  const head = run.task?.startsWith("hierarchical-") ? "subcategory" : null;
  const accuracy = head
    ? experimentMetric(run, "test", head, "accuracy")
    : experimentMetric(run, "test", "accuracy");
  const macroF1 = head
    ? experimentMetric(run, "test", head, "macro_f1")
    : experimentMetric(run, "test", "macro_f1");
  const temperature = experimentMetric(run, "calibration", "temperature");
  const ece = experimentMetric(
    run,
    "calibration",
    "calibrated",
    "expected_calibration_error",
  );
  const repro = buildReproductionCommand(run);
  const history = Array.isArray(run.training_history)
    ? run.training_history
    : [];

  return (
    <div className="page">
      <div className="eyebrow">
        <Link href="/experiments">Analysis / experiment registry</Link> /{" "}
        <code>{run.run_id}</code>
      </div>
      <div className="heading">
        <div>
          <h1>{run.architecture ?? run.run_id}</h1>
          <p>
            Run <code>{run.run_id}</code> · {run.task ?? "Recorded experiment"}
          </p>
        </div>
        <Link className="tag" href="/experiments">
          Back to registry
        </Link>
      </div>

      <div className="cards">
        <div className="card metric">
          <div className="metrichead">ACCURACY</div>
          <div className="metricval">{fmt(accuracy)}</div>
          <div className="metricnote">Held-out test partition</div>
        </div>
        <div className="card metric">
          <div className="metrichead">MACRO-F1</div>
          <div className="metricval">{fmt(macroF1)}</div>
          <div className="metricnote">Held-out test partition</div>
        </div>
        <div className="card metric">
          <div className="metrichead">TEMPERATURE</div>
          <div className="metricval">{fmt(temperature)}</div>
          <div className="metricnote">
            ECE {fmt(ece)}
          </div>
        </div>
        <div className="card metric">
          <div className="metrichead">OPEN-SET</div>
          <div className="metricval" style={{ fontSize: 16 }}>
            {run.metrics?.open_set?.protocol ?? "Not evaluated"}
          </div>
          <div className="metricnote">
            {run.metrics?.open_set
              ? `${Object.keys(run.metrics.open_set.methods).length} methods`
              : "Closed-set run"}
          </div>
        </div>
      </div>

      <section className="panel" style={{ marginTop: 14 }}>
        <div className="panelbody">
          <h2>Configuration &amp; environment</h2>
          <div className="tablewrap">
            <table className="table">
              <tbody>
                <tr>
                  <th>Dataset / split</th>
                  <td>
                    {run.dataset_version ?? "—"} · {run.split_protocol ?? "—"} (seed{" "}
                    {run.split_seed ?? "—"})
                  </td>
                </tr>
                <tr>
                  <th>Hardware</th>
                  <td>
                    {run.device ?? "—"}
                    {run.cpu_threads ? ` (${run.cpu_threads} threads)` : ""}
                  </td>
                </tr>
                <tr>
                  <th>Training</th>
                  <td>
                    {run.optimizer ?? "—"} · lr {run.learning_rate ?? "—"} · batch{" "}
                    {run.batch_size ?? "—"} · epochs {run.epochs_completed ?? "—"}/
                    {run.max_epochs ?? "—"} · seed {run.seed ?? "—"}
                  </td>
                </tr>
                <tr>
                  <th>Git commit</th>
                  <td>
                    <code>{run.git_commit ?? "Not recorded"}</code>
                  </td>
                </tr>
                <tr>
                  <th>Split SHA-256</th>
                  <td>
                    <code>
                      {run.provenance?.split_manifest_sha256 ?? "Not recorded"}
                    </code>
                  </td>
                </tr>
                <tr>
                  <th>MLflow tracking</th>
                  <td>
                    {run.tracking
                      ? `${run.tracking.provider ?? "MLflow"} · ${run.tracking.run_id ?? "—"} (${run.tracking.status ?? "—"})`
                      : "Not recorded"}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section className="panel" style={{ marginTop: 14 }}>
        <div className="panelbody">
          <h2>Reproduction command</h2>
          {repro ? (
            <pre className="command" style={{ overflowX: "auto", padding: 12 }}>
              <code>{repro}</code>
            </pre>
          ) : (
            <Empty
              kind="data"
              title="No reproduction command"
              text="The recorded task type does not map to a supported training CLI command."
            />
          )}
        </div>
      </section>

      <section className="panel" style={{ marginTop: 14 }}>
        <div className="panelbody">
          <h2>Training history</h2>
          {history.length === 0 ? (
            <Empty
              kind="chart"
              title="No epoch history recorded"
              text="Non-iterative or classical runs do not emit per-epoch training curves."
            />
          ) : (
            <div className="tablewrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>Epoch</th>
                    <th>Train loss</th>
                    <th>Val loss</th>
                    <th>Val accuracy</th>
                    <th>Val macro-F1</th>
                    <th>LR</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((row, idx) => (
                    <tr key={row.epoch ?? idx}>
                      <td>{row.epoch ?? idx + 1}</td>
                      <td>{fmt(row.train_loss, 4)}</td>
                      <td>{fmt(row.validation_loss, 4)}</td>
                      <td>{fmt(row.validation_accuracy)}</td>
                      <td>{fmt(row.validation_macro_f1)}</td>
                      <td>{row.learning_rate ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
