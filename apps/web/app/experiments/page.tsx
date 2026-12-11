import { Empty } from "@/components/empty";
import { experimentMetric, getExperiments } from "@/lib/research-data";
import Link from "next/link";
export const dynamic = "force-dynamic";
export default async function Experiments() {
  const runs = await getExperiments();
  return (
    <div className="page">
      <div className="eyebrow">Analysis / experiment registry</div>
      <div className="heading">
        <div>
          <h1>Experiment registry</h1>
          <p>
            Completed local runs with their configuration and held-out
            evaluation artifacts.
          </p>
        </div>
      </div>
      <div className="cards">
        <div className="card metric">
          <div className="metrichead">COMPLETED</div>
          <div className="metricval">{runs.length}</div>
          <div className="metricnote">Local experiment reports</div>
        </div>
        <div className="card metric">
          <div className="metrichead">PROMOTED MODELS</div>
          <div className="metricval">0</div>
          <div className="metricnote">Promotion workflow not configured</div>
        </div>
        <div className="card metric">
          <div className="metrichead">EVALUATION SPLITS</div>
          <div className="metricval">
            {
              new Set(
                runs
                  .map((run) => run.provenance?.split_manifest_sha256)
                  .filter(Boolean),
              ).size
            }
          </div>
          <div className="metricnote">Run records loaded</div>
        </div>
        <div className="card metric">
          <div className="metrichead">LATEST ACTIVITY</div>
          <div className="metricval" style={{ fontSize: 18 }}>
            {runs[0]?.run_id.slice(0, 15) ?? "—"}
          </div>
          <div className="metricnote">From local artifact records</div>
        </div>
      </div>
      <div className="toolbar">
        <span className="tag">{runs.length} RUNS</span>
      </div>
      <section className="panel">
        {runs.length === 0 ? (
          <div className="panelbody">
            <Empty
              kind="data"
              title="Experiment registry is empty"
              text="Train and evaluate a model to create local MLflow and metrics artifacts. Metrics are never synthesized."
            />
          </div>
        ) : (
          <div className="tablewrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Architecture</th>
                  <th>Task / label space</th>
                  <th>Dataset / split</th>
                  <th>Macro-F1</th>
                  <th>Accuracy</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => {
                  const head = run.task?.startsWith("hierarchical-")
                    ? "subcategory"
                    : null;
                  return (
                    <tr key={run.run_id}>
                      <td>
                        <Link href={`/experiments/${encodeURIComponent(run.run_id)}`}>
                          <code>{run.run_id}</code>
                        </Link>
                      </td>
                      <td>{run.architecture ?? "—"}</td>
                      <td>
                        {run.task ===
                        "hierarchical-object-category-subcategory-classification"
                          ? "Object + category + subcategory"
                          : (run.label_field ?? run.task ?? "—")}
                      </td>
                      <td>
                        {run.dataset_version ?? "FUSAR-Ship · split recorded"}
                      </td>
                      <td>
                        {(head
                          ? experimentMetric(run, "test", head, "macro_f1")
                          : experimentMetric(run, "test", "macro_f1")
                        )?.toFixed(3) ?? "—"}
                      </td>
                      <td>
                        {(head
                          ? experimentMetric(run, "test", head, "accuracy")
                          : experimentMetric(run, "test", "accuracy")
                        )?.toFixed(3) ?? "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
      <div className="callout">
        Compare runs only when labels, data fingerprints, and split protocols
        match. A single score does not define a universal best model.
      </div>
    </div>
  );
}
