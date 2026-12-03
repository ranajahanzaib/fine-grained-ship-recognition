import { Empty } from "@/components/empty";
import {
  experimentMetric,
  getExperiments,
  type ExperimentReport,
} from "@/lib/research-data";

export const dynamic = "force-dynamic";

function categories(run: ExperimentReport): number[] | null {
  if (Array.isArray(run.class_ids)) return run.class_ids;
  if (
    run.class_ids &&
    typeof run.class_ids === "object" &&
    Array.isArray(run.class_ids.category)
  )
    return run.class_ids.category;
  return null;
}
function compatible(flat: ExperimentReport, hier: ExperimentReport) {
  const a = categories(flat),
    b = categories(hier);
  return Boolean(
    a &&
    b &&
    flat.provenance?.split_manifest_sha256 &&
    flat.provenance.split_manifest_sha256 ===
      hier.provenance?.split_manifest_sha256 &&
    flat.architecture === hier.architecture &&
    flat.seed === hier.seed &&
    flat.input_size === hier.input_size &&
    JSON.stringify([...a].sort((x, y) => x - y)) ===
      JSON.stringify([...b].sort((x, y) => x - y)),
  );
}
function value(metric: number | null) {
  return metric === null ? "—" : metric.toFixed(3);
}

export default async function HierarchyLab() {
  const all = await getExperiments();
  const hierarchical = all.filter(
    (run) =>
      run.task === "hierarchical-object-category-subcategory-classification",
  );
  const flat = all.filter(
    (run) =>
      run.task === "closed-set-flat-classification" &&
      run.label_field === "category_id",
  );
  const pairs = hierarchical.flatMap((hier) => {
    const reference = flat.find((candidate) => compatible(candidate, hier));
    if (!reference) return [];
    const flatAccuracy = experimentMetric(reference, "test", "accuracy");
    const hierarchyAccuracy = experimentMetric(
      hier,
      "test",
      "taxonomy_constrained",
      "category_accuracy",
    );
    return [
      {
        hier,
        reference,
        flatAccuracy,
        hierarchyAccuracy,
        delta:
          flatAccuracy === null || hierarchyAccuracy === null
            ? null
            : hierarchyAccuracy - flatAccuracy,
      },
    ];
  });
  return (
    <div className="page">
      <div className="eyebrow">Analysis / taxonomy-aware recognition</div>
      <div className="heading">
        <div>
          <h1>Hierarchical classification lab</h1>
          <p>
            Inspect object, primary-category, and parent-linked subcategory
            results from recorded model runs.
          </p>
        </div>
      </div>
      <div className="callout">
        A paired comparison is shown only when flat and hierarchical runs share
        the dataset split, architecture, seed, input size, and eligible primary
        categories. A matching protocol does not establish that one approach is
        generally better.
      </div>
      <div className="cards" style={{ marginTop: 14 }}>
        <div className="card metric">
          <div className="metrichead">HIERARCHICAL RUNS</div>
          <div className="metricval">{hierarchical.length}</div>
          <div className="metricnote">Recorded multi-head evaluations</div>
        </div>
        <div className="card metric">
          <div className="metrichead">MATCHED COMPARISONS</div>
          <div className="metricval">{pairs.length}</div>
          <div className="metricnote">Same split and category support</div>
        </div>
        <div className="card metric">
          <div className="metrichead">FLAT CATEGORY RUNS</div>
          <div className="metricval">{flat.length}</div>
          <div className="metricnote">Recorded category classifiers</div>
        </div>
        <div className="card metric">
          <div className="metrichead">RESULTS</div>
          <div className="metricval" style={{ fontSize: 18 }}>
            Held-out only
          </div>
          <div className="metricnote">Test partition metrics</div>
        </div>
      </div>
      <section className="panel" style={{ marginTop: 14 }}>
        <div className="panelhead">
          <div>
            <div className="paneltitle">Hierarchical held-out evaluation</div>
            <div className="panelsub">
              Unconstrained category accuracy, taxonomy-constrained category
              accuracy, and subcategory accuracy
            </div>
          </div>
          <span className="tag">{hierarchical.length} RUNS</span>
        </div>
        {hierarchical.length ? (
          <div className="tablewrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Architecture</th>
                  <th>Seed</th>
                  <th>Object accuracy</th>
                  <th>Category accuracy</th>
                  <th>Taxonomy category</th>
                  <th>Subcategory accuracy</th>
                </tr>
              </thead>
              <tbody>
                {hierarchical.map((run) => (
                  <tr key={run.run_id}>
                    <td>
                      <code>{run.run_id}</code>
                    </td>
                    <td>{run.architecture ?? "—"}</td>
                    <td>{run.seed ?? "—"}</td>
                    <td>
                      {value(
                        experimentMetric(run, "test", "object", "accuracy"),
                      )}
                    </td>
                    <td>
                      {value(
                        experimentMetric(run, "test", "category", "accuracy"),
                      )}
                    </td>
                    <td>
                      {value(
                        experimentMetric(
                          run,
                          "test",
                          "taxonomy_constrained",
                          "category_accuracy",
                        ),
                      )}
                    </td>
                    <td>
                      {value(
                        experimentMetric(
                          run,
                          "test",
                          "taxonomy_constrained",
                          "subcategory_accuracy",
                        ),
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="panelbody">
            <Empty
              kind="data"
              title="No hierarchical runs recorded"
              text="Train the multi-head model on an imported dataset to populate this comparison. No example metrics are shown."
            />
          </div>
        )}
      </section>
      <section className="panel" style={{ marginTop: 14 }}>
        <div className="panelhead">
          <div>
            <div className="paneltitle">Matched flat comparison</div>
            <div className="panelsub">
              Category accuracy delta = taxonomy-constrained hierarchy minus
              flat classifier
            </div>
          </div>
          <span className="tag">{pairs.length} MATCHES</span>
        </div>
        {pairs.length ? (
          <div className="tablewrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Split fingerprint</th>
                  <th>Architecture</th>
                  <th>Seed</th>
                  <th>Flat accuracy</th>
                  <th>Hierarchical taxonomy accuracy</th>
                  <th>Delta</th>
                </tr>
              </thead>
              <tbody>
                {pairs.map(
                  ({
                    hier,
                    reference,
                    flatAccuracy,
                    hierarchyAccuracy,
                    delta,
                  }) => (
                    <tr key={`${hier.run_id}-${reference.run_id}`}>
                      <td>
                        <code>
                          {(hier.provenance?.split_manifest_sha256 ?? "").slice(
                            0,
                            12,
                          )}
                        </code>
                      </td>
                      <td>{hier.architecture}</td>
                      <td>{hier.seed ?? "—"}</td>
                      <td>{value(flatAccuracy)}</td>
                      <td>{value(hierarchyAccuracy)}</td>
                      <td>
                        {delta === null
                          ? "—"
                          : `${delta > 0 ? "+" : ""}${delta.toFixed(3)}`}
                      </td>
                    </tr>
                  ),
                )}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="panelbody">
            <Empty
              kind="data"
              title="No strictly matched model pairs"
              text="Run flat category and hierarchical experiments with the same split, architecture, seed, input size, and eligible categories to compare held-out accuracy."
            />
          </div>
        )}
      </section>
    </div>
  );
}
