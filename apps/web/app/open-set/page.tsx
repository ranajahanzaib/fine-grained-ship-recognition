import { OpenSetLab } from "@/components/open-set-lab";
import {
  getExperiments,
  type ExperimentReport,
  type OpenSetReport,
} from "@/lib/research-data";

export const dynamic = "force-dynamic";
type OpenSetRun = ExperimentReport & {
  metrics: NonNullable<ExperimentReport["metrics"]> & {
    open_set: OpenSetReport;
  };
};

export default async function OpenSetPage() {
  const reports = await getExperiments();
  const runs = reports.filter(
    (run): run is OpenSetRun =>
      run.metrics?.open_set?.protocol === "unknown-category-heldout-v1",
  );
  return (
    <div className="page">
      <div className="eyebrow">Analysis / unknown category evaluation</div>
      <div className="heading">
        <div>
          <h1>Open-set threshold lab</h1>
          <p>
            Explore validation-only rejection thresholds and inspect the frozen
            held-out evaluation.
          </p>
        </div>
      </div>
      <div className="callout">
        Unknown validation categories select thresholds. Different unknown test
        categories remain sealed for final evaluation. A rejection score
        indicates mismatch with known classes; it does not identify the unseen
        class.
      </div>
      <section className="panel">
        <div className="panelhead">
          <div>
            <div className="paneltitle">Category-held-out protocols</div>
            <div className="panelsub">
              Softmax · logit · entropy · energy · prototype · Mahalanobis ·
              nearest neighbor · support-gated OpenMax
            </div>
          </div>
          <span className="tag">{runs.length} PROTOCOL RUNS</span>
        </div>
        <div className="panelbody">
          <OpenSetLab runs={runs} />
        </div>
      </section>
      {runs.length === 0 ? (
        <div className="info" style={{ marginTop: 12 }}>
          No open-set artifacts have been recorded. Start with `sar-platform
          split-open-set` and train the resulting split with `--label
          category_id`.
        </div>
      ) : null}
    </div>
  );
}
