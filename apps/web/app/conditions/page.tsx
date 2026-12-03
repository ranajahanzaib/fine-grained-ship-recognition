import { ConditionObservatory } from "@/components/condition-observatory";
import { Empty } from "@/components/empty";
import { getConditionReports } from "@/lib/research-data";

export const dynamic = "force-dynamic";
export default async function ConditionsPage() {
  const reports = await getConditionReports();
  return (
    <div className="page">
      <div className="eyebrow">Analysis / acquisition robustness</div>
      <div className="heading">
        <div>
          <h1>Acquisition-condition observatory</h1>
          <p>
            Describe held-out recognition performance across observed metadata
            cohorts.
          </p>
        </div>
      </div>
      <div className="callout">
        Associations are descriptive, not causal. Scene-center look angle is
        only a scene-level approximation. Spatial-sampling analysis remains
        unavailable until the source spacing metadata can be mapped to range and
        azimuth with verified provenance.
      </div>
      <section className="panel" style={{ marginTop: 14 }}>
        <div className="panelhead">
          <div>
            <div className="paneltitle">
              Test performance by observed condition
            </div>
            <div className="panelsub">
              Accuracy, group-bootstrap intervals and cohort support
            </div>
          </div>
          <span className="tag">{reports.length} REPORTS</span>
        </div>
        <div className="panelbody">
          {reports.length ? (
            <ConditionObservatory reports={reports} />
          ) : (
            <Empty
              kind="data"
              title="No acquisition report yet"
              text="Run analyze-conditions for a real experiment with held-out predictions. Missing metadata remains visible as unavailable."
            />
          )}
        </div>
      </section>
    </div>
  );
}
