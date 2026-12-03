import { Empty } from "@/components/empty";
import {
  experimentMetric,
  getExperiments,
  getIngestReport,
  getLatestSplitReport,
} from "@/lib/research-data";
import {
  ArrowUpRight,
  Database,
  FlaskConical,
  Image as ImageIcon,
  Network,
  ShieldCheck,
} from "lucide-react";
import Link from "next/link";
export const dynamic = "force-dynamic";
function Metric({
  name,
  value,
  note,
  Icon,
}: {
  name: string;
  value: string;
  note: string;
  Icon: React.ElementType;
}) {
  return (
    <div className="card metric">
      <div className="metrichead">
        <span>{name}</span>
        <Icon size={15} />
      </div>
      <div className="metricval">{value}</div>
      <div className="metricnote">{note}</div>
    </div>
  );
}
const fmt = (value: number | undefined) =>
  value === undefined ? "—" : value.toLocaleString();
export default async function Home() {
  const [ingest, split, runs] = await Promise.all([
    getIngestReport(),
    getLatestSplitReport(),
    getExperiments(),
  ]);
  const latest = runs[0];
  const test = latest?.metrics?.test;
  const hierarchical =
    latest?.task === "hierarchical-object-category-subcategory-classification";
  const metricHead = hierarchical ? "subcategory" : null;
  const accuracy = metricHead
    ? experimentMetric(latest, "test", metricHead, "accuracy")
    : experimentMetric(latest, "test", "accuracy");
  const macroF1 = metricHead
    ? experimentMetric(latest, "test", metricHead, "macro_f1")
    : experimentMetric(latest, "test", "macro_f1");
  const calibrationEce = hierarchical
    ? experimentMetric(
        latest,
        "test",
        "subcategory",
        "calibrated",
        "expected_calibration_error",
      )
    : experimentMetric(latest, "test_calibrated", "expected_calibration_error");
  const categories = ingest?.observed_category_code_counts
    ? Object.keys(ingest.observed_category_code_counts).length
    : undefined;
  return (
    <div className="page">
      <div className="eyebrow">Research overview / FUSAR-Ship 1.0</div>
      <div className="heading">
        <div>
          <h1>Research overview</h1>
          <p>
            Explore fine-grained vessel recognition from Gaofen-3 SAR imagery.
          </p>
        </div>
        <Link className="button primary" href="/dataset">
          <Database size={15} /> Prepare dataset <ArrowUpRight size={14} />
        </Link>
      </div>
      <div className="cards">
        <Metric
          name="INGESTED TIFFS"
          value={fmt(ingest?.discovered_tiffs)}
          note={
            ingest
              ? "Observed in local manifest"
              : "Import source data to begin"
          }
          Icon={Database}
        />
        <Metric
          name="OBSERVED CATEGORY CODES"
          value={fmt(categories)}
          note="Derived from source filenames"
          Icon={Network}
        />
        <Metric
          name="COMPLETED EXPERIMENTS"
          value={String(runs.length)}
          note="Local reports and MLflow runs"
          Icon={FlaskConical}
        />
        <Metric
          name="VALIDATION STATUS"
          value={
            ingest
              ? ingest.corrupt_tiffs?.length
                ? "Review"
                : "Validated"
              : "Pending"
          }
          note={
            ingest
              ? `${ingest.corrupt_tiffs?.length ?? 0} decode failures`
              : "Import required to begin audit"
          }
          Icon={ShieldCheck}
        />
      </div>
      <div className="gridmain">
        <section className="panel">
          <div className="panelhead">
            <div>
              <div className="paneltitle">Latest held-out evaluation</div>
              <div className="panelsub">
                {latest
                  ? `${latest.architecture ?? "Model"} · ${hierarchical ? "hierarchical subtype" : (latest.label_field ?? latest.task ?? "label")} · ${latest.run_id}`
                  : "Metrics from completed real-data experiments only"}
              </div>
            </div>
            <span className="tag">{latest ? "TEST PARTITION" : "NO RUNS"}</span>
          </div>
          <div className="panelbody">
            {test ? (
              <div className="cards">
                <Metric
                  name="ACCURACY"
                  value={accuracy?.toFixed(3) ?? "—"}
                  note={
                    hierarchical
                      ? "Eligible held-out subcategory samples"
                      : "Held-out test samples"
                  }
                  Icon={ShieldCheck}
                />
                <Metric
                  name="MACRO F1"
                  value={macroF1?.toFixed(3) ?? "—"}
                  note={
                    hierarchical
                      ? "Unweighted subcategory average"
                      : "Unweighted class average"
                  }
                  Icon={Network}
                />
                <Metric
                  name="CALIBRATED ECE"
                  value={calibrationEce?.toFixed(3) ?? "—"}
                  note="Test set diagnostic"
                  Icon={FlaskConical}
                />
              </div>
            ) : (
              <Empty
                title="No evaluation artifacts yet"
                text="Accuracy, macro-F1, calibration, and open-set results appear only after they are measured on recorded real-data splits."
              />
            )}
          </div>
        </section>
        <section className="panel">
          <div className="panelhead">
            <div>
              <div className="paneltitle">Dataset readiness</div>
              <div className="panelsub">
                Published reference and local observations are kept separate
              </div>
            </div>
            <Link href="/dataset" className="button">
              Inspect <ArrowUpRight size={13} />
            </Link>
          </div>
          <div className="panelbody">
            <div className="info">
              The published release describes 16,144 image chips, including
              6,252 AIS-associated ship chips, across 15 primary categories and
              98 subcategories.
            </div>
            <div className="splitbar">
              <i />
              <i />
              <i />
            </div>
            <div className="splitlabels">
              <span>Published reference · not a local count</span>
              <span>16,144</span>
            </div>
            <div className="callout">
              {ingest
                ? `${fmt(ingest.valid_tiffs)} of ${fmt(ingest.discovered_tiffs)} local TIFFs decoded successfully.`
                : "Import a local archive to calculate observed counts and validate its contents."}
            </div>
            <div className="info" style={{ marginTop: 12 }}>
              Leakage-resistant split:{" "}
              {typeof split?.protocol === "string"
                ? split.protocol
                : "not generated"}
              .
            </div>
          </div>
        </section>
      </div>
      <div className="gridmain">
        <section className="panel">
          <div className="panelhead">
            <div>
              <div className="paneltitle">Recent experiment activity</div>
              <div className="panelsub">
                Metrics reports are produced with MLflow run records
              </div>
            </div>
            <Link href="/experiments" className="button">
              View registry <ArrowUpRight size={13} />
            </Link>
          </div>
          <div className="panelbody">
            {runs.length === 0 ? (
              <Empty
                kind="data"
                title="Experiment registry is empty"
                text="Train and evaluate a model to add an experiment. No fixture metrics appear in this workspace."
              />
            ) : (
              <div className="tablewrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Run</th>
                      <th>Architecture</th>
                      <th>Test macro-F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {runs.slice(0, 4).map((run) => (
                      <tr key={run.run_id}>
                        <td>{run.run_id}</td>
                        <td>{run.architecture ?? "—"}</td>
                        <td>
                          {(run.task ===
                          "hierarchical-object-category-subcategory-classification"
                            ? experimentMetric(
                                run,
                                "test",
                                "subcategory",
                                "macro_f1",
                              )
                            : experimentMetric(run, "test", "macro_f1")
                          )?.toFixed(3) ?? "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>
        <section className="panel">
          <div className="panelhead">
            <div>
              <div className="paneltitle">Sample inspection</div>
              <div className="panelsub">
                Local thumbnails are generated only from SAR TIFF inputs
              </div>
            </div>
            <ImageIcon size={16} color="#82929a" />
          </div>
          <div className="panelbody">
            {ingest?.discovered_tiffs ? (
              <>
                <div className="info">
                  {fmt(ingest.discovered_tiffs)} image files indexed. Open the
                  sample explorer to search the sanitized local index.
                </div>
                <Link
                  href="/samples"
                  className="button"
                  style={{ marginTop: 12 }}
                >
                  Open sample explorer <ArrowUpRight size={13} />
                </Link>
              </>
            ) : (
              <Empty
                kind="image"
                title="No SAR chips indexed"
                text="No optical substitutes or sample predictions are shown."
              />
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
