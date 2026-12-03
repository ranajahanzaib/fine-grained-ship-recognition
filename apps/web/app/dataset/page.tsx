import { Empty } from "@/components/empty";
import { getIngestReport, getLatestSplitReport } from "@/lib/research-data";
import {
  ArrowDownToLine,
  CircleHelp,
  FileArchive,
  ShieldCheck,
} from "lucide-react";
export const dynamic = "force-dynamic";
const format = (value: number | undefined) =>
  value === undefined ? "—" : value.toLocaleString();
export default async function Dataset() {
  const report = await getIngestReport();
  const split = await getLatestSplitReport();
  const categories = Object.entries(
    report?.observed_category_code_counts ?? {},
  ).sort((a, b) => Number(a[0]) - Number(b[0]));
  return (
    <div className="page">
      <div className="eyebrow">Workspace / data provenance</div>
      <div className="heading">
        <div>
          <h1>Dataset observatory</h1>
          <p>
            Audit a local FUSAR-Ship archive before it enters scientific
            analysis.
          </p>
        </div>
        <a
          className="button primary"
          href="https://emwlab.fudan.edu.cn/resources/list.htm"
          target="_blank"
          rel="noreferrer"
        >
          <ArrowDownToLine size={15} /> Official dataset resource
        </a>
      </div>
      <div className="cards">
        <div className="card metric">
          <div className="metrichead">
            PUBLISHED REFERENCE <CircleHelp size={14} />
          </div>
          <div className="metricval">16,144</div>
          <div className="metricnote">image chips stated by source</div>
        </div>
        <div className="card metric">
          <div className="metrichead">
            LOCAL OBSERVED <FileArchive size={14} />
          </div>
          <div className="metricval">{format(report?.discovered_tiffs)}</div>
          <div className="metricnote">TIFF files discovered locally</div>
        </div>
        <div className="card metric">
          <div className="metrichead">
            VALIDATED TIFFS <ShieldCheck size={14} />
          </div>
          <div className="metricval">{format(report?.valid_tiffs)}</div>
          <div className="metricnote">Successful decode validation</div>
        </div>
        <div className="card metric">
          <div className="metrichead">
            DATASET FINGERPRINT <CircleHelp size={14} />
          </div>
          <div className="metricval" style={{ fontSize: 16 }}>
            {report?.dataset_fingerprint_sha256?.slice(0, 12) ?? "—"}
          </div>
          <div className="metricnote">Content-derived SHA-256</div>
        </div>
      </div>
      <div style={{ height: 14 }} />
      <div className="gridmain">
        <section className="panel">
          <div className="panelhead">
            <div>
              <div className="paneltitle">Ingestion status</div>
              <div className="panelsub">
                Source imagery remains in your local data directory
              </div>
            </div>
            <span className="tag status">
              {report ? "REPORT AVAILABLE" : "AWAITING IMPORT"}
            </span>
          </div>
          <div className="panelbody">
            {report ? (
              <>
                <div className="twocol">
                  <div className="info">
                    <b>Observed ship chips</b>
                    <br />
                    {format(report.observed_ship_samples)}
                  </div>
                  <div className="info">
                    <b>Observed non-ship chips</b>
                    <br />
                    {format(report.observed_nonship_samples)}
                  </div>
                  <div className="info">
                    <b>Decode failures</b>
                    <br />
                    {report.corrupt_tiffs?.length ?? 0}
                  </div>
                  <div className="info">
                    <b>Exact duplicate chips</b>
                    <br />
                    {format(report.duplicate_samples_beyond_unique_checksums)}
                  </div>
                  <div className="info">
                    <b>Rows missing sidecar metadata</b>
                    <br />
                    {format(report.missing_metadata)}
                  </div>
                  <div className="info">
                    <b>Group split protocol</b>
                    <br />
                    {typeof split?.protocol === "string"
                      ? split.protocol
                      : "Not generated"}
                  </div>
                </div>
                <div className="callout">
                  Published reference values remain distinct from the locally
                  observed file and category counts below.
                </div>
              </>
            ) : (
              <Empty
                kind="data"
                title="No dataset manifest found"
                text="Obtain FUSAR-Ship, place its source files under data/raw/, then run the documented import and validation commands. The application does not display reference statistics as local observations."
              />
            )}
          </div>
        </section>
        <section className="panel">
          <div className="panelhead">
            <div>
              <div className="paneltitle">Manual import workflow</div>
              <div className="panelsub">
                Review the source documentation and terms first
              </div>
            </div>
          </div>
          <div className="panelbody info">
            <ol style={{ paddingLeft: 18, lineHeight: 2 }}>
              <li>
                Obtain FUSAR-Ship 1.0 from the Fudan University resource page.
              </li>
              <li>Review source documentation and access terms.</li>
              <li>
                Copy the archive or extracted directory into{" "}
                <code>data/raw/</code>.
              </li>
              <li>
                Run <code>uv run sar-platform ingest --source data/raw</code>.
              </li>
              <li>
                Run{" "}
                <code>
                  uv run sar-platform split --manifest
                  data/manifests/samples.parquet --seed 42
                </code>
                .
              </li>
            </ol>
            <p>
              Archive extraction rejects traversal and symlink entries. Reports
              omit raw MMSI; local manifests use pseudonymous vessel groups.
            </p>
          </div>
        </section>
      </div>
      <section className="panel" style={{ marginTop: 14 }}>
        <div className="panelhead">
          <div>
            <div className="paneltitle">Observed category codes</div>
            <div className="panelsub">
              Codes parsed from documented filenames; names are not inferred
            </div>
          </div>
        </div>
        {categories.length ? (
          <div className="tablewrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Source category code</th>
                  <th>Observed samples</th>
                </tr>
              </thead>
              <tbody>
                {categories.map(([code, count]) => (
                  <tr key={code}>
                    <td>{code}</td>
                    <td>{count.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="panelbody">
            <Empty
              kind="data"
              title="Observed inventory unavailable"
              text="Local category-code counts appear after TIFF metadata ingestion."
            />
          </div>
        )}
      </section>
    </div>
  );
}
