import { Empty } from "@/components/empty";
import { getTaxonomy } from "@/lib/research-data";
import { TaxonomyAtlas } from "./taxonomy-atlas";

export const dynamic = "force-dynamic";
export default async function Taxonomy() {
  const taxonomy = await getTaxonomy();
  const categories =
    taxonomy?.nodes.flatMap((node) => node.children ?? []) ?? [];
  return (
    <div className="page">
      <div className="eyebrow">Analysis / label structure</div>
      <div className="heading">
        <div>
          <h1>Vessel taxonomy</h1>
          <p>
            Observed source label codes and their supported parent-child
            relationships.
          </p>
        </div>
      </div>
      <div className="callout">
        Published FUSAR-Ship reference describes 15 primary categories and 98
        subcategories. These remain reference values until a local manifest is
        inventoried.
      </div>
      {taxonomy && <TaxonomyAtlas nodes={taxonomy.nodes} />}
      <section className="panel">
        <div className="panelhead">
          <div>
            <div className="paneltitle">Observed label inventory</div>
            <div className="panelsub">
              {taxonomy
                ? `${taxonomy.sample_count.toLocaleString()} ship records · manifest ${taxonomy.dataset_manifest_sha256.slice(0, 12)}`
                : "Generated from a local manifest with `sar-platform taxonomy`"}
            </div>
          </div>
          <span className="tag">
            {taxonomy ? `${categories.length} CATEGORY CODES` : "NO INVENTORY"}
          </span>
        </div>
        <div className="panelbody">
          {!taxonomy ? (
            <Empty
              kind="data"
              title="Taxonomy inventory not generated"
              text="Import the dataset, then run `uv run sar-platform taxonomy`. The inventory preserves source codes and does not guess descriptive names."
            />
          ) : (
            <>
              <div className="tablewrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Source code</th>
                      <th>Display name</th>
                      <th>Samples</th>
                      <th>Known vessels</th>
                      <th>Training support</th>
                    </tr>
                  </thead>
                  <tbody>
                    {categories
                      .flatMap((category) => [
                        {
                          id: category.id,
                          code: category.id.split(":").at(-1),
                          name: category.display_name,
                          samples: category.sample_count,
                          vessels: "—",
                          eligible: "Category",
                        },
                        ...(category.children ?? []).map((child) => ({
                          id: child.id,
                          code: child.source_code,
                          name: child.display_name,
                          samples: child.sample_count,
                          vessels: (
                            child.distinct_vessel_count ?? 0
                          ).toLocaleString(),
                          eligible: child.training_eligible
                            ? "Eligible at configured floor"
                            : "Below floor",
                        })),
                      ])
                      .map((row) => (
                        <tr key={row.id}>
                          <td>{row.code}</td>
                          <td>{row.name ?? "Unmapped source label"}</td>
                          <td>{row.samples.toLocaleString()}</td>
                          <td>{row.vessels}</td>
                          <td>{row.eligible}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
              <div className="info" style={{ marginTop: 16 }}>
                Eligibility is a configurable support screen. The taxonomy
                report records provenance and the manifest fingerprint; it does
                not establish statistical adequacy.
                {taxonomy.limitations.map((item) => (
                  <div key={item}>{item}</div>
                ))}
              </div>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
