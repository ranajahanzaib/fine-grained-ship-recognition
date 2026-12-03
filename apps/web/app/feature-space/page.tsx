import { Empty } from "@/components/empty";
import { FeatureAtlas } from "@/components/feature-atlas";
import { getEmbeddingAtlases } from "@/lib/research-data";

export const dynamic = "force-dynamic";
export default async function FeatureSpacePage() {
  const atlases = await getEmbeddingAtlases();
  return (
    <div className="page">
      <div className="eyebrow">Analysis / learned representations</div>
      <div className="heading">
        <div>
          <h1>Feature-space atlas</h1>
          <p>
            Inspect saved encoder embeddings through train-fit and exploratory
            projections.
          </p>
        </div>
      </div>
      <div className="callout">
        PCA and UMAP fit on training samples and transform held-out points.
        Optional t-SNE is an exploratory fit over all displayed samples or a
        recorded random subset. Projection neighborhoods are not physical
        measurements of vessel similarity; t-SNE placement is stochastic and
        does not preserve global distances.
      </div>
      {atlases.length ? (
        <FeatureAtlas atlases={atlases} />
      ) : (
        <section className="panel" style={{ marginTop: 14 }}>
          <div className="panelbody">
            <Empty
              kind="data"
              title="No embedding artifacts yet"
              text="Import data, train a flat model, and run the embeddings command to populate this atlas with real checkpoint features."
            />
            <code className="command">
              make embeddings RUN_DIR=artifacts/models/&lt;run-id&gt;
            </code>
          </div>
        </section>
      )}
    </div>
  );
}
