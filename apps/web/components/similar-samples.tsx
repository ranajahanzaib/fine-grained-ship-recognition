"use client";

import type { EmbeddingAtlas } from "@/lib/research-data";
import Image from "next/image";
import Link from "next/link";
import { useEffect, useState } from "react";

type Result = { sample_id: string; cosine_similarity: number };
export function SimilarSamples({
  sampleId,
  runs,
}: {
  sampleId: string;
  runs: EmbeddingAtlas[];
}) {
  const [selectedRunId, setRunId] = useState(runs[0]?.run_id ?? "");
  const runId = runs.some((run) => run.run_id === selectedRunId)
    ? selectedRunId
    : (runs[0]?.run_id ?? "");
  const [neighbors, setNeighbors] = useState<Result[]>([]);
  const [message, setMessage] = useState(
    "Select an embedding run to search its feature vectors.",
  );
  useEffect(() => {
    if (!runId) return;
    const controller = new AbortController();
    fetch(`/api/research/similar/${encodeURIComponent(runId)}/${sampleId}`, {
      signal: controller.signal,
      cache: "no-store",
    })
      .then(async (response) => {
        const payload = (await response.json()) as {
          neighbors?: Result[];
          error?: string;
        };
        if (!response.ok)
          throw new Error(payload.error ?? "Similarity search is unavailable.");
        return payload;
      })
      .then((payload) => {
        setNeighbors(payload.neighbors ?? []);
        setMessage(
          payload.neighbors?.length
            ? ""
            : "No other vessel groups are available in this run.",
        );
      })
      .catch((error) => {
        if (!controller.signal.aborted) {
          setNeighbors([]);
          setMessage(
            error instanceof Error
              ? error.message
              : "Similarity search is unavailable.",
          );
        }
      });
    return () => controller.abort();
  }, [runId, sampleId]);
  return (
    <section className="panel similar-samples">
      <div className="panelhead">
        <div>
          <div className="paneltitle">Nearest feature-space samples</div>
          <div className="panelsub">
            Cosine similarity · same vessel group excluded
          </div>
        </div>
        {runs.length > 0 && (
          <select
            aria-label="Embedding run for similar samples"
            value={runId}
            onChange={(event) => setRunId(event.target.value)}
          >
            {runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {run.run_id} · {run.architecture}
              </option>
            ))}
          </select>
        )}
      </div>
      <div className="panelbody">
        <p className="similar-note">
          Neighbors are derived from one model’s learned embeddings. They
          indicate feature-space proximity, not confirmed vessel identity,
          taxonomy or scientific equivalence.
        </p>
        {neighbors.length ? (
          <div className="similar-grid">
            {neighbors.map((item) => (
              <Link
                key={item.sample_id}
                className="similar-card"
                href={`/samples/${item.sample_id}`}
              >
                <Image
                  src={`/api/research/samples/${item.sample_id}/thumbnail`}
                  alt={`Normalized intensity SAR sample ${item.sample_id}`}
                  width={128}
                  height={128}
                  unoptimized
                />
                <span>
                  <code>{item.sample_id}</code>
                  <b>{item.cosine_similarity.toFixed(3)} cosine</b>
                </span>
              </Link>
            ))}
          </div>
        ) : (
          <div className="chartempty">
            {runs.length
              ? message
              : "No embedding runs are available. Generate embeddings from a trained run."}
          </div>
        )}
      </div>
    </section>
  );
}
