"use client";
import type { SampleRecord } from "@/lib/research-data";
import { ChevronLeft, ChevronRight, Search } from "lucide-react";
import Image from "next/image";
import Link from "next/link";
import { useEffect, useState } from "react";

type Page = {
  samples: SampleRecord[];
  total: number;
  offset: number;
  limit: number;
};
type Result = { key: string; page?: Page; error?: string };
const PAGE_SIZE = 30;
export function SampleGallery() {
  const [query, setQuery] = useState("");
  const [shipOnly, setShipOnly] = useState(false);
  const [split, setSplit] = useState("");
  const [offset, setOffset] = useState(0);
  const [result, setResult] = useState<Result>({ key: "" });
  const requestKey = `${offset}:${shipOnly ? "ship" : "all"}:${split}:${query}`;
  const loading = result.key !== requestKey;
  const page = result.key === requestKey ? result.page : undefined;
  const error = result.key === requestKey ? result.error : undefined;
  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      const params = new URLSearchParams({
        offset: String(offset),
        limit: String(PAGE_SIZE),
        q: query,
      });
      if (shipOnly) params.set("ship", "true");
      if (split) params.set("split", split);
      fetch(`/api/research/samples?${params}`, { signal: controller.signal })
        .then(async (response) => {
          if (!response.ok) throw new Error("Sample index could not be read");
          return response.json() as Promise<Page>;
        })
        .then((value) => {
          if (!cancelled) setResult({ key: requestKey, page: value });
        })
        .catch((reason) => {
          if (!cancelled && reason.name !== "AbortError")
            setResult({ key: requestKey, error: reason.message });
        });
    }, 180);
    return () => {
      cancelled = true;
      controller.abort();
      clearTimeout(timer);
    };
  }, [query, shipOnly, split, offset, requestKey]);
  const pageNumber = Math.floor(offset / PAGE_SIZE) + 1;
  const pages = Math.max(1, Math.ceil((page?.total ?? 0) / PAGE_SIZE));
  return (
    <>
      <div className="toolbar">
        <label
          className="searchbox"
          style={{ display: "flex", alignItems: "center", gap: 8 }}
        >
          <Search size={14} />
          <input
            aria-label="Search sample identifiers or label codes"
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setOffset(0);
            }}
            placeholder="Search sample ID or class code…"
            style={{
              border: 0,
              outline: 0,
              width: "100%",
              background: "transparent",
            }}
          />
        </label>
        <label
          className="info"
          style={{ display: "inline-flex", alignItems: "center", gap: 7 }}
        >
          <input
            type="checkbox"
            checked={shipOnly}
            onChange={(event) => {
              setShipOnly(event.target.checked);
              setOffset(0);
            }}
          />{" "}
          Ships only
        </label>
        <label
          className="info"
          style={{ display: "inline-flex", alignItems: "center", gap: 7 }}
        >
          Evaluation split
          <select
            aria-label="Filter by evaluation split"
            value={split}
            onChange={(event) => {
              setSplit(event.target.value);
              setOffset(0);
            }}
          >
            <option value="">All partitions</option>
            <option value="train">Train</option>
            <option value="validation">Validation</option>
            <option value="calibration">Calibration</option>
            <option value="test">Test</option>
            <option value="unknown_validation">Unknown validation</option>
            <option value="unknown_test">Unknown test</option>
          </select>
        </label>
        <span className="tag">
          {loading
            ? "LOADING"
            : `${(page?.total ?? 0).toLocaleString()} SAMPLES`}
        </span>
      </div>
      {error ? (
        <div className="callout">{error}</div>
      ) : loading ? (
        <div className="chartempty">
          <div className="emptyicon">
            <Search size={17} />
          </div>
          <strong>Loading sample index…</strong>
          <span>Reading the local validated manifest.</span>
        </div>
      ) : !page?.samples.length ? (
        <div className="chartempty">
          <div className="emptyicon">
            <Search size={17} />
          </div>
          <strong>No samples match this view</strong>
          <span>
            Import and preprocess SAR samples to make validated imagery
            available here.
          </span>
        </div>
      ) : (
        <>
          <div className="samplegrid">
            {page.samples.map((sample) => (
              <article className="samplecard" key={sample.sample_id}>
                <Link
                  className="samplecard-link"
                  href={`/samples/${sample.sample_id}`}
                  aria-label={`Inspect SAR sample ${sample.sample_id}`}
                >
                  <div className="sampleimage">
                    <Image
                      src={`/api/research/samples/${sample.sample_id}/thumbnail`}
                      alt={`Normalized intensity SAR chip ${sample.sample_id}`}
                      loading="lazy"
                      width={256}
                      height={256}
                      unoptimized
                      onError={(event) => {
                        event.currentTarget.style.visibility = "hidden";
                      }}
                    />
                  </div>
                  <div className="samplemeta">
                    <code>{sample.sample_id.slice(0, 12)}</code>
                    <span>{sample.is_ship ? "SHIP" : "NON-SHIP"}</span>
                  </div>
                  <div className="samplelabels">
                    Category code {sample.category_id ?? "—"} · Subcategory{" "}
                    {sample.subcategory_id ?? "—"}
                  </div>
                  <div className="samplelabels">
                    {sample.image_width && sample.image_height
                      ? `${sample.image_width} × ${sample.image_height}`
                      : "Dimensions unavailable"}{" "}
                    · {sample.image_dtype ?? "type unavailable"}
                  </div>
                </Link>
              </article>
            ))}
          </div>
          <div className="pager">
            <span className="info">
              Page {pageNumber} of {pages} · thumbnails show normalized
              intensity
            </span>
            <div>
              <button
                className="button"
                disabled={offset === 0 || loading}
                onClick={() =>
                  setOffset((current) => Math.max(0, current - PAGE_SIZE))
                }
              >
                <ChevronLeft size={14} />
                Previous
              </button>
              <button
                className="button"
                disabled={offset + PAGE_SIZE >= page.total || loading}
                onClick={() => setOffset((current) => current + PAGE_SIZE)}
              >
                Next
                <ChevronRight size={14} />
              </button>
            </div>
          </div>
        </>
      )}
    </>
  );
}
