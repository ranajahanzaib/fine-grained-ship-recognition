"use client";

import type { TaxonomyNode } from "@/lib/research-data";
import { useMemo, useState } from "react";

type View = "treemap" | "flow";
type Selection = {
  id: string;
  name: string;
  parent: string | null;
  samples: number;
  vessels: number | null;
  eligible: boolean | null;
};

const colors = [
  "#176f73",
  "#537c9c",
  "#9b7046",
  "#7a688e",
  "#577d61",
  "#a65d5a",
  "#56859a",
  "#92744b",
  "#6f7b47",
  "#82636b",
  "#457c77",
  "#856559",
  "#56739a",
  "#987a3c",
  "#647d71",
];
const safeCount = (value: number) =>
  Number.isFinite(value) ? Math.max(0, value) : 0;

export function TaxonomyAtlas({ nodes }: { nodes: TaxonomyNode[] }) {
  const categories = nodes.flatMap((node) => node.children ?? []);
  const [view, setView] = useState<View>("treemap");
  const [selection, setSelection] = useState<Selection | null>(null);
  const total = categories.reduce(
    (sum, node) => sum + safeCount(node.sample_count),
    0,
  );
  const rows = useMemo(() => {
    const heightFor = (category: TaxonomyNode) =>
      total > 0
        ? (500 * safeCount(category.sample_count)) / total
        : 500 / Math.max(categories.length, 1);
    return categories.map((category, index) => ({
      category,
      index,
      height: heightFor(category),
      y: categories
        .slice(0, index)
        .reduce((sum, previous) => sum + heightFor(previous), 0),
    }));
  }, [categories, total]);

  function selectNode(node: TaxonomyNode, parent: TaxonomyNode | null) {
    setSelection({
      id: node.id,
      name: node.display_name ?? `Unmapped ${node.source_code ?? node.id}`,
      parent: parent?.display_name ?? null,
      samples: node.sample_count,
      vessels: node.distinct_vessel_count ?? null,
      eligible: node.training_eligible ?? null,
    });
  }

  return (
    <section className="panel taxonomy-atlas-panel">
      <div className="panelhead">
        <div>
          <div className="paneltitle">Interactive taxonomy atlas</div>
          <div className="panelsub">
            Area encodes observed ship samples. Select a node to inspect its
            source code and support.
          </div>
        </div>
        <div
          className="taxonomy-view-switch"
          role="group"
          aria-label="Taxonomy visualization"
        >
          <button
            type="button"
            aria-pressed={view === "treemap"}
            onClick={() => setView("treemap")}
          >
            Treemap
          </button>
          <button
            type="button"
            aria-pressed={view === "flow"}
            onClick={() => setView("flow")}
          >
            Parent flow
          </button>
        </div>
      </div>
      <div className="taxonomy-atlas-body">
        <div className="taxonomy-svg-scroll">
          {view === "treemap" ? (
            <svg
              className="taxonomy-treemap"
              viewBox="0 0 1000 500"
              role="group"
              aria-label="Treemap of observed vessel categories and subcategories"
            >
              {rows.map(({ category, index, y, height }) => {
                const children = category.children ?? [];
                const rowTotal = children.reduce(
                  (sum, child) => sum + safeCount(child.sample_count),
                  0,
                );
                let x = 0;
                return (
                  <g key={category.id}>
                    {children.length ? (
                      children.map((child) => {
                        const width =
                          rowTotal > 0
                            ? (1000 * safeCount(child.sample_count)) / rowTotal
                            : 1000 / children.length;
                        const currentX = x;
                        x += width;
                        return (
                          <g
                            key={child.id}
                            className="taxonomy-node"
                            role="button"
                            tabIndex={0}
                            aria-label={`${child.display_name ?? child.source_code ?? child.id}, ${child.sample_count} samples`}
                            onClick={() => selectNode(child, category)}
                            onKeyDown={(event) => {
                              if (event.key === "Enter" || event.key === " ") {
                                event.preventDefault();
                                selectNode(child, category);
                              }
                            }}
                          >
                            <title>{`${category.display_name ?? category.id} → ${child.display_name ?? child.source_code ?? child.id}: ${child.sample_count.toLocaleString()} samples`}</title>
                            <rect
                              x={currentX + 2}
                              y={y + 2}
                              width={Math.max(0, width - 4)}
                              height={Math.max(0, height - 4)}
                              rx="3"
                              fill={colors[index % colors.length]}
                              opacity={selection?.id === child.id ? 1 : 0.84}
                              stroke={
                                selection?.id === child.id
                                  ? "#172b31"
                                  : "#ffffff"
                              }
                              strokeWidth={selection?.id === child.id ? 3 : 1}
                            />
                            {width > 48 && height > 20 && (
                              <text
                                x={currentX + 9}
                                y={y + Math.min(22, Math.max(14, height / 2))}
                              >
                                {child.display_name ??
                                  child.source_code ??
                                  child.id}
                                <tspan x={currentX + 9} dy="15">
                                  {child.sample_count.toLocaleString()}
                                </tspan>
                              </text>
                            )}
                          </g>
                        );
                      })
                    ) : (
                      <g
                        className="taxonomy-node"
                        role="button"
                        tabIndex={0}
                        aria-label={`${category.display_name ?? category.id}, ${category.sample_count} samples`}
                        onClick={() => selectNode(category, null)}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" || event.key === " ") {
                            event.preventDefault();
                            selectNode(category, null);
                          }
                        }}
                      >
                        <rect
                          x="2"
                          y={y + 2}
                          width="996"
                          height={Math.max(0, height - 4)}
                          rx="3"
                          fill={colors[index % colors.length]}
                        />
                        <text
                          x="10"
                          y={y + Math.min(22, Math.max(14, height / 2))}
                        >
                          {category.display_name ??
                            category.source_code ??
                            category.id}
                          <tspan x="10" dy="15">
                            {category.sample_count.toLocaleString()}
                          </tspan>
                        </text>
                      </g>
                    )}
                    <rect
                      x="1"
                      y={y + 1}
                      width="998"
                      height={Math.max(0, height - 2)}
                      fill="none"
                      stroke="#263d43"
                      strokeWidth="2"
                      pointerEvents="none"
                    />
                  </g>
                );
              })}
            </svg>
          ) : (
            <svg
              className="taxonomy-flow"
              viewBox="0 0 1000 560"
              role="group"
              aria-label="Flow from observed vessel categories to their subcategories"
            >
              <text className="flow-heading" x="14" y="22">
                PRIMARY CATEGORY
              </text>
              <text className="flow-heading" x="710" y="22">
                OBSERVED SUBCATEGORY
              </text>
              {(() => {
                const nodes = categories.flatMap((category, categoryIndex) =>
                  (category.children ?? []).map((child) => ({
                    category,
                    child,
                    categoryIndex,
                  })),
                );
                const parentY = new Map<string, number>();
                categories.forEach((category, index) =>
                  parentY.set(
                    category.id,
                    54 + ((index + 0.5) * 480) / Math.max(categories.length, 1),
                  ),
                );
                return nodes.map((item, index) => {
                  const cy =
                    52 + ((index + 0.5) * 482) / Math.max(nodes.length, 1);
                  const py = parentY.get(item.category.id) ?? cy;
                  const color = colors[item.categoryIndex % colors.length];
                  return (
                    <g
                      key={item.child.id}
                      className="taxonomy-flow-node"
                      role="button"
                      tabIndex={0}
                      aria-label={`${item.category.display_name ?? item.category.id} to ${item.child.display_name ?? item.child.source_code ?? item.child.id}, ${item.child.sample_count} samples`}
                      onClick={() => selectNode(item.child, item.category)}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") {
                          event.preventDefault();
                          selectNode(item.child, item.category);
                        }
                      }}
                    >
                      <title>{`${item.category.display_name ?? item.category.id} → ${item.child.display_name ?? item.child.id}: ${item.child.sample_count.toLocaleString()} samples`}</title>
                      <path
                        d={`M 280 ${py} C 440 ${py}, 530 ${cy}, 690 ${cy}`}
                        fill="none"
                        stroke={color}
                        strokeOpacity={
                          selection?.id === item.child.id ? 0.95 : 0.38
                        }
                        strokeWidth={Math.max(
                          1.5,
                          Math.min(
                            14,
                            Math.sqrt(safeCount(item.child.sample_count)) / 2,
                          ),
                        )}
                      />
                      {index === 0 ||
                      nodes[index - 1].category.id !== item.category.id ? (
                        <g pointerEvents="none">
                          <rect
                            x="14"
                            y={py - 11}
                            width="266"
                            height="22"
                            rx="4"
                            fill={color}
                          />
                          <text x="24" y={py + 4}>
                            {item.category.display_name ??
                              item.category.source_code ??
                              item.category.id}
                          </text>
                        </g>
                      ) : null}
                      <rect
                        x="690"
                        y={cy - 9}
                        width="10"
                        height="18"
                        rx="3"
                        fill={color}
                      />
                      <text x="710" y={cy + 4}>
                        {item.child.display_name ??
                          item.child.source_code ??
                          item.child.id}
                        <tspan className="flow-count">
                          {" "}
                          · {item.child.sample_count.toLocaleString()}
                        </tspan>
                      </text>
                    </g>
                  );
                });
              })()}
            </svg>
          )}
        </div>
        <aside className="taxonomy-selection" aria-live="polite">
          <div className="eyebrow">Selected node</div>
          {selection ? (
            <>
              <h3>{selection.name}</h3>
              <dl>
                <dt>Source ID</dt>
                <dd>{selection.id}</dd>
                {selection.parent && (
                  <>
                    <dt>Parent category</dt>
                    <dd>{selection.parent}</dd>
                  </>
                )}
                <dt>Observed samples</dt>
                <dd>{selection.samples.toLocaleString()}</dd>
                {selection.vessels !== null && (
                  <>
                    <dt>Distinct vessels</dt>
                    <dd>{selection.vessels.toLocaleString()}</dd>
                  </>
                )}
                {selection.eligible !== null && (
                  <>
                    <dt>Training screen</dt>
                    <dd>
                      {selection.eligible
                        ? "Meets configured support floor"
                        : "Below configured support floor"}
                    </dd>
                  </>
                )}
              </dl>
            </>
          ) : (
            <p>Choose a category or subcategory in the visualization.</p>
          )}
          <p className="taxonomy-caveat">
            Support is descriptive. It does not establish statistical adequacy
            or model performance.
          </p>
        </aside>
      </div>
    </section>
  );
}
