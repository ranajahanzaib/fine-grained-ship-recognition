import { readdir, readFile, realpath, stat } from "node:fs/promises";
import path from "node:path";
import { isValidRunId } from "./reproduction-command.mjs";

export type SampleRecord = {
  sample_id: string;
  image_width: number | null;
  image_height: number | null;
  image_dtype: string | null;
  channel_count: number | null;
  is_ship: boolean;
  category_id: number | null;
  subcategory_id: number | null;
  vessel_length_m: number | null;
  vessel_width_m: number | null;
  polarization_mode: string | null;
  scene_center_look_angle_deg: number | null;
  quality_flags: string[];
  split_id?: string | null;
  split_protocol?: string | null;
};

export function researchDataRoot() {
  return process.env.SAR_DATA_ROOT
    ? path.resolve(process.env.SAR_DATA_ROOT)
    : path.resolve(process.cwd(), "../../data");
}

async function readJson<T>(filePath: string): Promise<T | null> {
  try {
    return JSON.parse(await readFile(filePath, "utf8")) as T;
  } catch {
    return null;
  }
}

type IngestReport = {
  dataset_fingerprint_sha256?: string;
  discovered_tiffs?: number;
  valid_tiffs?: number;
  corrupt_tiffs?: unknown[];
  observed_ship_samples?: number;
  observed_nonship_samples?: number;
  observed_category_code_counts?: Record<string, number>;
  image_dtype_counts?: Record<string, number>;
  image_dimension_counts?: Record<string, number>;
  duplicate_samples_beyond_unique_checksums?: number;
  missing_metadata?: number;
};

type NumericTree = { [key: string]: number | NumericTree | null | undefined };
export type OpenSetMethodReport =
  | {
      status?: "evaluated";
      threshold_selection: {
        threshold: number;
        validation_balanced_accuracy: number;
        validation_known_false_rejection_rate: number;
        validation_unknown_rejection_recall: number;
        selection: string;
      };
      test: {
        unknown_auroc: number;
        unknown_aupr: number;
        fpr_at_95_unknown_tpr: number;
        known_false_rejection_rate: number;
        unknown_rejection_recall: number;
        oscr_auc?: number;
        oscr_curve?: {
          false_positive_rate: number;
          correct_classification_rate: number;
        }[];
        risk_coverage_curve?: { coverage: number; risk: number }[];
      };
    }
  | { status: "unavailable"; reason: string };
export type OpenSetReport = {
  protocol: string;
  unknown_validation_categories: number[];
  unknown_test_categories: number[];
  known_validation_samples: number;
  unknown_validation_samples: number;
  known_test_samples: number;
  unknown_test_samples: number;
  score_direction: string;
  validation_score_artifact: string;
  methods: Record<string, OpenSetMethodReport>;
};
export type ExperimentReport = {
  run_id: string;
  task?: string;
  architecture?: string;
  label_field?: string;
  seed?: number;
  input_size?: number;
  class_ids?: number[] | { category?: number[]; subcategory?: string[] };
  dataset_version?: string;
  metrics?: {
    test?: NumericTree;
    test_calibrated?: NumericTree;
    open_set?: OpenSetReport | null;
  };
  partition_samples?: Record<string, number>;
  provenance?: {
    split_manifest_sha256?: string;
    sample_manifest_sha256?: string;
    preprocessing_configuration?: Record<string, unknown> | null;
  };
  split_protocol?: string;
  split_seed?: number;
  pretrained?: boolean;
  training_options?: Record<string, unknown>;
  parameter_count?: number;
  checkpoint_bytes?: number;
  software?: Record<string, string>;
  device?: string;
  cpu_threads?: number | null;
  optimizer?: string;
  learning_rate?: number;
  batch_size?: number;
  max_epochs?: number;
  epochs_completed?: number;
  early_stopping_patience?: number;
  training_history?: Record<string, number | null>[];
  tracking?: { provider?: string; run_id?: string; status?: string };
  git_commit?: string;
  limitations?: string[];
};

export function experimentMetric(
  run: ExperimentReport | null | undefined,
  ...path: string[]
): number | null {
  let value: unknown = run?.metrics;
  for (const part of path) {
    if (!value || typeof value !== "object") return null;
    value = (value as Record<string, unknown>)[part];
  }
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function researchArtifactsRoot() {
  return path.resolve(process.cwd(), "../../artifacts/models");
}

export type EmbeddingPoint = {
  sample_id: string;
  true_class_id: number;
  predicted_class_id: number;
  correct: boolean;
  known_class?: boolean;
  confidence: number;
  unknown_score?: number | null;
  predicted_unknown?: boolean | null;
  split_id: string;
  x: number | null;
  y: number | null;
  projections?: Record<string, [number, number] | null>;
  polarization_mode: string | null;
  vessel_length_m: number | null;
};
export type EmbeddingProjection = {
  status: "available" | "unavailable";
  fit_scope?: string;
  fit_sample_count?: number;
  transform_sample_count?: number;
  excluded_sample_count?: number;
  perplexity?: number;
  reason?: string;
  metric?: string;
  n_neighbors?: number;
  min_dist?: number;
};
export type EmbeddingAtlas = {
  run_id: string;
  architecture: string;
  sample_count: number;
  embedding_dimensions: number;
  pca_status: string;
  projections?: Record<string, EmbeddingProjection>;
  limitations: string[];
  open_set?: { method: string; threshold: number } | null;
  points?: EmbeddingPoint[];
};
export async function getEmbeddingAtlases(): Promise<EmbeddingAtlas[]> {
  const root = path.resolve(process.cwd(), "../../artifacts/embeddings");
  try {
    const entries = await readdir(root, { withFileTypes: true });
    return (
      await Promise.all(
        entries
          .filter(
            (entry) =>
              entry.isDirectory() && /^[a-zA-Z0-9._-]{1,120}$/.test(entry.name),
          )
          .map(async (entry) => {
            return readJson<EmbeddingAtlas>(
              path.join(root, entry.name, "embeddings.json"),
            );
          }),
      )
    )
      .filter((item): item is EmbeddingAtlas => item !== null)
      .sort((a, b) => b.run_id.localeCompare(a.run_id));
  } catch {
    return [];
  }
}

export type ConditionBin = {
  bin: string;
  sample_count: number;
  independent_group_count: number;
  accuracy: number;
  group_bootstrap_accuracy_ci95: [number, number];
  macro_class_recall: number;
  class_count: number;
  confusion_matrix: number[][];
  confusion_matrix_class_ids: number[];
};
export type ConditionReport = {
  schema_version: string;
  run_id: string;
  sample_count: number;
  bootstrap_replicates: number;
  conditions: Record<
    string,
    {
      kind: string;
      missing_test_samples: number;
      observed_test_samples: number;
      bins: ConditionBin[];
      note?: string | null;
    }
  >;
  unavailable: Record<string, { reason: string }>;
  interpretation: string;
};
export async function resolveProcessedSamplePath(
  sampleId: string,
): Promise<string> {
  const processedRoot = path.resolve(researchDataRoot(), "processed");
  const resolvedRoot = await realpath(processedRoot);
  const direct = path.join(resolvedRoot, `${sampleId}.npy`);
  const candidates = [direct];
  try {
    const entries = await readdir(resolvedRoot, { withFileTypes: true });
    for (const entry of entries) {
      if (entry.isDirectory() && /^[a-zA-Z0-9._-]{1,120}$/.test(entry.name)) {
        candidates.push(path.join(resolvedRoot, entry.name, `${sampleId}.npy`));
      }
    }
  } catch {
    // Keep direct candidate if directory listing fails.
  }
  for (const candidate of candidates) {
    try {
      const resolvedFile = await realpath(candidate);
      if (!resolvedFile.startsWith(`${resolvedRoot}${path.sep}`)) {
        throw Object.assign(new Error("Processed sample path is invalid."), {
          code: "EINVAL_PATH",
        });
      }
      const info = await stat(resolvedFile);
      if (info.isFile()) return resolvedFile;
    } catch (error) {
      const code =
        error && typeof error === "object" && "code" in error
          ? error.code
          : null;
      if (code === "EINVAL_PATH") throw error;
    }
  }
  throw Object.assign(new Error("ENOENT: processed sample not found"), {
    code: "ENOENT",
  });
}

export async function getConditionReports(): Promise<ConditionReport[]> {
  const reportsRoot = path.resolve(process.cwd(), "../../artifacts/reports");
  const dirs = [path.join(reportsRoot, "conditions"), reportsRoot];
  const reports: ConditionReport[] = [];
  const seen = new Set<string>();
  for (const dir of dirs) {
    try {
      const entries = await readdir(dir, { withFileTypes: true });
      const loaded = await Promise.all(
        entries
          .filter((entry) => entry.isFile() && entry.name.endsWith(".json"))
          .map((entry) =>
            readJson<ConditionReport>(path.join(dir, entry.name)),
          ),
      );
      for (const item of loaded) {
        if (
          item &&
          item.schema_version === "1.0.0" &&
          typeof item.conditions === "object" &&
          !seen.has(item.run_id)
        ) {
          seen.add(item.run_id);
          reports.push(item);
        }
      }
    } catch {
      // Directory may not exist in empty workspaces.
    }
  }
  return reports.sort((a, b) => b.run_id.localeCompare(a.run_id));
}

export type BenchmarkConfiguration = {
  configuration: {
    architecture: string | null;
    task: string | null;
    label_field: string;
    input_size: number | null;
    pretrained: boolean;
    batch_size: number | null;
    learning_rate: number | null;
    max_epochs: number | null;
    parameter_count: number | null;
    feature_count: number | null;
    optimizer: string | null;
    training_options: Record<string, unknown>;
    device: string | null;
  };
  run_count: number;
  seeds: number[];
  run_ids: string[];
  seed_mean_accuracy: number;
  seed_standard_deviation: number | null;
  seed_and_group_bootstrap_accuracy_ci95: [number, number] | null;
  interval_unavailable_reason: string | null;
  test_sample_count: number;
  independent_group_count: number;
  mean_parameter_count: number | null;
  efficiency: {
    device: string;
    device_name: string;
    input_shape_nchw: number[];
    torch_version: string;
    profile_count: number;
    median_latency_seconds_per_sample: number;
    p95_latency_seconds_per_sample: number;
    mean_throughput_samples_per_second: number;
    mean_checkpoint_bytes: number;
  } | null;
  efficiency_unavailable_reason: string | null;
};
export type BenchmarkReport = {
  schema_version: string;
  protocol: string;
  source: string;
  sample_manifest_sha256: string;
  split_manifest_sha256: string;
  bootstrap_unit: string;
  bootstrap_replicates: number;
  bootstrap_seed: number;
  sample_count: number;
  independent_group_count: number;
  samples_using_fallback_units: number;
  configurations: BenchmarkConfiguration[];
  limitations: string[];
  efficiency_pareto_frontier_run_groups: string[][];
  efficiency_comparison_context: string | null;
};
export async function getBenchmarkReports(): Promise<BenchmarkReport[]> {
  const root = path.resolve(process.cwd(), "../../artifacts/reports");
  try {
    const entries = await readdir(root, { withFileTypes: true });
    return (
      await Promise.all(
        entries
          .filter(
            (entry) =>
              entry.isFile() &&
              /^[a-zA-Z0-9._-]{1,120}\.json$/.test(entry.name),
          )
          .map((entry) =>
            readJson<BenchmarkReport>(path.join(root, entry.name)),
          ),
      )
    ).filter(
      (item): item is BenchmarkReport =>
        item !== null &&
        item.schema_version === "1.0.0" &&
        item.protocol ===
          "matched-category-test-seed-and-vessel-group-bootstrap-v1" &&
        Array.isArray(item.configurations),
    );
  } catch {
    return [];
  }
}

export async function getIngestReport() {
  return readJson<IngestReport>(
    path.join(researchDataRoot(), "manifests", "ingest-report.json"),
  );
}

export async function getLatestSplitReport() {
  const directory = path.join(researchDataRoot(), "splits");
  try {
    const names = (await readdir(directory))
      .filter((name) => name.endsWith(".json"))
      .sort()
      .reverse();
    return names.length
      ? readJson<Record<string, unknown>>(path.join(directory, names[0]))
      : null;
  } catch {
    return null;
  }
}

export type TaxonomyNode = {
  id: string;
  source_code: string | null;
  display_name: string | null;
  sample_count: number;
  distinct_vessel_count?: number;
  training_eligible?: boolean;
  parent_id?: string;
  children?: TaxonomyNode[];
};
export type TaxonomyReport = {
  sample_count: number;
  unlabeled_ship_samples: number;
  dataset_manifest_sha256: string;
  nodes: TaxonomyNode[];
  limitations: string[];
};

export async function getTaxonomy(): Promise<TaxonomyReport | null> {
  return readJson<TaxonomyReport>(
    path.join(researchDataRoot(), "taxonomy", "taxonomy.json"),
  );
}

export async function getPublicSamplePage({
  offset = 0,
  limit = 40,
  query = "",
  shipOnly = false,
  split = "",
}: {
  offset?: number;
  limit?: number;
  query?: string;
  shipOnly?: boolean;
  split?: string;
} = {}) {
  const rows =
    (await readJson<SampleRecord[]>(
      path.join(researchDataRoot(), "manifests", "samples.public.json"),
    )) ?? [];
  const splitIndex = await getPublicSplitIndex();
  const indexed = rows.map((row) => ({
    ...row,
    split_id: splitIndex?.assignments[row.sample_id] ?? null,
    split_protocol: splitIndex?.protocol ?? null,
  }));
  const needle = query.trim().toLowerCase();
  const filtered = indexed.filter(
    (row) =>
      (!shipOnly || row.is_ship) &&
      (!split || row.split_id === split) &&
      (!needle ||
        row.sample_id.toLowerCase().includes(needle) ||
        String(row.category_id ?? "").includes(needle) ||
        String(row.subcategory_id ?? "").includes(needle)),
  );
  return {
    samples: filtered.slice(offset, offset + limit),
    total: filtered.length,
    offset,
    limit,
  };
}

export async function getPublicSampleById(
  sampleId: string,
): Promise<SampleRecord | null> {
  if (!/^[a-f0-9]{24}$/.test(sampleId)) return null;
  const rows =
    (await readJson<SampleRecord[]>(
      path.join(researchDataRoot(), "manifests", "samples.public.json"),
    )) ?? [];
  const row = rows.find((sample) => sample.sample_id === sampleId);
  if (!row) return null;
  const splitIndex = await getPublicSplitIndex();
  return {
    ...row,
    split_id: splitIndex?.assignments[sampleId] ?? null,
    split_protocol: splitIndex?.protocol ?? null,
  };
}

type PublicSplitIndex = {
  schema_version: string;
  protocol: string;
  seed: number | null;
  manifest_sha256: string;
  split_sha256: string;
  assignment_count: number;
  assignments: Record<string, string>;
};
const PUBLIC_SPLITS = new Set([
  "train",
  "validation",
  "calibration",
  "test",
  "unknown_validation",
  "unknown_test",
]);
async function getPublicSplitIndex(): Promise<PublicSplitIndex | null> {
  const index = await readJson<PublicSplitIndex>(
    path.join(researchDataRoot(), "manifests", "samples.public-splits.json"),
  );
  if (
    !index ||
    index.schema_version !== "1.0.0" ||
    typeof index.protocol !== "string" ||
    !/^[a-f0-9]{64}$/.test(index.manifest_sha256) ||
    !/^[a-f0-9]{64}$/.test(index.split_sha256) ||
    !index.assignments ||
    typeof index.assignments !== "object"
  )
    return null;
  const entries = Object.entries(index.assignments);
  if (
    entries.length !== index.assignment_count ||
    entries.some(
      ([sampleId, split]) =>
        !/^[a-f0-9]{24}$/.test(sampleId) || !PUBLIC_SPLITS.has(split),
    )
  )
    return null;
  return index;
}

export async function getExperiments(): Promise<ExperimentReport[]> {
  const root = researchArtifactsRoot();
  try {
    const directories = await readdir(root, { withFileTypes: true });
    const reports = await Promise.all(
      directories
        .filter((entry) => entry.isDirectory())
        .map(async (entry) =>
          readJson<ExperimentReport>(
            path.join(root, entry.name, "metrics.json"),
          ),
        ),
    );
    return reports
      .filter((item): item is ExperimentReport => item !== null)
      .sort((a, b) => b.run_id.localeCompare(a.run_id));
  } catch {
    return [];
  }
}

export async function getExperimentById(
  runId: string,
): Promise<ExperimentReport | null> {
  if (!isValidRunId(runId)) return null;
  const report = await readJson<ExperimentReport>(
    path.join(researchArtifactsRoot(), runId, "metrics.json"),
  );
  return report && report.run_id === runId ? report : null;
}

export async function getOpenSetExperiments() {
  return (await getExperiments()).filter(
    (run) => run.metrics?.open_set?.protocol === "unknown-category-heldout-v1",
  );
}
