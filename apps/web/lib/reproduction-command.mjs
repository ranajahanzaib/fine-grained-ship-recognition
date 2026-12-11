const FLAT_TASK_PREFIX = "closed-set-flat-classification";
const HIERARCHICAL_TASK = "hierarchical-object-category-subcategory-classification";
const CLASSICAL_TASK = "classical-feature-classification";

function flag(name, value) {
  return value === undefined || value === null ? [] : [`--${name}`, String(value)];
}

function toggle(name, value) {
  return typeof value === "boolean"
    ? [value ? `--${name}` : `--no-${name}`]
    : [];
}

/**
 * Build a reproduction command from the parameters recorded in a run report.
 * Returns null when the task type is not one the training CLI can reproduce.
 * Manifest, split, and processed-data paths are not recorded in run reports
 * (only their checksums), so the CLI defaults apply.
 */
export function buildReproductionCommand(run) {
  if (!run || typeof run !== "object") return null;
  const options = run.training_options ?? {};
  const common = [
    ...flag("architecture", run.architecture),
    ...flag("input-size", run.input_size),
    ...flag("epochs", run.max_epochs),
    ...flag("batch-size", run.batch_size),
    ...flag("learning-rate", run.learning_rate),
    ...flag("patience", run.early_stopping_patience),
    ...flag("seed", run.seed),
    ...toggle("pretrained", run.pretrained),
    ...flag("scheduler", options.scheduler),
    ...flag("gradient-accumulation-steps", options.gradient_accumulation_steps),
    ...toggle("mixed-precision", options.mixed_precision),
    ...flag("augmentation", options.augmentation),
  ];
  let args;
  if (typeof run.task === "string" && run.task.startsWith(FLAT_TASK_PREFIX)) {
    args = [
      "train",
      ...flag("label", run.label_field),
      ...common,
      ...flag("loss-type", options.loss),
      ...flag("focal-gamma", options.focal_gamma),
      ...flag("label-smoothing", options.label_smoothing),
      ...toggle("class-balanced-sampling", options.class_balanced_sampling),
    ];
  } else if (run.task === HIERARCHICAL_TASK) {
    args = ["train-hierarchical", ...common];
  } else if (run.task === CLASSICAL_TASK) {
    args = ["train-classical", ...flag("label", run.label_field), ...flag("seed", run.seed)];
  } else {
    return null;
  }
  return ["uv", "run", "--group", "ml", "sar-platform", ...args].join(" ");
}

const RUN_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/;

export function isValidRunId(value) {
  return typeof value === "string" && RUN_ID_PATTERN.test(value) && !value.includes("..");
}
