import assert from "node:assert/strict";
import test from "node:test";
import { buildReproductionCommand, isValidRunId } from "./reproduction-command.mjs";

test("flat runs reproduce recorded hyperparameters", () => {
  const command = buildReproductionCommand({
    task: "closed-set-flat-classification",
    label_field: "category_id",
    architecture: "sar_small_cnn",
    input_size: 64,
    max_epochs: 5,
    batch_size: 32,
    learning_rate: 0.0003,
    early_stopping_patience: 2,
    seed: 42,
    pretrained: false,
    training_options: {
      loss: "weighted_cross_entropy",
      focal_gamma: null,
      label_smoothing: 0,
      class_balanced_sampling: false,
      scheduler: "none",
      gradient_accumulation_steps: 1,
      mixed_precision: false,
      augmentation: "none",
    },
  });
  assert.match(command, /^uv run --group ml sar-platform train --label category_id/);
  assert.match(command, /--architecture sar_small_cnn/);
  assert.match(command, /--no-pretrained/);
  assert.match(command, /--no-class-balanced-sampling/);
  assert.doesNotMatch(command, /focal-gamma/);
});

test("hierarchical and classical runs use their own commands", () => {
  assert.match(
    buildReproductionCommand({
      task: "hierarchical-object-category-subcategory-classification",
      architecture: "resnet18",
      seed: 1,
    }),
    /sar-platform train-hierarchical --architecture resnet18 --seed 1$/,
  );
  assert.equal(
    buildReproductionCommand({
      task: "classical-feature-classification",
      label_field: "category_id",
      seed: 42,
    }),
    "uv run --group ml sar-platform train-classical --label category_id --seed 42",
  );
});

test("unknown tasks have no reproduction command", () => {
  assert.equal(buildReproductionCommand({ task: "other" }), null);
  assert.equal(buildReproductionCommand(null), null);
});

test("run identifiers reject path traversal", () => {
  assert.equal(isValidRunId("20261202T095631-sar_small_cnn-87172c"), true);
  for (const bad of ["../x", "a/b", "", ".hidden", "a..b", 5]) {
    assert.equal(isValidRunId(bad), false);
  }
});
