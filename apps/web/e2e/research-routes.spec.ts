import { expect, test } from "@playwright/test";

const routes = [
  ["/", "Research overview"],
  ["/dataset", "Dataset observatory"],
  ["/samples", "Sample explorer"],
  ["/recognition", "Recognition laboratory"],
  ["/taxonomy", "Vessel taxonomy"],
  ["/experiments", "Experiment registry"],
  ["/benchmark", "Model benchmark"],
  ["/hierarchy", "Hierarchical classification lab"],
  ["/open-set", "Open-set threshold lab"],
  ["/feature-space", "Feature-space atlas"],
  ["/conditions", "Acquisition-condition observatory"],
  ["/methodology", "Methodology"],
] as const;

test("research routes render with an explicit local-data state", async ({
  page,
}) => {
  for (const [route, heading] of routes) {
    await page.goto(route);
    await expect(page.locator("main h1").first()).toHaveText(heading);
    await expect(page.getByText("DATASET NOT IMPORTED")).toBeVisible();
    await expect(page.locator("body")).not.toContainText(
      "Internal Server Error",
    );
  }
});

test("taxonomy reports missing data without inventing inventory records", async ({
  page,
}) => {
  await page.goto("/taxonomy");
  await expect(
    page.getByText("Taxonomy inventory not generated", { exact: true }),
  ).toBeVisible();
  await expect(page.getByText("NO INVENTORY")).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Interactive taxonomy atlas" }),
  ).toHaveCount(0);
});

test("recognition workspace disables inference without local data and a model", async ({
  page,
}) => {
  await page.goto("/recognition");
  await expect(page.getByText("No local samples available")).toBeVisible();
  await expect(page.getByText("MODEL UNAVAILABLE")).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Run inference" }),
  ).toBeDisabled();
});

test("inference accepts only canonical IDs present in the public sample index", async ({
  request,
}) => {
  const malformed = await request.post("/api/research/inference", {
    data: { sample_id: "../../.env" },
  });
  expect(malformed.status()).toBe(400);
  const unindexed = await request.post("/api/research/inference", {
    data: { sample_id: "000000000000000000000001" },
  });
  expect(unindexed.status()).toBe(404);
});

test("sample inspection data endpoints accept only indexed sample IDs", async ({
  request,
}) => {
  const malformed = await request.get(
    "/api/research/samples/not-a-sample/array",
  );
  expect(malformed.status()).toBe(400);
  const unindexed = await request.get(
    "/api/research/samples/000000000000000000000001/array",
  );
  expect(unindexed.status()).toBe(404);
  const unindexedPreview = await request.get(
    "/api/research/samples/000000000000000000000001/source-preview",
  );
  expect(unindexedPreview.status()).toBe(404);
});

test("sample explorer accepts a split filter when the optional split index is absent", async ({
  request,
}) => {
  const response = await request.get(
    "/api/research/samples?split=test&limit=10",
  );
  expect(response.status()).toBe(200);
  expect(await response.json()).toMatchObject({
    samples: [],
    total: 0,
    limit: 10,
  });
});

test("sample detail route does not expose unindexed local files", async ({
  request,
}) => {
  const missing = await request.get("/samples/000000000000000000000001");
  expect(missing.status()).toBe(404);
});

test("explanation endpoints only expose canonical run, sample, and method artifacts", async ({
  request,
}) => {
  const invalid = await request.get(
    "/api/research/explanations?run_id=..%2F..%2F.env&sample_id=aaaaaaaaaaaaaaaaaaaaaaaa",
  );
  expect(invalid.status()).toBe(400);
  const empty = await request.get(
    "/api/research/explanations?run_id=run-1&sample_id=aaaaaaaaaaaaaaaaaaaaaaaa",
  );
  expect(empty.status()).toBe(200);
  expect((await empty.json()).methods).toEqual([]);
  const unsafeMethod = await request.get(
    "/api/research/explanations/run-1/aaaaaaaaaaaaaaaaaaaaaaaa/not-a-method",
  );
  expect(unsafeMethod.status()).toBe(400);
});

test("research navigation remains usable at a narrow viewport", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(
    page.getByRole("link", { name: "Vessel taxonomy" }),
  ).toBeVisible();
  await page.getByRole("link", { name: "Vessel taxonomy" }).click();
  await expect(page).toHaveURL(/\/taxonomy$/);
  await expect(page.locator("main h1")).toHaveText("Vessel taxonomy");
});
