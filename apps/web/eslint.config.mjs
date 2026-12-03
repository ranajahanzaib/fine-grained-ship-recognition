import nextVitals from "eslint-config-next/core-web-vitals";
import { defineConfig, globalIgnores } from "eslint/config";
export default defineConfig([
  ...nextVitals,
  globalIgnores([
    ".next/**",
    "playwright-build/**",
    "test-results/**",
    "playwright-report/**",
    "node_modules/**",
  ]),
]);
