// Copy the API contract (C4, Deployment/openapi.json, exported from the backend by Part 4) for code generation.
// Writes .openapi.json (git-ignored); `npm run gen:api` turns it into src/api/schema.d.ts.
import { copyFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const source = join(root, "..", "Deployment", "openapi.json");
if (!existsSync(source)) {
  console.error("openapi: Deployment/openapi.json not found (contract C4)");
  process.exit(1);
}
copyFileSync(source, join(root, ".openapi.json"));
console.log("openapi: using Deployment/openapi.json (C4)");
