// Pick the API contract for code generation: the backend's Deployment/openapi.json (contract C4) when it
// exists, otherwise the draft in contract/openapi.json. Writes .openapi.json (git-ignored).
import { copyFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const backend = join(root, "..", "Deployment", "openapi.json");
const draft = join(root, "contract", "openapi.json");
const source = existsSync(backend) ? backend : draft;
copyFileSync(source, join(root, ".openapi.json"));
console.log(
  `openapi: using ${source === backend ? "Deployment/openapi.json (C4)" : "contract/openapi.json (draft)"}`,
);
