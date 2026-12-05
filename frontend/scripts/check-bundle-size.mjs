// Build size budget: fail the build when the initial JavaScript or any chunk grows past its budget.
import { readdirSync, readFileSync, statSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { join } from "node:path";

const BUDGET_KB = { initialJs: 260, anyChunk: 200, css: 30 }; // gzip sizes
const dist = new URL("../dist/", import.meta.url).pathname;
const assets = join(dist, "assets");
const gz = (f) => gzipSync(readFileSync(f)).length / 1024;
const html = readFileSync(join(dist, "index.html"), "utf8");
const initial = [...html.matchAll(/(?:src|href)="\/assets\/([^"]+\.js)"/g)].map((m) => m[1]);
let initialKb = 0;
const problems = [];
for (const f of readdirSync(assets)) {
  const p = join(assets, f);
  if (!statSync(p).isFile()) continue;
  const size = gz(p);
  if (f.endsWith(".js")) {
    if (initial.includes(f)) initialKb += size;
    if (size > BUDGET_KB.anyChunk) problems.push(`${f}: ${size.toFixed(1)} kB > ${BUDGET_KB.anyChunk} kB`);
  }
  if (f.endsWith(".css") && size > BUDGET_KB.css)
    problems.push(`${f}: ${size.toFixed(1)} kB > ${BUDGET_KB.css} kB`);
}
if (initialKb > BUDGET_KB.initialJs)
  problems.push(`initial JS ${initialKb.toFixed(1)} kB > ${BUDGET_KB.initialJs} kB`);
console.log(`bundle: initial JS ${initialKb.toFixed(1)} kB gzip (budget ${BUDGET_KB.initialJs} kB)`);
if (problems.length) {
  console.error("bundle budget exceeded:\n  " + problems.join("\n  "));
  process.exit(1);
}
