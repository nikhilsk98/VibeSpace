// Start the E2E backend: the real FastAPI app on in-memory fakes (Deployment/tests/e2e_server.py) serving dist/.
// Python: $E2E_PYTHON, else Deployment/.venv/bin/python, else python3.
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const deployment = join(root, "..", "Deployment");
const venv = join(deployment, ".venv", "bin", "python");
const python = process.env.E2E_PYTHON ?? (existsSync(venv) ? venv : "python3");
const port = process.env.E2E_PORT ?? "8787";
const child = spawn(python, ["-m", "tests.e2e_server", "--port", port, "--dist", join(root, "dist")], {
  cwd: deployment,
  stdio: "inherit",
});
const stop = () => child.kill("SIGTERM");
process.on("SIGINT", stop);
process.on("SIGTERM", stop);
child.on("exit", (code) => process.exit(code ?? 0));
