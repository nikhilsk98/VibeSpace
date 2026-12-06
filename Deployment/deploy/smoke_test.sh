#!/usr/bin/env bash
# Smoke test of a deployed VibeSpace API revision (used by deploy.sh before any traffic is moved to it).
#
#   bash Deployment/deploy/smoke_test.sh <base-url> <expected-model-version> [result.json]
#
# Calls GET /health (retried while the revision starts, and while a lazy v1 model is still loading), GET /model-info (version must equal the expected
# champion), POST /predict and POST /recommend with sample inputs, GET /moods and GET /, the app API
# (GET /api/health, POST /api/recommendations as a guest), saves every response, and lets deploy/helpers.py judge them. Requests carry X-VibeSpace-Simulation: smoke so the drift
# monitor ignores them. Exit code 0 when every check passes, 1 otherwise.
set -euo pipefail

URL="${1:?usage: smoke_test.sh <base-url> <expected-model-version> [result.json]}"
EXPECTED="${2:?expected model version required}"
RESULT_FILE="${3:-}"
HEALTH_TIMEOUT="${SMOKE_HEALTH_TIMEOUT:-300}"  # a lazy v1 load can take ~3 min under CPU throttling
HEALTH_INTERVAL="${SMOKE_HEALTH_INTERVAL:-5}"
DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT
URL="${URL%/}"

now_ms() { "${PYTHON}" -c 'import time; print(int(time.time() * 1000))'; }

call() {  # name method path [json-body]
  local name="$1" method="$2" path="$3" body="${4:-}" start end code
  start="$(now_ms)"
  if [[ -n "${body}" ]]; then
    code="$(curl -sS -o "${WORK}/${name}.body" -w '%{http_code}' --max-time 60 -X "${method}" \
      -H 'Content-Type: application/json' -H 'X-VibeSpace-Simulation: smoke' -d "${body}" "${URL}${path}" || true)"
  else
    code="$(curl -sS -o "${WORK}/${name}.body" -w '%{http_code}' --max-time 60 \
      -H 'X-VibeSpace-Simulation: smoke' "${URL}${path}" || true)"
  fi
  end="$(now_ms)"
  echo "${code:-000}" >"${WORK}/${name}.code"
  echo "\"${name}\": $((end - start))" >>"${WORK}/latency.parts"
  printf '  %-11s %s %s -> HTTP %s (%s ms)\n' "${name}" "${method}" "${path}" "${code:-000}" "$((end - start))"
}

echo "Smoke test of ${URL} (expecting model ${EXPECTED})"
deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
first=1
while :; do
  call health GET /health
  # VIBESPACE_V1=lazy: /health is 200 while the v1 model still loads in the background ("v1-loading"); wait for it
  if [[ "$(cat "${WORK}/health.code")" == "200" ]] && ! grep -q '"v1-loading"' "${WORK}/health.body"; then break; fi
  if (( $(date +%s) >= deadline )); then echo "  /health did not answer 200 within ${HEALTH_TIMEOUT} s"; break; fi
  if (( first )); then echo "  waiting for the revision to become healthy..."; first=0; fi
  : >"${WORK}/latency.parts"
  sleep "${HEALTH_INTERVAL}"
done

call model-info GET /model-info
call predict POST /predict '{"title": "Smoke test", "overview": "A retired hitman is pulled back into the criminal underworld when gangsters kill the dog his late wife left him.", "genres": ["action", "thriller"], "runtime": 101, "release_year": 2014, "language": "en", "popularity": 40, "vote_count": 18000, "vote_average": 7.4}'
call recommend POST /recommend '{"mood": "feel_good", "k": 5}'
call moods GET /moods
call index GET /
call api-health GET /api/health
call api-deck POST /api/recommendations '{"moods": ["cozy"], "count": 5}'

{ echo "{"; paste -sd, "${WORK}/latency.parts"; echo "}"; } >"${WORK}/latency.json"

set +e
result="$("${PYTHON}" "${DEPLOY_DIR}/helpers.py" smoke-check --dir "${WORK}" --expect-version "${EXPECTED}")"
status=$?
set -e
echo "${result}"
if [[ -n "${RESULT_FILE}" ]]; then echo "${result}" >"${RESULT_FILE}"; fi
if (( status == 0 )); then echo "Smoke test PASSED"; else echo "Smoke test FAILED"; fi
exit "${status}"
