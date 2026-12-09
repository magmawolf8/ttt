# Shared settings for the cluster-side scripts. Source this; do not run it.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export WORK="${WORK:-$HOME/sky_workdir}"
export OPENPI_DIR="${OPENPI_DIR:-$HOME/openpi}"
export OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479
export DATA="${DATA:-$HOME/ttt_data}"
export HF_LEROBOT_HOME="$DATA/lerobot"
export OPENPI_DATA_HOME="$DATA/openpi_cache"
export MUJOCO_GL=egl
export HF_HUB_OFFLINE=1          # datasets are local; never ask the Hub
export TOKENIZERS_PARALLELISM=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# SkyPilot runs jobs with OMP_NUM_THREADS=1, which also makes `nproc` report one CPU. All
# throughput here was measured without it, so drop it.
unset OMP_NUM_THREADS
CPUS="$(getconf _NPROCESSORS_ONLN)"
SIM="$WORK/.venv/bin/python"
PI="$OPENPI_DIR/.venv/bin/python"
REMOTE="s3://${BUCKET:?set BUCKET}"
mkdir -p "$DATA"

# Bucket transfer: the AWS CLI when the instance has credentials, otherwise the /bucket mount.
if aws s3 ls "$REMOTE" >/dev/null 2>&1; then
  up()   { aws s3 sync --only-show-errors "$1" "$REMOTE/$2"; }
  down() { aws s3 sync --only-show-errors "$REMOTE/$1" "$2"; }
  upfile() { aws s3 cp --only-show-errors "$1" "$REMOTE/$2"; }
  exists() { [ -n "$(aws s3 ls "$REMOTE/$1" 2>/dev/null)" ]; }
  downfile() { mkdir -p "$(dirname "$2")" && aws s3 cp --only-show-errors "$REMOTE/$1" "$2"; }
else
  echo "AWS CLI cannot reach $REMOTE ($(aws s3 ls "$REMOTE" 2>&1 | tail -1 | cut -c1-160)); using the /bucket mount" >&2
  up()   { mkdir -p "/bucket/$2" && cp -r "$1"/. "/bucket/$2/"; }
  down() { mkdir -p "$2"; if [ -e "/bucket/$1" ]; then cp -r "/bucket/$1"/. "$2/"; fi; }
  upfile() { mkdir -p "$(dirname "/bucket/$2")" && cp "$1" "/bucket/$2"; }
  exists() { [ -e "/bucket/$1" ]; }
  downfile() { mkdir -p "$(dirname "$2")" && cp "/bucket/$1" "$2"; }
fi

serve() {  # serve <config> <checkpoint dir> <port> <log>: start a policy server and wait until it answers
  (cd "$DATA" && XLA_PYTHON_CLIENT_MEM_FRACTION="${SERVE_MEM_FRACTION:-0.20}" \
     "$PI" "$WORK/openpi_ext/cli.py" serve --port "$3" policy:checkpoint --policy.config "$1" --policy.dir "$2" >"$4" 2>&1) &
  SERVER_PID=$!
  for _ in $(seq 1 240); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "Policy server exited:" >&2; tail -30 "$4" >&2; return 1; fi
    if (echo >"/dev/tcp/127.0.0.1/$3") 2>/dev/null; then return 0; fi
    sleep 5
  done
  echo "Policy server did not start within 20 minutes" >&2; tail -30 "$4" >&2; return 1
}
stop_server() { pkill -P "$SERVER_PID" 2>/dev/null || true; kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
