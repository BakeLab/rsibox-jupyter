#!/bin/sh
# Headless Jupyter server bootstrap executed inside a Linux Box as root.
# No local credentials are forwarded; authentication uses a 256-bit hex token
# stored atomically in a 0600 file and passed to jupyter-server via JUPYTER_TOKEN.
set -eu
umask 077

PORT="${1:-}"
WORKSPACE="${2:-}"
INSTALL_MODE="${3:-auto}"

case "$PORT" in
  ''|*[!0-9]*)
    echo "Invalid Jupyter port: $PORT" >&2
    exit 1
    ;;
esac
if [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
  echo "Jupyter port out of range: $PORT" >&2
  exit 1
fi

case "$WORKSPACE" in
  /*) ;;
  *)
    echo "Jupyter workspace must be an absolute path: $WORKSPACE" >&2
    exit 1
    ;;
esac

if [ "$INSTALL_MODE" != "auto" ] && [ "$INSTALL_MODE" != "no-install" ]; then
  echo "Invalid install mode: $INSTALL_MODE" >&2
  exit 1
fi

# Overridable only so the test-suite can run this script unprivileged.
STATE_DIR="${RSIBOX_JUPYTER_STATE_DIR:-/run/rsibox-jupyter}"
REUSE_ATTEMPTS="${RSIBOX_JUPYTER_REUSE_ATTEMPTS:-15}"
case "$REUSE_ATTEMPTS" in
  ''|*[!0-9]*) REUSE_ATTEMPTS=15 ;;
esac
mkdir -p "$STATE_DIR"
chmod 700 "$STATE_DIR"

TOKEN_FILE="$STATE_DIR/port-${PORT}.token"
LOG_FILE="$STATE_DIR/port-${PORT}.log"
PID_FILE="$STATE_DIR/port-${PORT}.pid"
LOCK_FILE="$STATE_DIR/port-${PORT}.lock"

exec 9>"$LOCK_FILE"
if command -v flock >/dev/null 2>&1; then
  flock -x 9
fi

valid_hex_token() {
  tok="$1"
  case "$tok" in
    *[!0-9a-f]*) return 1 ;;
  esac
  [ "${#tok}" -eq 64 ]
}

check_health() {
  probe_token="$1"
  if command -v curl >/dev/null 2>&1; then
    code="$(
      printf 'header = "Authorization: token %s"\n' "$probe_token" |
        curl -sS --config - --connect-timeout 2 --max-time 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/api/status" 2>/dev/null || true
    )"
    [ "$code" = "200" ]
    return $?
  fi
  if command -v python3 >/dev/null 2>&1; then
    RSIBOX_PROBE_TOKEN="$probe_token" RSIBOX_PROBE_PORT="$PORT" python3 -c '
import os, sys, urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:" + os.environ["RSIBOX_PROBE_PORT"] + "/api/status",
    headers={"Authorization": "token " + os.environ["RSIBOX_PROBE_TOKEN"]},
)
try:
    with urllib.request.urlopen(req, timeout=5) as resp:
        sys.exit(0 if resp.status == 200 else 1)
except Exception:
    sys.exit(1)
'
    return $?
  fi
  return 1
}

# True if the jupyter-server recorded in PID_FILE is still running.
server_alive() {
  [ -r "$PID_FILE" ] || return 1
  old_pid="$(tr -cd '0-9' < "$PID_FILE")"
  [ -n "$old_pid" ] || return 1
  kill -0 "$old_pid" 2>/dev/null || return 1
  if [ -r "/proc/$old_pid/cmdline" ]; then
    # Guard against PID reuse by an unrelated process.
    tr '\000' ' ' < "/proc/$old_pid/cmdline" | grep -q jupyter || return 1
  fi
  return 0
}

# Idempotent re-attach: reuse an existing healthy jupyter-server and its token
# without interrupting running kernels or GPU memory allocations.
if [ -r "$TOKEN_FILE" ]; then
  EXISTING_TOKEN="$(tr -d '\r\n' < "$TOKEN_FILE")"
  if valid_hex_token "$EXISTING_TOKEN"; then
    REUSE_TRIES=0
    while :; do
      if check_health "$EXISTING_TOKEN"; then
        mkdir -p "$WORKSPACE"
        printf '\nRSIBOX_JUPYTER_READY {"token":"%s","reused":true}\n' "$EXISTING_TOKEN"
        exit 0
      fi
      # A dead server can be replaced. A live but busy/unresponsive one must not be:
      # rotating the token file would lock every client out of it for good, and a
      # second server could not bind the port anyway.
      if ! server_alive; then
        break
      fi
      REUSE_TRIES=$((REUSE_TRIES + 1))
      if [ "$REUSE_TRIES" -ge "$REUSE_ATTEMPTS" ]; then
        echo "jupyter-server (pid $old_pid) on 127.0.0.1:${PORT} is running but not responding; not replacing it. Retry later or stop that process." >&2
        exit 1
      fi
      sleep 1
    done
  fi
fi

VENV_DIR="/opt/rsibox-jupyter/venv"
SERVER_MODE=""
SERVER_BIN=""

find_jupyter() {
  if [ -x "$VENV_DIR/bin/python" ] && [ -x "$VENV_DIR/bin/jupyter-server" ] &&
     "$VENV_DIR/bin/python" -c 'import jupyter_server, ipykernel' >/dev/null 2>&1; then
    SERVER_MODE="bin"
    SERVER_BIN="$VENV_DIR/bin/jupyter-server"
    return 0
  fi
  if command -v jupyter-server >/dev/null 2>&1; then
    cand="$(command -v jupyter-server)"
    cand_dir="$(dirname "$cand")"
    if [ -x "$cand_dir/python" ] && "$cand_dir/python" -c 'import jupyter_server, ipykernel' >/dev/null 2>&1; then
      SERVER_MODE="bin"
      SERVER_BIN="$cand"
      return 0
    fi
    if [ -x "$cand_dir/python3" ] && "$cand_dir/python3" -c 'import jupyter_server, ipykernel' >/dev/null 2>&1; then
      SERVER_MODE="bin"
      SERVER_BIN="$cand"
      return 0
    fi
    if command -v python3 >/dev/null 2>&1 && python3 -c 'import jupyter_server, ipykernel' >/dev/null 2>&1; then
      SERVER_MODE="bin"
      SERVER_BIN="$cand"
      return 0
    fi
  fi
  if command -v python3 >/dev/null 2>&1 &&
     python3 -c 'import jupyter_server, ipykernel' >/dev/null 2>&1; then
    SERVER_MODE="module"
    SERVER_BIN="$(command -v python3)"
    return 0
  fi
  return 1
}

if ! find_jupyter; then
  if [ "$INSTALL_MODE" = "no-install" ]; then
    echo "jupyter-server and ipykernel are not installed in this Box; rerun without no_install to install them automatically" >&2
    exit 1
  fi
  echo "Installing jupyter-server and ipykernel..." >&2
  mkdir -p "$(dirname "$VENV_DIR")"
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR" >&2
    uv pip install --python "$VENV_DIR/bin/python" jupyter-server ipykernel >&2
  elif command -v python3 >/dev/null 2>&1; then
    if python3 -m venv "$VENV_DIR" >&2 2>/dev/null; then
      "$VENV_DIR/bin/pip" install --no-cache-dir jupyter-server ipykernel >&2
    elif command -v pip3 >/dev/null 2>&1; then
      pip3 install --break-system-packages --no-cache-dir jupyter-server ipykernel >&2
    else
      python3 -m pip install --break-system-packages --no-cache-dir jupyter-server ipykernel >&2
    fi
  else
    echo "Neither uv nor python3 is installed in this Box; cannot install jupyter-server" >&2
    exit 1
  fi
  if ! find_jupyter; then
    echo "jupyter-server and ipykernel installation completed, but jupyter-server could not be located" >&2
    exit 1
  fi
fi

if command -v openssl >/dev/null 2>&1; then
  TOKEN="$(openssl rand -hex 32)"
else
  TOKEN="$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n\r\t')"
fi
if ! valid_hex_token "$TOKEN"; then
  echo "Failed to generate a 256-bit random hex token" >&2
  exit 1
fi

TMP_TOKEN="$STATE_DIR/.port-${PORT}.token.$$"
printf '%s\n' "$TOKEN" > "$TMP_TOKEN"
chmod 600 "$TMP_TOKEN"
mv -f "$TMP_TOKEN" "$TOKEN_FILE"

mkdir -p "$WORKSPACE"
: > "$LOG_FILE"
chmod 600 "$LOG_FILE"

launch_server() {
  if [ "$SERVER_MODE" = "bin" ]; then
    set -- "$SERVER_BIN"
  else
    set -- "$SERVER_BIN" -m jupyter_server
  fi
  set -- "$@" \
    --ServerApp.ip=127.0.0.1 \
    "--ServerApp.port=$PORT" \
    --ServerApp.port_retries=0 \
    --ServerApp.open_browser=False \
    --ServerApp.allow_remote_access=True \
    --ServerApp.websocket_ping_interval=30000 \
    "--ServerApp.root_dir=$WORKSPACE" \
    --ServerApp.disable_check_xsrf=False
  if command -v setsid >/dev/null 2>&1; then
    JUPYTER_TOKEN="$TOKEN" setsid "$@" </dev/null >>"$LOG_FILE" 2>&1 9>&- &
  else
    JUPYTER_TOKEN="$TOKEN" nohup "$@" </dev/null >>"$LOG_FILE" 2>&1 9>&- &
  fi
  SERVER_PID=$!
  printf '%s\n' "$SERVER_PID" > "$PID_FILE"
}

launch_server

ATTEMPTS=0
MAX_ATTEMPTS=60
while [ "$ATTEMPTS" -lt "$MAX_ATTEMPTS" ]; do
  if check_health "$TOKEN"; then
    printf '\nRSIBOX_JUPYTER_READY {"token":"%s","reused":false}\n' "$TOKEN"
    exit 0
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "jupyter-server exited before becoming ready:" >&2
    tail -n 40 "$LOG_FILE" >&2 || true
    exit 1
  fi
  ATTEMPTS=$((ATTEMPTS + 1))
  sleep 1
done

echo "Timed out waiting for jupyter-server on 127.0.0.1:${PORT}:" >&2
tail -n 40 "$LOG_FILE" >&2 || true
exit 1
