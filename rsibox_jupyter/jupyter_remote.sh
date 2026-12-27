#!/bin/sh
# Headless Jupyter server bootstrap executed inside a Linux Box as root.
# No local credentials are forwarded; authentication uses a 256-bit hex token
# stored atomically in a 0600 file and passed to jupyter-server via JUPYTER_TOKEN.
set -eu
umask 077

PORT="${1:-}"
WORKSPACE="${2:-}"
INSTALL_MODE="${3:-auto}"
EXPLICIT_PYTHON="${4:-}"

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

if [ -n "$EXPLICIT_PYTHON" ]; then
  case "$EXPLICIT_PYTHON" in
    /*) ;;
    *)
      echo "Python path must be an absolute path: $EXPLICIT_PYTHON" >&2
      exit 1
      ;;
  esac
fi

STATE_DIR="/run/rsibox-jupyter"
mkdir -p "$STATE_DIR"
chmod 700 "$STATE_DIR"

TOKEN_FILE="$STATE_DIR/port-${PORT}.token"
META_FILE="$STATE_DIR/port-${PORT}.meta"
LOG_FILE="$STATE_DIR/port-${PORT}.log"
PID_FILE="$STATE_DIR/port-${PORT}.pid"
LOCK_FILE="$STATE_DIR/port-${PORT}.lock"

TMP_TOKEN=""
TMP_META=""
cleanup_tmp() {
  if [ -n "$TMP_TOKEN" ]; then
    rm -f "$TMP_TOKEN"
  fi
  if [ -n "$TMP_META" ]; then
    rm -f "$TMP_META"
  fi
}
trap 'cleanup_tmp' EXIT
trap 'cleanup_tmp; trap - HUP; kill -HUP $$' HUP
trap 'cleanup_tmp; trap - INT; kill -INT $$' INT
trap 'cleanup_tmp; trap - TERM; kill -TERM $$' TERM

exec 9>"$LOCK_FILE"
if command -v flock >/dev/null 2>&1; then
  flock -x 9
fi

VENV_DIR="/opt/rsibox-jupyter/venv"
JUPYTER_SERVER_SPEC="jupyter-server>=2.14.0,<3"
SELECTED_PYTHON=""
RUNNING_WORKSPACE=""
RUNNING_PYTHON=""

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
        curl -sS --noproxy '*' --config - --connect-timeout 2 --max-time 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/api/status" 2>/dev/null || true
    )"
    [ "$code" = "200" ]
    return $?
  fi
  probe_py=""
  for cand in "$(command -v python3 2>/dev/null || true)" "$SELECTED_PYTHON" "$EXPLICIT_PYTHON" "$RUNNING_PYTHON" "$VENV_DIR/bin/python" "/usr/bin/python"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      probe_py="$cand"
      break
    fi
  done
  if [ -n "$probe_py" ]; then
    RSIBOX_PROBE_TOKEN="$probe_token" RSIBOX_PROBE_PORT="$PORT" "$probe_py" -c '
import os, sys, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
req = urllib.request.Request(
    "http://127.0.0.1:" + os.environ["RSIBOX_PROBE_PORT"] + "/api/status",
    headers={"Authorization": "token " + os.environ["RSIBOX_PROBE_TOKEN"]},
)
try:
    with opener.open(req, timeout=5) as resp:
        sys.exit(0 if resp.status == 200 else 1)
except Exception:
    sys.exit(1)
'
    return $?
  fi
  return 1
}

# Idempotent re-attach: reuse an existing healthy jupyter-server and its token
# without interrupting running kernels or GPU memory allocations.
if [ -r "$TOKEN_FILE" ]; then
  EXISTING_TOKEN="$(tr -d '\r\n' < "$TOKEN_FILE")"
  if [ -r "$META_FILE" ]; then
    while IFS= read -r meta_line; do
      case "$meta_line" in
        workspace=*) RUNNING_WORKSPACE="${meta_line#workspace=}" ;;
        python=*) RUNNING_PYTHON="${meta_line#python=}" ;;
      esac
    done < "$META_FILE"
  fi
  if valid_hex_token "$EXISTING_TOKEN" && check_health "$EXISTING_TOKEN"; then
    if [ -n "$RUNNING_WORKSPACE" ] && [ "$RUNNING_WORKSPACE" != "$WORKSPACE" ]; then
      echo "A healthy jupyter-server is already running on port $PORT with workspace '$RUNNING_WORKSPACE' (requested '$WORKSPACE'); pass matching workspace or choose a different port" >&2
      exit 1
    fi
    if [ -n "$EXPLICIT_PYTHON" ] && [ -n "$RUNNING_PYTHON" ] && [ "$RUNNING_PYTHON" != "$EXPLICIT_PYTHON" ]; then
      echo "A healthy jupyter-server is already running on port $PORT using Python '$RUNNING_PYTHON' (requested '$EXPLICIT_PYTHON'); omit python_path to reuse it, pass '$RUNNING_PYTHON', or choose a different port" >&2
      exit 1
    fi
    mkdir -p "$WORKSPACE"
    printf '\nRSIBOX_JUPYTER_READY {"token":"%s","reused":true}\n' "$EXISTING_TOKEN"
    exit 0
  fi
fi

python_ready() {
  py="$1"
  [ -x "$py" ] && "$py" -c 'import jupyter_server, ipykernel' >/dev/null 2>&1
}

find_jupyter_python() {
  if [ -n "$EXPLICIT_PYTHON" ]; then
    if python_ready "$EXPLICIT_PYTHON"; then
      SELECTED_PYTHON="$EXPLICIT_PYTHON"
      return 0
    fi
    return 1
  fi
  if [ -f /etc/arch-release ] && command -v pacman >/dev/null 2>&1; then
    if python_ready /usr/bin/python; then
      SELECTED_PYTHON="/usr/bin/python"
      return 0
    fi
    return 1
  fi
  for cand in "$VENV_DIR/bin/python" "/usr/bin/python3" "$(command -v python3 2>/dev/null || true)"; do
    if [ -n "$cand" ] && python_ready "$cand"; then
      SELECTED_PYTHON="$cand"
      return 0
    fi
  done
  return 1
}

install_pip_packages() {
  target_py="$1"
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$target_py" "$JUPYTER_SERVER_SPEC" ipykernel >&2
    return $?
  fi
  if "$target_py" -m pip help install 2>/dev/null | grep -q -- '--break-system-packages'; then
    "$target_py" -m pip install --break-system-packages --no-cache-dir "$JUPYTER_SERVER_SPEC" ipykernel >&2
    return $?
  fi
  "$target_py" -m pip install --no-cache-dir "$JUPYTER_SERVER_SPEC" ipykernel >&2
}

if ! find_jupyter_python; then
  if [ "$INSTALL_MODE" = "no-install" ]; then
    echo "Required Jupyter packages are not installed in this Box; rerun without no_install to install them" >&2
    exit 1
  fi
  if [ -n "$EXPLICIT_PYTHON" ]; then
    if [ ! -x "$EXPLICIT_PYTHON" ]; then
      echo "Explicit Python interpreter is not executable: $EXPLICIT_PYTHON" >&2
      exit 1
    fi
    echo "Installing Jupyter packages into $EXPLICIT_PYTHON..." >&2
    install_pip_packages "$EXPLICIT_PYTHON"
  elif [ -f /etc/arch-release ] && command -v pacman >/dev/null 2>&1; then
    echo "Installing Arch packages jupyter-server and python-ipykernel..." >&2
    # Refresh metadata and install only these packages and their dependencies.
    pacman -Sy --noconfirm >&2
    pacman -S --needed --noconfirm -- jupyter-server python-ipykernel >&2
  else
    echo "Installing Jupyter packages into $VENV_DIR..." >&2
    mkdir -p "$(dirname "$VENV_DIR")"
    if [ -x "$VENV_DIR/bin/python" ]; then
      install_pip_packages "$VENV_DIR/bin/python"
    elif command -v uv >/dev/null 2>&1; then
      uv venv "$VENV_DIR" >&2
      install_pip_packages "$VENV_DIR/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
      if python3 -m venv "$VENV_DIR" >&2 2>/dev/null; then
        install_pip_packages "$VENV_DIR/bin/python"
      else
        rm -rf "$VENV_DIR"
        install_pip_packages "$(command -v python3)"
      fi
    else
      echo "Neither uv nor python3 is installed in this Box; cannot install Jupyter" >&2
      exit 1
    fi
  fi
  if ! find_jupyter_python; then
    echo "Jupyter package installation completed, but Python could not import jupyter_server and ipykernel" >&2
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

TMP_TOKEN="$(mktemp "$STATE_DIR/.port-${PORT}.token.XXXXXX")"
printf '%s\n' "$TOKEN" > "$TMP_TOKEN"
chmod 600 "$TMP_TOKEN"

TMP_META="$(mktemp "$STATE_DIR/.port-${PORT}.meta.XXXXXX")"
printf 'workspace=%s\npython=%s\n' "$WORKSPACE" "$SELECTED_PYTHON" > "$TMP_META"
chmod 600 "$TMP_META"

mkdir -p "$WORKSPACE"
: > "$LOG_FILE"
chmod 600 "$LOG_FILE"

launch_server() {
  set -- "$SELECTED_PYTHON" -m jupyter_server
  set -- "$@" \
    --ServerApp.ip=127.0.0.1 \
    "--ServerApp.port=$PORT" \
    --ServerApp.port_retries=0 \
    --ServerApp.open_browser=False \
    --ServerApp.allow_remote_access=True \
    --ServerApp.allow_root=True \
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
    mv -f "$TMP_META" "$META_FILE"
    TMP_META=""
    mv -f "$TMP_TOKEN" "$TOKEN_FILE"
    TMP_TOKEN=""
    printf '\nRSIBOX_JUPYTER_READY {"token":"%s","reused":false}\n' "$TOKEN"
    exit 0
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    rm -f "$PID_FILE"
    echo "jupyter-server exited before becoming ready:" >&2
    tail -n 40 "$LOG_FILE" >&2 || true
    exit 1
  fi
  ATTEMPTS=$((ATTEMPTS + 1))
  sleep 1
done

kill "$SERVER_PID" 2>/dev/null || true
sleep 1
kill -9 "$SERVER_PID" 2>/dev/null || true
rm -f "$PID_FILE"
echo "Timed out waiting for jupyter-server on 127.0.0.1:${PORT}:" >&2
tail -n 40 "$LOG_FILE" >&2 || true
exit 1
