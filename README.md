# rsibox-jupyter

Official Jupyter ecosystem extension (`KernelProvisionerBase` + Jupyter Server v2 + JupyterLab 4) for [RSIBox](https://rsibox.ai) GPU sandboxes.

Run your **local** JupyterLab 4, Notebook 7+, `jupyter console`, `nbconvert`, or `papermill` directly against remote RSIBox GPU sandboxes over **a single multiplexed authenticated WebSocket** through the SDK’s authenticated direct node connection — with zero browser redirects, zero hardcoded domains, and automatic kernelspec discovery.

## Features

- **Zero registration required**: Installing `rsibox-jupyter` automatically registers:
  - `rsibox-provisioner` (`jupyter_client.kernel_provisioners` entry point)
  - `RSIBox GPU (Python 3)` and `RSIBox CPU (Python 3)` kernelspecs
  - `rsibox_jupyter` Jupyter Server v2 extension (`/rsibox/*`)
- **Single-WebSocket local ZMQ bridge**: Bridges 5 local loopback ZMQ sockets (`shell`, `iopub`, `stdin`, `control`, `hb`) to 1 authenticated remote `wss://` channel using `v1.kernel.websocket.jupyter.org` binary framing (WebSocket v1 required), `30s` WebSocket keepalive pings, local heartbeat responses, and exponential-backoff auto-reconnect across Wi-Fi blips or laptop sleep without dropping GPU VRAM.
- **Powered by the official `rsibox` Python SDK**: Uses [`rsibox`](https://github.com/BakeLab/rsibox_sdk) (`RsiboxClient`) directly with zero CLI subprocess shell-outs. Automatically inherits `RSIBOX_API_KEY`, `RSIBOX_API_URL`, `RSIBOX_PROJECT`, and saved `rsibox login` / `rsibox project use` credentials, opens a renewable direct connection to the node, and bootstraps a headless `jupyter-server` inside the sandbox (idempotently reusing running servers and tokens on re-attach). Secret tokens are sent strictly via `Authorization: token <token>` headers and redacted from errors and logs.
- **Safe sandbox lifecycle**: Shutting down a kernel only terminates the remote kernel (`DELETE /api/kernels/{id}`) and leaves your sandbox and files intact unless `auto_stop_on_shutdown=True` is explicitly configured.
- **Universal fallback**: Includes `python -m rsibox_jupyter.launcher -f {connection_file}` for frontends that invoke `kernel.json` `argv` directly.
- **IPython magics**: `%rsibox_push`, `%rsibox_pull`, and `%rsibox_gpu` backed directly by the `rsibox` Python SDK.

## Requirements

- Python **3.11+** (works across Python 3.11 / 3.12 / 3.13 / 3.14 `conda` and `venv` Jupyter installations)
- RSIBox credentials via `RSIBOX_API_KEY` (and optional `RSIBOX_PROJECT` / `RSIBOX_API_URL`) or a saved [`rsibox login`](https://github.com/BakeLab/rsibox_sdk) session

## Installation

```bash
pip install rsibox-jupyter
```

Or with `uv`:

```bash
uv pip install rsibox-jupyter
```

Verify that Jupyter discovered the kernelspecs and server extension:

```bash
jupyter kernelspec list
jupyter server extension list
```

## Quickstart

### JupyterLab 4 / Notebook 7+

```bash
jupyter lab
```

Select **RSIBox GPU (Python 3)** or **RSIBox CPU (Python 3)** from the Launcher, or open the **RSIBox** sidebar panel to attach to an existing sandbox or launch a new GPU sandbox.

### Headless execution (`nbconvert` / `papermill`)

```bash
jupyter nbconvert --to notebook --execute train.ipynb \
  --ExecutePreprocessor.kernel_name=rsibox-gpu
```

```bash
papermill train.ipynb train-out.ipynb -k rsibox-gpu
```

### Attaching to an existing sandbox

Set `RSIBOX_JUPYTER_BOX_ID=<box_id>` (or configure `RSIBoxKernelProvisioner.box_id`) before launching a kernel:

```bash
RSIBOX_JUPYTER_BOX_ID=sbx_01j... jupyter console --kernel rsibox-gpu
```

### IPython Magics

```python
%load_ext rsibox_jupyter.magics

%rsibox_push ./dataset.parquet /root/workspace/dataset.parquet
%rsibox_pull /root/workspace/checkpoint.pt ./checkpoint.pt
%rsibox_gpu
```

## Development

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
ruff check --target-version py311 .
ruff format --check .
```

To build the optional JupyterLab 4 frontend bundle:

```bash
npm install
npm run build:prod
uv build
```

## License

Apache-2.0

## Development checks

Use Node.js 24 and Python 3.11 or newer. Install the locked development dependencies
with `npm ci` and `uv sync --frozen --extra dev`, then run:

```sh
npm run lint
npm run typecheck
uv run --no-sync ruff check .
uv run --no-sync mypy
uv run --no-sync pytest -q
```

CI checks Python 3.11 and 3.14, builds the JupyterLab extension, and builds the Python
package. Tests use local mock services and do not require a live RSIBox account.

### Direct node connections

The node must run the direct-port-enabled BB release and advertise a reachable
`port_connect` TLS endpoint. The SDK pins the node certificate using the
authenticated CP response. Data travels directly between this Jupyter client
and the node; the gateway and CP only authorize and renew access. LAN, VPN or
public routing must already allow that connection.

Jupyter no longer requests public ingress or waits for a tunnel domain. Its
HTTP/WebSocket client connects through an SDK-owned loopback forward to the
guest Jupyter Server. Each kernel owns its forward, and shutdown, failed launch
and restart close it. Closing a notebook leaves the sandbox running unless
automatic sandbox shutdown is explicitly enabled.

SDK leases renew automatically; an expired login still requires signing in again.
Only Jupyter Server 2 and its WebSocket v1 protocol are supported. The old
`allow_cidrs` connect parameter is rejected because this connection uses scoped
authorization rather than a public ingress allow-list.
