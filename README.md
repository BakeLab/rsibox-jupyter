# rsibox-jupyter

Official Jupyter ecosystem extension (`KernelProvisionerBase` + Jupyter Server v2 + JupyterLab 4) for [RSIBox](https://rsibox.ai) GPU sandboxes.

Run your **local** JupyterLab 4, Notebook 7+, `jupyter console`, `nbconvert`, or `papermill` directly against remote RSIBox GPU sandboxes over **a single multiplexed authenticated WebSocket** through the SDK's authenticated private node port connection — with zero browser redirects, zero public ingress required, and automatic kernelspec discovery.

## Features

- **Zero registration required**: Installing `rsibox-jupyter` automatically registers:
  - `rsibox-provisioner` (`jupyter_client.kernel_provisioners` entry point)
  - `RSIBox GPU (Python 3)` and `RSIBox CPU (Python 3)` kernelspecs
  - `rsibox_jupyter` Jupyter Server v2 extension (`/rsibox/*`)
  - Prebuilt JupyterLab 4 sidebar to list, create, and attach sandboxes to notebooks
- **Single-WebSocket local ZMQ bridge**: Bridges 5 local loopback ZMQ sockets (`shell`, `iopub`, `stdin`, `control`, `hb`) to 1 authenticated remote channel using `v1.kernel.websocket.jupyter.org` binary framing (WebSocket v1 required), `30s` WebSocket keepalive pings, local heartbeat responses, and exponential-backoff auto-reconnect across Wi-Fi blips or laptop sleep without dropping GPU VRAM.
- **Powered by the official `rsibox` Python SDK (`>=1.5.0`)**: Uses [`rsibox`](https://github.com/BakeLab/rsibox_sdk) (`RsiboxClient.connect_sandbox_port`) directly with TLS certificate pinning and automatic 30-minute lease renewal. Reuses saved `rsibox login` / `rsibox project use` credentials or `RSIBOX_API_KEY` / `RSIBOX_PROJECT` / `RSIBOX_API_URL`, and bootstraps a headless `jupyter-server` inside the sandbox (idempotently reusing running servers and tokens on re-attach). Secret tokens are sent strictly via `Authorization: token <token>` headers and redacted from errors and logs.
- **Safe sandbox lifecycle**: Shutting down a kernel only terminates the remote kernel (`DELETE /api/kernels/{id}`) and leaves your sandbox and files intact unless `auto_stop_on_shutdown=True` is explicitly configured.
- **Universal fallback**: Includes `python -m rsibox_jupyter.launcher -f {connection_file}` for frontends that invoke `kernel.json` `argv` directly.
- **IPython magics**: `%rsibox_push`, `%rsibox_pull`, and `%rsibox_gpu` backed directly by the `rsibox` Python SDK.

## Install

Requires Python 3.11 or newer. In the environment used by Jupyter:

```bash
pip install --upgrade rsibox-jupyter 'jupyterlab>=4,<5'
jupyter kernelspec list
jupyter server extension list
jupyter labextension list
jupyter lab
```

The wheel includes the prebuilt JupyterLab sidebar; Node.js is not needed to install it.
The kernel provisioner and IPython magics also work in Notebook 7+, `jupyter console`, `nbconvert`, and `papermill`.

## Quickstart

### JupyterLab 4 / Notebook 7+

Select **RSIBox GPU (Python 3)** or **RSIBox CPU (Python 3)** from the Launcher, or open the **RSIBox** sidebar to attach to an existing sandbox or click **+ GPU Box** to create and attach a fresh GPU sandbox.

### Headless execution (`nbconvert` / `papermill`)

```bash
jupyter nbconvert --to notebook --execute train.ipynb \
  --ExecutePreprocessor.kernel_name=rsibox-gpu
papermill train.ipynb train-out.ipynb -k rsibox-gpu
```

### Attaching to an existing sandbox

```bash
RSIBOX_JUPYTER_BOX_ID=sbx_01j... jupyter console --kernel rsibox-gpu
```

### Guest Python, air-gapped sandboxes, and non-Arch bootstrap

- **`RSIBOX_JUPYTER_PYTHON`**: Set an absolute path inside the sandbox (for example `/root/.venv/bin/python` or a conda environment) to run `jupyter-server` and the kernel with that interpreter.
- **`RSIBOX_JUPYTER_NETWORK`**: Controls sandbox networking on creation (`gateway` by default, or `none` for air-gapped sandboxes). When using `network=none`, pair with preinstalled Jupyter packages (`no_install=True` / `RSIBOX_JUPYTER_PYTHON`) because the sandbox has no outbound internet access.
- **Guest bootstrap**: On Arch Linux sandboxes, the bootstrap script installs `jupyter-server` and `python-ipykernel` via `pacman` and runs `/usr/bin/python`. On non-Arch Linux distributions (Debian, Ubuntu, etc.), it creates or reuses an isolated virtual environment at `/opt/rsibox-jupyter/venv` (via `uv` or `python3 -m venv`, falling back to `pip` if needed) unless `RSIBOX_JUPYTER_PYTHON` is specified.

### Files and GPU status

```python
%load_ext rsibox_jupyter.magics
%env RSIBOX_JUPYTER_BOX_ID=SANDBOX_ID
%rsibox_push ./dataset.parquet /root/workspace/dataset.parquet
%rsibox_pull /root/workspace/checkpoint.pt ./checkpoint.pt
%rsibox_gpu
```

## Development

Use Python 3.11+ and Node.js 24:

```bash
uv sync --frozen --extra dev
npm ci
make lint
uv run --no-sync pytest -q
npm run build:lib:prod
uv run --no-sync jupyter labextension build .
uv build
```

`make lint` runs Ruff correctness/security checks, strict Mypy, shell syntax checks, ESLint with type-aware rules, and TypeScript type checking. CI uses the same `lint-python` and `lint-frontend` targets.

## License

Original project code: Apache-2.0. Bundled frontend runtime code: MIT.
See `LICENSE`, `NOTICE`, and `THIRD_PARTY_LICENSES`.
