# rsibox-jupyter

Official Jupyter extension for [RSIBox](https://rsibox.ai) cloud CPU and GPU sandboxes.

Run notebooks in local JupyterLab 4, Notebook 7+, `jupyter console`, `nbconvert`, or `papermill` directly on remote RSIBox GPU sandboxes with authenticated, end-to-end encrypted connections and no public endpoints or VPN required.

## Features

- **Ready after install**: Installing `rsibox-jupyter` automatically registers:
  - `RSIBox GPU (Python 3)` and `RSIBox CPU (Python 3)` kernels
  - A JupyterLab 4 **RSIBox** sidebar to list, create, and attach sandboxes to notebooks
- **Resilient remote sessions**: Automatically reconnects across temporary network drops or laptop sleep while preserving your remote kernel and GPU memory.
- **Shared RSIBox authentication**: Reuses your existing `rsibox login` / `rsibox project use` session or `RSIBOX_API_KEY`, `RSIBOX_PROJECT`, and `RSIBOX_API_URL`, and works with both `gateway` and `none` sandbox networking.
- **Safe sandbox lifecycle**: Shutting down a kernel stops only the remote kernel and leaves your sandbox and files intact unless `auto_stop_on_shutdown=True` is configured.
- **IPython magics**: `%rsibox_push`, `%rsibox_pull`, and `%rsibox_gpu` for file transfers and GPU inspection from notebooks.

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
Remote kernels and IPython magics also work in Notebook 7+, `jupyter console`, `nbconvert`, and `papermill`.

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

### Environment options

- **`RSIBOX_JUPYTER_PYTHON`**: Absolute path to a Python interpreter inside the sandbox (for example `/root/.venv/bin/python` or a conda environment) to use for notebook execution.
- **`RSIBOX_JUPYTER_NETWORK`**: Network mode when creating a new sandbox (`gateway` by default, or `none` for offline sandboxes with preinstalled Jupyter packages and `no_install=True`).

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
