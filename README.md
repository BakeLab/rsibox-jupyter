# rsibox-jupyter

Manage RSIBox sandbox files and inspect remote resources from Jupyter.

## Features

- A JupyterLab 4 sidebar shows the sandbox you select, including its status, GPU, region, CPU and memory.
- `%rsibox_push` uploads a local file to a sandbox.
- `%rsibox_pull` downloads a sandbox file.
- `%rsibox_gpu` shows sandbox details and GPU status.
- Authentication and project selection reuse the official `rsibox` SDK, your saved `rsibox login` session, or `RSIBOX_API_KEY` and `RSIBOX_PROJECT`.

Notebook cells run in the kernel you select, normally your local Python kernel. Use the RSIBox CLI or website to create a sandbox before using the file and GPU commands.

## Install

Requires Python 3.11 or newer. In the environment used by Jupyter:

```bash
pip install --upgrade rsibox-jupyter 'jupyterlab>=4,<5'
jupyter server extension list
jupyter labextension list
jupyter lab
```

The wheel includes the JupyterLab sidebar; Node.js is not needed to install it.
The IPython magics also work in Notebook 7 and other IPython frontends.

Open the **RSIBox** sidebar, enter an existing **Sandbox ID**, and press **View**. **Refresh** updates that sandbox; **Clear** removes the selection. The sidebar starts empty and keeps your selection only until the page is reloaded.

The sidebar selection controls only the displayed status. In each notebook kernel, select the target separately with `--box SANDBOX_ID` or `RSIBOX_JUPYTER_BOX_ID`, as shown below.

## Files and GPU status

In a notebook using a local Python kernel, load the magics and set a sandbox ID:

```python
%load_ext rsibox_jupyter.magics
%env RSIBOX_JUPYTER_BOX_ID=SANDBOX_ID
%rsibox_push ./dataset.parquet /tmp/dataset.parquet
%rsibox_pull /tmp/dataset.parquet ./dataset-copy.parquet
%rsibox_gpu
```

Replace `SANDBOX_ID` with an existing sandbox ID and choose an existing local file for upload. Alternatively, pass `--box SANDBOX_ID` to each magic.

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

Release wheels require the built frontend. CI checks Python 3.11 and 3.14 and builds both the frontend and Python distributions.

## License

Original project code: Apache-2.0. Bundled frontend runtime code: MIT.
See `LICENSE`, `NOTICE`, and `THIRD_PARTY_LICENSES`.
