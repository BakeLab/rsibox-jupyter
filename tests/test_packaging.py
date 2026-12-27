"""Packaging, entry point, kernelspec, and Jupyter auto-discovery validation tests."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import rsibox_jupyter
from rsibox_jupyter.cli import load_jupyter_remote_script

ROOT = Path(__file__).resolve().parent.parent


def _extract_dep_name(spec: str) -> str:
    return re.split(r"[\s@<>=!~;]", spec.strip(), maxsplit=1)[0].lower()


def test_pyproject_metadata_python311_and_rsibox_sdk_dep() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]

    assert project["name"] == "rsibox-jupyter"
    assert project["version"] == rsibox_jupyter.__version__
    assert project["requires-python"] == ">=3.11"

    classifiers = set(project["classifiers"])
    expected_classifiers = {
        "Framework :: Jupyter",
        "Framework :: Jupyter :: JupyterLab",
        "Framework :: Jupyter :: JupyterLab :: 4",
        "Framework :: Jupyter :: JupyterLab :: Extensions",
        "Framework :: Jupyter :: JupyterLab :: Extensions :: Prebuilt",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
    }
    assert expected_classifiers.issubset(classifiers)

    dep_names = [_extract_dep_name(dep) for dep in project["dependencies"]]
    assert "rsibox" in dep_names
    assert "jupyter-client" in dep_names
    assert "jupyter-server" in dep_names
    assert "pyzmq" in dep_names
    assert "websockets" in dep_names

    assert all(" @ " not in dep for dep in project["dependencies"])
    assert "rsibox>=1.5.0,<2" in project["dependencies"]

    provisioners = project["entry-points"]["jupyter_client.kernel_provisioners"]
    assert (
        provisioners["rsibox-provisioner"] == "rsibox_jupyter.provisioner:RSIBoxKernelProvisioner"
    )

    shared_data = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["shared-data"]
    assert (
        shared_data["jupyter-config/server-config/rsibox_jupyter.json"]
        == "etc/jupyter/jupyter_server_config.d/rsibox_jupyter.json"
    )
    assert shared_data["kernelspecs/rsibox-gpu"] == "share/jupyter/kernels/rsibox-gpu"
    assert shared_data["kernelspecs/rsibox-cpu"] == "share/jupyter/kernels/rsibox-cpu"


def test_bundled_jupyter_remote_bootstrap_script() -> None:
    script = load_jupyter_remote_script()
    assert script.startswith("#!/bin/sh\n")
    assert "RSIBOX_JUPYTER_READY" in script
    assert "JUPYTER_TOKEN" in script
    assert "--ServerApp.ip=127.0.0.1" in script
    assert "--noproxy" in script
    assert "ProxyHandler" in script
    assert "jupyter-server>=2.14.0,<3" in script
    assert "mktemp" in script
    assert "port-${PORT}.meta" in script
    assert (ROOT / "rsibox_jupyter" / "py.typed").is_file()


def test_server_config_and_extension_hooks() -> None:
    server_cfg = json.loads(
        (ROOT / "jupyter-config/server-config/rsibox_jupyter.json").read_text(encoding="utf-8")
    )
    assert server_cfg["ServerApp"]["jpserver_extensions"]["rsibox_jupyter"] is True

    assert rsibox_jupyter._jupyter_server_extension_points() == [{"module": "rsibox_jupyter"}]
    assert rsibox_jupyter._jupyter_labextension_paths() == [
        {"src": "labextension", "dest": "@rsibox/jupyter"}
    ]
    assert callable(rsibox_jupyter._load_jupyter_server_extension)


def test_kernelspecs_valid() -> None:
    for spec_name, expect_gpu in (("rsibox-gpu", True), ("rsibox-cpu", False)):
        spec_path = ROOT / "kernelspecs" / spec_name / "kernel.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        assert spec["argv"] == [
            "python",
            "-m",
            "rsibox_jupyter.launcher",
            "-f",
            "{connection_file}",
        ]
        assert spec["language"] == "python"
        prov = spec["metadata"]["kernel_provisioner"]
        assert prov["provisioner_name"] == "rsibox-provisioner"
        if expect_gpu:
            assert "accelerator" in prov["config"]
        else:
            assert "accelerator" not in prov["config"]


def test_frontend_package_json_valid() -> None:
    pkg = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    assert pkg["name"] == "@rsibox/jupyter"
    assert pkg["license"] == "Apache-2.0 AND MIT"
    assert pkg["jupyterlab"]["extension"] is True
    assert pkg["jupyterlab"]["outputDir"] == "rsibox_jupyter/labextension"
    assert (ROOT / "src" / "index.ts").is_file()
