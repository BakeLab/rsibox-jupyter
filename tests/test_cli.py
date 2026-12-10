"""Unit tests for RSIBox CLI wrapper, typed models, token redaction, and IPython magics."""

from __future__ import annotations

import json
import subprocess
from typing import Any

import pytest

from rsibox_jupyter.cli import (
    REDACTED,
    BoxInfo,
    JupyterConnectionInfo,
    OfferInfo,
    RSIBoxCLI,
    RSIBoxCLIError,
    redact_secrets,
)
from rsibox_jupyter.magics import RSIBoxMagics, load_ipython_extension


def test_argv_building_all_subcommands() -> None:
    cli = RSIBoxCLI(executable="/usr/local/bin/rsibox", project="ml-team")

    assert cli.build_list_boxes_argv(states=["running", "starting"], limit=20) == [
        "/usr/local/bin/rsibox",
        "--project",
        "ml-team",
        "box",
        "ls",
        "--json",
        "--limit",
        "20",
        "--state",
        "running",
        "--state",
        "starting",
    ]
    assert cli.build_get_box_argv("sbx_123") == [
        "/usr/local/bin/rsibox",
        "--project",
        "ml-team",
        "box",
        "get",
        "sbx_123",
        "--json",
    ]
    assert cli.build_stop_box_argv("sbx_123") == [
        "/usr/local/bin/rsibox",
        "--project",
        "ml-team",
        "box",
        "stop",
        "sbx_123",
    ]
    assert cli.build_upload_argv("sbx_123", "./a.py", "/root/workspace/a.py", mode="0644") == [
        "/usr/local/bin/rsibox",
        "--project",
        "ml-team",
        "box",
        "upload",
        "sbx_123",
        "./a.py",
        "/root/workspace/a.py",
        "--mode",
        "0644",
    ]
    assert cli.build_download_argv("sbx_123", "/root/workspace/out.pt", "./out.pt") == [
        "/usr/local/bin/rsibox",
        "--project",
        "ml-team",
        "box",
        "download",
        "sbx_123",
        "/root/workspace/out.pt",
        "./out.pt",
    ]
    assert cli.build_list_offers_argv() == [
        "/usr/local/bin/rsibox",
        "--project",
        "ml-team",
        "project",
        "offers",
        "--json",
    ]


def test_start_jupyter_argv_create_vs_attach() -> None:
    cli = RSIBoxCLI()

    create_argv = cli.build_start_jupyter_argv(
        accelerator="H100:1",
        cores=8,
        memory="32GiB",
        disk="100GiB",
        life="12h",
        name="train-box",
        region="us-west-1",
        allow_cidrs=["10.0.0.0/8"],
        idempotency_key="idem-1",
        port=8888,
        workspace="/root/workspace",
        no_install=True,
    )
    assert create_argv == [
        "rsibox",
        "jupyter",
        "--name",
        "train-box",
        "--accelerator",
        "H100:1",
        "--cores",
        "8",
        "--memory",
        "32GiB",
        "--disk",
        "100GiB",
        "--life",
        "12h",
        "--region",
        "us-west-1",
        "--allow-cidr",
        "10.0.0.0/8",
        "--idempotency-key",
        "idem-1",
        "--port",
        "8888",
        "--workspace",
        "/root/workspace",
        "--no-install",
        "--json",
        "--no-browser",
    ]

    # When attaching to an existing BOX_ID, create-only flags MUST be omitted.
    attach_argv = cli.build_start_jupyter_argv(
        "sbx_existing",
        accelerator="H100:1",
        cores=8,
        region="us-west-1",
        port=8888,
        workspace="/root/workspace",
    )
    assert attach_argv == [
        "rsibox",
        "jupyter",
        "sbx_existing",
        "--port",
        "8888",
        "--workspace",
        "/root/workspace",
        "--json",
        "--no-browser",
    ]


def test_parse_box_info_optional_region_and_tunnels() -> None:
    box_with_region = BoxInfo.from_dict(
        {
            "id": "sbx_01",
            "name": "gpu-dev",
            "state": "running",
            "project_id": "proj_1",
            "region": "us-east-1",
            "node_id": "node-a",
            "spec": {
                "cores": 8,
                "memory_mb": 32768,
                "disk_mb": 102400,
                "accelerator": {"model": "H100", "count": 2, "class": "cuda"},
            },
            "tunnels": [
                {"port": 8888, "host": "abc123.gw.example.test", "tls_port": 443},
            ],
        }
    )
    assert box_with_region.region == "us-east-1"
    assert box_with_region.accelerator is not None
    assert box_with_region.accelerator.label() == "H100 x2"
    assert len(box_with_region.tunnels) == 1
    assert box_with_region.tunnels[0].port == 8888
    assert box_with_region.tunnels[0].host == "abc123.gw.example.test"
    assert box_with_region.to_dict()["region"] == "us-east-1"

    box_without_region = BoxInfo.from_dict(
        {
            "id": "sbx_02",
            "name": "cpu-dev",
            "state": "running",
            "spec": {"cores": 2, "memory_mb": 4096},
        }
    )
    assert box_without_region.region is None
    assert "region" not in box_without_region.to_dict()
    assert box_without_region.tunnels == ()


def test_parse_offer_info() -> None:
    offer = OfferInfo.from_dict(
        {
            "id": "h100-1x",
            "name": "1x H100",
            "gpu_model": "H100",
            "gpu_count": 1,
            "cores": 16,
            "memory_mb": 65536,
            "region": "eu-west-1",
            "available": True,
        }
    )
    assert offer.accelerator == "H100:1"
    assert offer.region == "eu-west-1"
    assert offer.to_dict()["gpu_model"] == "H100"


def test_token_redaction_everywhere() -> None:
    secret = "deadbeef0123456789abcdef0123456789abcdef0123456789abcdef01234567"
    conn = JupyterConnectionInfo.from_dict(
        {
            "box_id": "sbx_tok",
            "url": "https://xyz.tunnel.example.test",
            "ws_url": "wss://xyz.tunnel.example.test",
            "token": secret,
            "tunnel_host": "xyz.tunnel.example.test",
            "port": 8888,
            "region": "us-west-2",
            "workspace": "/root/workspace",
            "created": True,
        }
    )

    assert secret not in repr(conn)
    assert REDACTED in repr(conn)
    assert "token" not in conn.to_public_dict()
    assert conn.auth_headers() == {"Authorization": f"token {secret}"}

    raw_err = (
        f"Authorization: token {secret} failed for https://host/?token={secret} "
        f'body={{"token": "{secret}"}}'
    )
    redacted = redact_secrets(raw_err, (secret,))
    assert secret not in redacted
    assert REDACTED in redacted

    cli_err = RSIBoxCLIError(raw_err, stderr=f"JUPYTER_TOKEN={secret}", secrets=(secret,))
    assert secret not in str(cli_err)
    assert secret not in cli_err.stderr


def test_cli_sync_and_async_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "a" * 64
    responses = {
        ("rsibox", "box", "ls", "--json"): json.dumps(
            {
                "items": [
                    {
                        "id": "sbx_1",
                        "name": "demo",
                        "state": "running",
                        "region": "us-central-1",
                    }
                ]
            }
        ),
        (
            "rsibox",
            "jupyter",
            "--accelerator",
            "class=cuda:1",
            "--json",
            "--no-browser",
        ): json.dumps(
            {
                "box_id": "sbx_1",
                "url": "https://demo.tunnel.test",
                "ws_url": "wss://demo.tunnel.test",
                "token": secret,
                "tunnel_host": "demo.tunnel.test",
                "port": 8888,
                "region": "us-central-1",
                "workspace": "/root/workspace",
                "created": True,
            }
        ),
    }

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        key = tuple(argv)
        if key in responses:
            return subprocess.CompletedProcess(argv, 0, stdout=responses[key], stderr="")
        return subprocess.CompletedProcess(
            argv, 1, stdout="", stderr=f"Authorization: token {secret} rejected"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    cli = RSIBoxCLI()

    boxes = cli.list_boxes()
    assert len(boxes) == 1
    assert boxes[0].id == "sbx_1"
    assert boxes[0].region == "us-central-1"

    conn = cli.start_jupyter(accelerator="class=cuda:1")
    assert conn.box_id == "sbx_1"
    assert conn.token == secret
    assert secret not in repr(conn)

    with pytest.raises(RSIBoxCLIError) as exc_info:
        cli.stop_box("sbx_bad")
    assert secret not in str(exc_info.value)
    assert REDACTED in str(exc_info.value)


def test_ipython_magics(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, tuple[Any, ...]]] = []

    class FakeCLI(RSIBoxCLI):
        def upload(
            self, box_id: str, source: str, destination: str, *, mode: str | None = None
        ) -> str:
            calls.append(("upload", (box_id, source, destination, mode)))
            return "uploaded"

        def download(self, box_id: str, source: str, destination: str | None = None) -> str:
            calls.append(("download", (box_id, source, destination)))
            return "downloaded"

        def get_box(self, box_id: str) -> BoxInfo:
            calls.append(("get_box", (box_id,)))
            return BoxInfo(id=box_id, name="gpu-box", state="running", region="us-west-1")

        def gpu_status(self, box_id: str) -> str:
            calls.append(("gpu_status", (box_id,)))
            return "GPU 0: H100 80GB"

    monkeypatch.setenv("RSIBOX_JUPYTER_BOX_ID", "sbx_magic")
    magics = RSIBoxMagics(cli=FakeCLI())

    assert magics.rsibox_push("./local.txt /root/workspace/remote.txt --mode 0600") == "uploaded"
    assert magics.rsibox_pull("/root/workspace/out.bin ./out.bin") == "downloaded"
    gpu = magics.rsibox_gpu("")
    assert gpu["box"]["id"] == "sbx_magic"
    assert gpu["gpu_status"] == "GPU 0: H100 80GB"

    registered: list[Any] = []

    class DummyIPython:
        def register_magics(self, instance: Any) -> None:
            registered.append(instance)

    load_ipython_extension(DummyIPython())
    assert len(registered) == 1
    assert isinstance(registered[0], RSIBoxMagics)
