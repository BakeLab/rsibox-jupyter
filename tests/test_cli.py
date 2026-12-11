"""Unit tests for SDK-backed RSIBox client, guest Jupyter bootstrap, models, redaction, and magics."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import pytest
from rsibox import RsiboxAPIError, RunResult

from rsibox_jupyter.cli import (
    REDACTED,
    BoxInfo,
    JupyterConnectionInfo,
    OfferInfo,
    RSIBoxCLI,
    RSIBoxCLIError,
    load_jupyter_remote_script,
    normalize_allow_cidrs,
    offers_from_project_offers,
    parse_accelerator_spec,
    parse_file_mode,
    parse_jupyter_ready_output,
    parse_size_mib,
    redact_secrets,
    valid_tunnel_host,
)


class _MockSDKClient:
    """In-memory mock of ``rsibox.RsiboxClient`` for deterministic unit tests."""

    def __init__(self, *, project: str | None = None) -> None:
        self.project = project
        self.calls: list[tuple[str, Any]] = []
        self.sandboxes: dict[str, dict[str, Any]] = {}
        self.get_sandbox_sequence: list[dict[str, Any]] = []
        self.wait_result: dict[str, Any] | None = None
        self.create_result: dict[str, Any] | None = None
        self.run_result: RunResult | None = None
        self.package_set_result: RunResult | None = None
        self.projects: list[dict[str, Any]] = [
            {"id": "proj_1", "slug": "default", "name": "Default"},
        ]
        self.offers_by_project: dict[str, dict[str, Any]] = {}
        self.gpu_status_response: dict[str, Any] = {"observed_ms": 1700000000000, "devices": []}
        self.uploaded_files: dict[tuple[str, str], tuple[bytes, int | None]] = {}
        self.downloadable_files: dict[tuple[str, str], bytes] = {}
        self.raise_on: dict[str, Exception] = {}

    def _maybe_raise(self, op: str) -> None:
        if op in self.raise_on:
            raise self.raise_on[op]

    def list_sandboxes(
        self,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        state: Sequence[str] | None = None,
        runtime: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            (
                "list_sandboxes",
                {"limit": limit, "cursor": cursor, "state": state, "runtime": runtime},
            )
        )
        self._maybe_raise("list_sandboxes")
        return {"items": list(self.sandboxes.values()), "next_cursor": None}

    def get_sandbox(self, sandbox_id: str) -> dict[str, Any]:
        self.calls.append(("get_sandbox", sandbox_id))
        self._maybe_raise("get_sandbox")
        if self.get_sandbox_sequence:
            return self.get_sandbox_sequence.pop(0)
        return self.sandboxes[sandbox_id]

    def create_sandbox(
        self,
        spec: Mapping[str, Any] | None = None,
        *,
        name: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            (
                "create_sandbox",
                {"name": name, "spec": dict(spec or {}), "idempotency_key": idempotency_key},
            )
        )
        self._maybe_raise("create_sandbox")
        assert self.create_result is not None
        return self.create_result

    def wait_until_running(self, sandbox_id: str, *, timeout_s: float = 300.0) -> dict[str, Any]:
        self.calls.append(
            ("wait_until_running", {"sandbox_id": sandbox_id, "timeout_s": timeout_s})
        )
        self._maybe_raise("wait_until_running")
        assert self.wait_result is not None
        return self.wait_result

    def stop_sandbox(self, sandbox_id: str) -> dict[str, Any]:
        self.calls.append(("stop_sandbox", sandbox_id))
        self._maybe_raise("stop_sandbox")
        return {"sandbox_id": sandbox_id, "state": "terminated"}

    def get_sandbox_gpu_status(self, sandbox_id: str) -> dict[str, Any]:
        self.calls.append(("get_sandbox_gpu_status", sandbox_id))
        self._maybe_raise("get_sandbox_gpu_status")
        return self.gpu_status_response

    def list_projects(self) -> dict[str, Any]:
        self.calls.append(("list_projects", None))
        self._maybe_raise("list_projects")
        return {"items": self.projects}

    def get_project_offers(self, slug: str) -> dict[str, Any]:
        self.calls.append(("get_project_offers", slug))
        self._maybe_raise("get_project_offers")
        return self.offers_by_project[slug]

    def run(
        self,
        sandbox_id: str,
        cmd: Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        user: str | int | None = None,
        timeout_s: int | None = None,
        idempotency_key: str | None = None,
    ) -> RunResult:
        self.calls.append(
            (
                "run",
                {
                    "sandbox_id": sandbox_id,
                    "cmd": list(cmd),
                    "cwd": cwd,
                    "env": dict(env) if env is not None else None,
                    "user": user,
                    "timeout_s": timeout_s,
                    "idempotency_key": idempotency_key,
                },
            )
        )
        self._maybe_raise("run")
        assert self.run_result is not None
        return self.run_result

    def package_set(
        self,
        sandbox_id: str,
        preset: str,
        *,
        timeout_s: int = 1800,
    ) -> RunResult:
        self.calls.append(
            ("package_set", {"sandbox_id": sandbox_id, "preset": preset, "timeout_s": timeout_s})
        )
        self._maybe_raise("package_set")
        assert self.package_set_result is not None
        return self.package_set_result

    def upload_file(
        self,
        sandbox_id: str,
        path: str,
        source: BinaryIO,
        *,
        mode: int | None = None,
        size: int | None = None,
        sha256: str | None = None,
        filename: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        data = source.read()
        self.calls.append(
            (
                "upload_file",
                {
                    "sandbox_id": sandbox_id,
                    "path": path,
                    "mode": mode,
                    "size": size,
                    "sha256": sha256,
                    "filename": filename,
                },
            )
        )
        self._maybe_raise("upload_file")
        self.uploaded_files[(sandbox_id, path)] = (data, mode)
        return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def download_file(
        self,
        sandbox_id: str,
        path: str,
        sink: BinaryIO,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        self.calls.append(("download_file", {"sandbox_id": sandbox_id, "path": path}))
        self._maybe_raise("download_file")
        data = self.downloadable_files[(sandbox_id, path)]
        sink.write(data)
        return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _sample_running_sandbox(
    box_id: str = "sbx_01",
    *,
    state: str = "running",
    runtime: str = "sandbox-vm",
    network: str = "gateway",
    region: str | None = "us-west-2",
    ingress_ports: list[int] | None = None,
    tunnels: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "runtime": runtime,
        "cpu": {"vcpus": 4, "memory_mb": 16384},
        "disk_mb": 102400,
        "network": network,
        "accelerator": {"model": "H100", "count": 1, "class": "cuda"},
    }
    if ingress_ports is not None:
        spec["ingress"] = {"ports": ingress_ports, "allow_cidrs": ["0.0.0.0/0"]}
    out: dict[str, Any] = {
        "id": box_id,
        "name": "jupyter-gpu",
        "project_id": "proj_1",
        "state": state,
        "network": network,
        "allowed_hosts": [],
        "spec": spec,
    }
    if region is not None:
        out["region"] = region
    if tunnels is not None:
        out["tunnels"] = tunnels
    return out


def test_parsers_and_validators() -> None:
    assert parse_size_mib("4GiB") == 4096
    assert parse_size_mib("50GB") == 47684
    assert parse_size_mib("512MiB") == 512
    assert parse_size_mib(2048) == 2048
    with pytest.raises(ValueError, match="size"):
        parse_size_mib("0GiB")
    with pytest.raises(ValueError, match="unsupported size unit"):
        parse_size_mib("10PB")

    assert parse_accelerator_spec("H100:2") == {"model": "H100", "count": 2}
    assert parse_accelerator_spec("class=CUDA:1") == {"class": "cuda", "count": 1}
    assert parse_accelerator_spec("L40S") == {"model": "L40S", "count": 1}
    with pytest.raises(ValueError, match="unsupported accelerator class"):
        parse_accelerator_spec("class=tpu:1")
    with pytest.raises(ValueError, match="invalid accelerator count"):
        parse_accelerator_spec("H100:0")

    assert parse_file_mode("0644") == 0o644
    assert parse_file_mode("600") == 0o600
    assert parse_file_mode(0o755) == 0o755
    assert parse_file_mode(None) is None
    with pytest.raises(ValueError, match="octal"):
        parse_file_mode("999")

    assert normalize_allow_cidrs(None) == ["0.0.0.0/0"]
    assert normalize_allow_cidrs(["10.0.0.5/8", "10.0.0.0/8", "192.168.1.1/24"]) == [
        "10.0.0.0/8",
        "192.168.1.0/24",
    ]
    with pytest.raises(ValueError, match="IPv4 CIDR"):
        normalize_allow_cidrs(["not-a-cidr"])

    assert valid_tunnel_host("abc123.usw1.example.test") is True
    assert valid_tunnel_host("UPPER.example.test") is False
    assert valid_tunnel_host("singlelabel") is False
    assert valid_tunnel_host("trailing.dot.") is False

    token = "a" * 64
    assert parse_jupyter_ready_output(
        f'logs...\nRSIBOX_JUPYTER_READY {{"token":"{token}","reused":true}}\n'
    ) == (token, True)
    with pytest.raises(RSIBoxCLIError, match="did not report readiness"):
        parse_jupyter_ready_output("no marker here")
    with pytest.raises(RSIBoxCLIError, match="invalid jupyter authentication token"):
        parse_jupyter_ready_output('RSIBOX_JUPYTER_READY {"token":"short","reused":false}')


def test_parse_box_info_sdk_and_legacy_shapes() -> None:
    box_sdk = BoxInfo.from_dict(
        {
            "id": "sbx_01",
            "name": "gpu-dev",
            "state": "running",
            "project_id": "proj_1",
            "region": "us-east-1",
            "spec": {
                "runtime": "sandbox-vm",
                "cpu": {"vcpus": 8, "memory_mb": 32768},
                "disk_mb": 102400,
                "accelerator": {"model": "H100", "count": 2, "class": "cuda"},
            },
            "tunnels": [
                {"port": 8888, "host": "abc123.gw.example.test", "tls_port": 443},
            ],
        }
    )
    assert box_sdk.cores == 8
    assert box_sdk.memory_mb == 32768
    assert box_sdk.disk_mb == 102400
    assert box_sdk.region == "us-east-1"
    assert box_sdk.accelerator is not None
    assert box_sdk.accelerator.label() == "H100 x2"
    assert box_sdk.to_dict()["region"] == "us-east-1"

    box_legacy = BoxInfo.from_dict(
        {
            "id": "sbx_02",
            "name": "cpu-dev",
            "state": "running",
            "spec": {"cores": 2, "memory_mb": 4096},
        }
    )
    assert box_legacy.cores == 2
    assert box_legacy.memory_mb == 4096
    assert box_legacy.region is None
    assert "region" not in box_legacy.to_dict()
    assert box_legacy.tunnels == ()


def test_parse_offer_info_and_project_offers() -> None:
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

    sdk_offers = offers_from_project_offers(
        {
            "project": "ml-team",
            "gpus": {
                "models": ["H100", "L40S"],
                "classes": ["cuda"],
                "offered": ["H100", "L40S", "class=cuda"],
                "per_gpu_limits": [{"vcpus": 16, "memory_mb": 65536, "disk_mb": 102400}],
            },
            "limits": {"max_sandboxes": 10, "max_vcpus": 64, "max_memory_mb": 262144},
        }
    )
    assert len(sdk_offers) == 2
    assert sdk_offers[0].gpu_model == "H100"
    assert sdk_offers[0].accelerator == "H100:1"
    assert sdk_offers[0].cores == 16
    assert sdk_offers[0].memory_mb == 65536
    assert sdk_offers[1].gpu_model == "L40S"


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


def test_start_jupyter_create_flow_via_sdk() -> None:
    token = "0123456789abcdef" * 4
    sdk = _MockSDKClient(project="ml-team")
    sdk.create_result = _sample_running_sandbox(
        "sbx_created",
        state="creating",
        ingress_ports=[8888],
        tunnels=[],
    )
    sdk.wait_result = _sample_running_sandbox(
        "sbx_created",
        state="running",
        region="us-central-1",
        ingress_ports=[8888],
        tunnels=[{"port": 8888, "host": "demo123.gw.example.test", "tls_port": 443}],
    )
    sdk.run_result = RunResult(
        exec_id="exec_1",
        run_id="run_1",
        state="succeeded",
        exit_code=0,
        oom_killed=False,
        stdout=f'RSIBOX_JUPYTER_READY {{"token":"{token}","reused":false}}\n',
        stderr="",
    )

    cli = RSIBoxCLI(client=sdk)  # type: ignore[arg-type]
    conn = cli.start_jupyter(
        accelerator="H100:1",
        cores=8,
        memory="32GiB",
        disk="100GiB",
        life="12h",
        name="train-box",
        allow_cidrs=["10.0.0.5/8"],
        idempotency_key="idem-1",
        port=8888,
        workspace="/root/work",
        no_install=True,
    )

    assert conn.box_id == "sbx_created"
    assert conn.url == "https://demo123.gw.example.test"
    assert conn.ws_url == "wss://demo123.gw.example.test"
    assert conn.token == token
    assert conn.tunnel_host == "demo123.gw.example.test"
    assert conn.port == 8888
    assert conn.region == "us-central-1"
    assert conn.workspace == "/root/work"
    assert conn.created is True
    assert conn.reused is False

    create_call = next(payload for name, payload in sdk.calls if name == "create_sandbox")
    assert create_call["name"] == "train-box"
    assert create_call["idempotency_key"] == "idem-1"
    assert create_call["spec"] == {
        "runtime": "sandbox-vm",
        "network": "gateway",
        "cpu": {"vcpus": 8, "memory_mb": 32768},
        "disk_mb": 102400,
        "life": "12h",
        "ingress": {"ports": [8888], "allow_cidrs": ["10.0.0.0/8"]},
        "accelerator": {"model": "H100", "count": 1},
    }

    run_call = next(payload for name, payload in sdk.calls if name == "run")
    assert run_call["sandbox_id"] == "sbx_created"
    assert run_call["user"] == "root"
    assert run_call["cwd"] == "/"
    assert run_call["env"] == {"HOME": "/root", "NO_COLOR": "1"}
    assert run_call["cmd"][0:2] == ["sh", "-c"]
    assert run_call["cmd"][2] == load_jupyter_remote_script()
    assert run_call["cmd"][3:] == ["rsibox-jupyter", "8888", "/root/work", "no-install"]


def test_start_jupyter_attach_reuses_token_and_custom_tls_port() -> None:
    token = "fedcba9876543210" * 4
    sdk = _MockSDKClient()
    sdk.sandboxes["sbx_existing"] = _sample_running_sandbox(
        "sbx_existing",
        state="running",
        region="sg",
        ingress_ports=[9999],
        tunnels=[{"port": 9999, "host": "reuse99.gw.example.test", "tls_port": 8443}],
    )
    sdk.run_result = RunResult(
        exec_id="exec_2",
        run_id="run_2",
        state="done",
        exit_code=0,
        oom_killed=False,
        stdout=f'RSIBOX_JUPYTER_READY {{"token":"{token}","reused":true}}\n',
        stderr="",
    )

    cli = RSIBoxCLI(client=sdk)  # type: ignore[arg-type]
    conn = cli.start_jupyter("sbx_existing", port=9999)

    assert conn.box_id == "sbx_existing"
    assert conn.url == "https://reuse99.gw.example.test:8443"
    assert conn.ws_url == "wss://reuse99.gw.example.test:8443"
    assert conn.token == token
    assert conn.region == "sg"
    assert conn.created is False
    assert conn.reused is True
    assert not any(name == "create_sandbox" for name, _ in sdk.calls)


def test_start_jupyter_polls_for_delayed_tunnel() -> None:
    token = "a1b2c3d4" * 8
    sdk = _MockSDKClient()
    sdk.get_sandbox_sequence = [
        _sample_running_sandbox("sbx_poll", ingress_ports=[8888], tunnels=[]),
        _sample_running_sandbox("sbx_poll", ingress_ports=[8888], tunnels=[]),
        _sample_running_sandbox(
            "sbx_poll",
            ingress_ports=[8888],
            tunnels=[{"port": 8888, "host": "delayed.gw.example.test", "tls_port": 443}],
        ),
    ]
    sdk.run_result = RunResult(
        exec_id="exec_poll",
        run_id="run_poll",
        state="succeeded",
        exit_code=0,
        oom_killed=False,
        stdout=f'RSIBOX_JUPYTER_READY {{"token":"{token}","reused":false}}\n',
        stderr="",
    )

    cli = RSIBoxCLI(
        client=sdk,  # type: ignore[arg-type]
        tunnel_wait_max_s=1.0,
        tunnel_poll_delay_s=0.005,
    )
    conn = cli.start_jupyter("sbx_poll")
    assert conn.tunnel_host == "delayed.gw.example.test"
    assert sum(1 for name, _ in sdk.calls if name == "get_sandbox") == 3


def test_start_jupyter_missing_tunnel_port_and_error_cases() -> None:
    sdk = _MockSDKClient()
    cli = RSIBoxCLI(
        client=sdk,  # type: ignore[arg-type]
        tunnel_wait_max_s=0.02,
        tunnel_poll_delay_s=0.005,
    )

    # 1. Missing ingress port on attached box
    sdk.sandboxes["sbx_no_ingress"] = _sample_running_sandbox(
        "sbx_no_ingress", ingress_ports=[8080], tunnels=[]
    )
    with pytest.raises(RSIBoxCLIError, match="does not expose ingress port 8888"):
        cli.start_jupyter("sbx_no_ingress")

    # 2. Tunnel configured on ingress port but never becomes ready
    sdk.sandboxes["sbx_no_tunnel"] = _sample_running_sandbox(
        "sbx_no_tunnel", ingress_ports=[8888], tunnels=[]
    )
    with pytest.raises(RSIBoxCLIError, match="tunnel hostname is not available yet"):
        cli.start_jupyter("sbx_no_tunnel")

    # 3. Non-running / non-gateway / non-sandbox-vm box
    sdk.sandboxes["sbx_stopped"] = _sample_running_sandbox("sbx_stopped", state="terminated")
    with pytest.raises(RSIBoxCLIError, match="requires a running Box"):
        cli.start_jupyter("sbx_stopped")

    sdk.sandboxes["sbx_nonet"] = _sample_running_sandbox("sbx_nonet", network="none")
    with pytest.raises(RSIBoxCLIError, match="gateway networking"):
        cli.start_jupyter("sbx_nonet")

    # 4. macOS MPS accelerator rejected on create
    with pytest.raises(ValueError, match="class=mps"):
        cli.start_jupyter(accelerator="class=mps:1")

    # 5. Bootstrap non-zero exit redacts token from error output
    secret = "deadbeef" * 8
    sdk.sandboxes["sbx_fail"] = _sample_running_sandbox(
        "sbx_fail",
        ingress_ports=[8888],
        tunnels=[{"port": 8888, "host": "fail.gw.example.test", "tls_port": 443}],
    )
    sdk.run_result = RunResult(
        exec_id="exec_fail",
        run_id="run_fail",
        state="failed",
        exit_code=1,
        oom_killed=False,
        stdout="",
        stderr=f"JUPYTER_TOKEN={secret} failed to bind port",
    )
    with pytest.raises(RSIBoxCLIError) as exc_info:
        cli.start_jupyter("sbx_fail")
    assert exc_info.value.returncode == 1
    assert secret not in str(exc_info.value)
    assert REDACTED in str(exc_info.value)


@pytest.mark.asyncio
async def test_sdk_box_project_file_exec_and_package_set_operations(tmp_path: Path) -> None:
    sdk = _MockSDKClient()
    sdk.sandboxes["sbx_1"] = _sample_running_sandbox("sbx_1", region="us-central-1")
    sdk.offers_by_project["default"] = {
        "project": "default",
        "gpus": {
            "models": ["H100"],
            "classes": ["cuda"],
            "offered": ["H100", "class=cuda"],
            "per_gpu_limits": [{"vcpus": 16, "memory_mb": 65536, "disk_mb": 102400}],
        },
        "limits": {"max_sandboxes": 5, "max_vcpus": 32, "max_memory_mb": 131072},
    }
    sdk.gpu_status_response = {
        "observed_ms": 1700000000000,
        "devices": [
            {
                "model": "H100",
                "utilization_ratio": 0.42,
                "memory_used_bytes": 10 * 1024 * 1024 * 1024,
                "memory_total_bytes": 80 * 1024 * 1024 * 1024,
            }
        ],
    }
    sdk.run_result = RunResult(
        exec_id="exec_ok",
        run_id="run_ok",
        state="succeeded",
        exit_code=0,
        oom_killed=False,
        stdout="hello\n",
        stderr="",
    )
    sdk.package_set_result = RunResult(
        exec_id="exec_pkg",
        run_id="run_pkg",
        state="succeeded",
        exit_code=0,
        oom_killed=False,
        stdout="installed\n",
        stderr="",
    )

    cli = RSIBoxCLI(client=sdk)  # type: ignore[arg-type]

    # list_boxes / get_box / stop_box (sync + async)
    boxes = await cli.alist_boxes(states=["running"], limit=10)
    assert len(boxes) == 1
    assert boxes[0].id == "sbx_1"
    assert boxes[0].cores == 4
    assert boxes[0].memory_mb == 16384

    got = await cli.aget_box("sbx_1")
    assert got.id == "sbx_1"

    await cli.astop_box("sbx_1")
    assert ("stop_sandbox", "sbx_1") in sdk.calls

    # projects & offers
    projects = await cli.alist_projects()
    assert projects[0]["slug"] == "default"
    offers = await cli.alist_offers()
    assert len(offers) == 1
    assert offers[0].gpu_model == "H100"

    # gpu_status
    gpu_text = await cli.agpu_status("sbx_1")
    assert "H100" in gpu_text
    assert "42%" in gpu_text

    # exec & package_set
    exec_res = await cli.aexec("sbx_1", ["echo", "hello"])
    assert exec_res.stdout == "hello\n"
    pkg_res = await cli.apackage_set("sbx_1", "ml")
    assert pkg_res.stdout == "installed\n"

    # upload & download
    src_file = tmp_path / "payload.bin"
    payload = b"hello-rsibox-sdk-1.4.0"
    src_file.write_bytes(payload)

    upload_msg = await cli.aupload(
        "sbx_1", str(src_file), "/root/workspace/payload.bin", mode="0640"
    )
    assert "Uploaded" in upload_msg
    assert sdk.uploaded_files[("sbx_1", "/root/workspace/payload.bin")] == (payload, 0o640)

    sdk.downloadable_files[("sbx_1", "/root/workspace/out.bin")] = b"downloaded-bytes"
    dest_file = tmp_path / "nested" / "out.bin"
    download_msg = await cli.adownload("sbx_1", "/root/workspace/out.bin", str(dest_file))
    assert "Downloaded" in download_msg
    assert dest_file.read_bytes() == b"downloaded-bytes"

    # API error wrapping & secret redaction
    secret = "sk_live_secret_token_value_1234"
    sdk.raise_on["stop_sandbox"] = RsiboxAPIError(
        code="unauthorized",
        detail=f"Authorization: Bearer {secret} rejected",
        status=401,
    )
    with pytest.raises(RSIBoxCLIError) as exc_info:
        await cli.astop_box("sbx_1")
    assert exc_info.value.status == 401
    assert exc_info.value.code == "unauthorized"
    assert secret not in str(exc_info.value)
    assert REDACTED in str(exc_info.value)


def test_ipython_magics_backed_by_sdk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("IPython")
    from rsibox_jupyter.magics import RSIBoxMagics, load_ipython_extension

    sdk = _MockSDKClient()
    sdk.sandboxes["sbx_magic"] = _sample_running_sandbox("sbx_magic", region="us-west-1")
    sdk.gpu_status_response = {
        "observed_ms": 1700000000000,
        "devices": [
            {
                "model": "H100",
                "utilization_ratio": 0.75,
                "memory_used_bytes": 20 * 1024 * 1024 * 1024,
                "memory_total_bytes": 80 * 1024 * 1024 * 1024,
            }
        ],
    }
    sdk.downloadable_files[("sbx_magic", "/root/workspace/out.bin")] = b"ckpt"

    local_src = tmp_path / "local.txt"
    local_src.write_text("hello", encoding="utf-8")
    local_dst = tmp_path / "out.bin"

    monkeypatch.setenv("RSIBOX_JUPYTER_BOX_ID", "sbx_magic")
    cli = RSIBoxCLI(client=sdk)  # type: ignore[arg-type]
    magics = RSIBoxMagics(cli=cli)

    push_out = magics.rsibox_push(f"{local_src} /root/workspace/remote.txt --mode 0600")
    assert "Uploaded" in push_out
    assert sdk.uploaded_files[("sbx_magic", "/root/workspace/remote.txt")] == (b"hello", 0o600)

    pull_out = magics.rsibox_pull(f"/root/workspace/out.bin {local_dst}")
    assert "Downloaded" in pull_out
    assert local_dst.read_bytes() == b"ckpt"

    gpu = magics.rsibox_gpu("")
    assert gpu["box"]["id"] == "sbx_magic"
    assert "H100" in gpu["gpu_status"]

    registered: list[Any] = []

    class DummyIPython:
        def register_magics(self, instance: Any) -> None:
            registered.append(instance)

    load_ipython_extension(DummyIPython())
    assert len(registered) == 1
    assert isinstance(registered[0], RSIBoxMagics)


@pytest.mark.parametrize("line", ["", "--unknown", "'unfinished"])
def test_magic_argument_errors_are_ipython_usage_errors(line: str) -> None:
    pytest.importorskip("IPython")
    from IPython.core.error import UsageError

    from rsibox_jupyter.magics import RSIBoxMagics

    magic = RSIBoxMagics(cli=RSIBoxCLI(client=_MockSDKClient()))  # type: ignore[arg-type]
    with pytest.raises(UsageError):
        magic.rsibox_push(line)


def test_failed_download_preserves_destination_and_removes_partial(tmp_path: Path) -> None:
    class InterruptedSDK(_MockSDKClient):
        def download_file(
            self, sandbox_id: str, path: str, sink: BinaryIO, *, timeout_s: float | None = None
        ) -> dict[str, Any]:
            sink.write(b"partial")
            raise KeyboardInterrupt

    dest = tmp_path / "data.bin"
    dest.write_bytes(b"original")
    cli = RSIBoxCLI(client=InterruptedSDK())  # type: ignore[arg-type]
    with pytest.raises(KeyboardInterrupt):
        cli.download_file("sbx_1", "/data.bin", dest)
    assert dest.read_bytes() == b"original"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data.bin"]
