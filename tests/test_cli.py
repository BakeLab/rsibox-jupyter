"""Unit tests for SDK-backed RSIBox client, guest Jupyter bootstrap, models, redaction, and magics."""

from __future__ import annotations

import asyncio
import hashlib
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import httpx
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
    offers_from_project_offers,
    parse_accelerator_spec,
    parse_file_mode,
    parse_jupyter_ready_output,
    parse_size_mib,
    redact_secrets,
    validate_jupyter_network,
    validate_jupyter_python_path,
)


class _Forward:
    url = "http://127.0.0.1:49100"
    closed = False

    def __enter__(self) -> _Forward:
        return self

    def close(self) -> None:
        self.closed = True


class _MockSDKClient:
    """In-memory mock of ``rsibox.RsiboxClient`` for deterministic unit tests."""

    def __init__(self, *, project: str | None = None) -> None:
        self.project = project
        self.forward = _Forward()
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
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def connect_sandbox_port(self, sandbox_id: str, port: int) -> _Forward:
        self.calls.append(("connect_sandbox_port", (sandbox_id, port)))
        self._maybe_raise("connect_sandbox_port")
        return self.forward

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

    token = "a" * 64
    assert parse_jupyter_ready_output(
        f'logs...\nRSIBOX_JUPYTER_READY {{"token":"{token}","reused":true}}\n'
    ) == (token, True)
    with pytest.raises(RSIBoxCLIError, match="did not report readiness"):
        parse_jupyter_ready_output("no marker here")
    with pytest.raises(RSIBoxCLIError, match="invalid jupyter authentication token"):
        parse_jupyter_ready_output('RSIBOX_JUPYTER_READY {"token":"short","reused":false}')

    assert validate_jupyter_python_path(None) is None
    assert validate_jupyter_python_path("  ") is None
    assert validate_jupyter_python_path("/root/.venv/bin/python") == "/root/.venv/bin/python"
    with pytest.raises(ValueError, match="absolute POSIX path"):
        validate_jupyter_python_path("python3")

    assert validate_jupyter_network(None) == "gateway"
    assert validate_jupyter_network("NONE") == "none"
    with pytest.raises(ValueError, match="unsupported network mode"):
        validate_jupyter_network("public")


def test_parse_box_info_sdk_shape() -> None:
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



def test_parse_offer_info_and_project_offers() -> None:
    offer = OfferInfo(id="h100-1x", name="1x H100", gpu_model="H100", gpu_count=1, accelerator="H100:1", cores=8, memory_mb=32768, region="eu-west-1")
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
    conn = JupyterConnectionInfo(box_id="sbx_jupyter", url="http://127.0.0.1:49100", ws_url="ws://127.0.0.1:49100", token=secret)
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
    )
    sdk.wait_result = _sample_running_sandbox(
        "sbx_created",
        state="running",
        region="us-central-1",
    )
    sdk.run_result = RunResult(
        exec_id="exec_1",
        run_id="run_1",
        state="done",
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
        idempotency_key="idem-1",
        port=8888,
        workspace="/root/work",
        no_install=True,
    )

    assert conn.box_id == "sbx_created"
    assert conn.url == "http://127.0.0.1:49100"
    assert conn.ws_url == "ws://127.0.0.1:49100"
    assert conn.token == token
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


def test_start_jupyter_attach_reuses_token_and_custom_guest_port() -> None:
    token = "fedcba9876543210" * 4
    sdk = _MockSDKClient()
    sdk.sandboxes["sbx_existing"] = _sample_running_sandbox(
        "sbx_existing",
        state="running",
        region="sg",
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
    assert conn.url == "http://127.0.0.1:49100"
    assert conn.ws_url == "ws://127.0.0.1:49100"
    assert conn.token == token
    assert conn.region == "sg"
    assert conn.created is False
    assert conn.reused is True
    assert not any(name == "create_sandbox" for name, _ in sdk.calls)
    assert ("connect_sandbox_port", ("sbx_existing", 9999)) in sdk.calls
    conn.close()
    assert sdk.forward.closed


def test_start_jupyter_custom_python_and_network_none() -> None:
    token = "0123456789abcdef" * 4
    sdk = _MockSDKClient(project="ml-team")
    sdk.create_result = _sample_running_sandbox("sbx_airgap", state="running", network="none")
    sdk.run_result = RunResult(
        exec_id="exec_py",
        run_id="run_py",
        state="done",
        exit_code=0,
        oom_killed=False,
        stdout=f'RSIBOX_JUPYTER_READY {{"token":"{token}","reused":false}}\n',
        stderr="",
    )

    cli = RSIBoxCLI(client=sdk)  # type: ignore[arg-type]
    conn = cli.start_jupyter(
        network="none",
        python_path="/root/.venv/bin/python",
        no_install=True,
    )

    assert conn.python_path == "/root/.venv/bin/python"
    assert conn.to_public_dict()["python_path"] == "/root/.venv/bin/python"
    create_call = next(payload for name, payload in sdk.calls if name == "create_sandbox")
    assert create_call["spec"]["network"] == "none"
    run_call = next(payload for name, payload in sdk.calls if name == "run")
    assert run_call["cmd"][3:] == [
        "rsibox-jupyter",
        "8888",
        "/root/workspace",
        "no-install",
        "/root/.venv/bin/python",
    ]


@pytest.mark.asyncio
async def test_cancelled_bootstrap_closes_late_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()

    class Forward(_Forward):
        def close(self) -> None:
            super().close()
            closed.set()

    conn = JupyterConnectionInfo(
        box_id="sb_cancelled", url="http://127.0.0.1:49100", ws_url="ws://127.0.0.1:49100",
        token="test-token", _forward=Forward(),  # type: ignore[arg-type]
    )

    def start(*args: object, **kwargs: object) -> JupyterConnectionInfo:
        entered.set()
        assert release.wait(5)
        return conn

    cli = RSIBoxCLI()
    monkeypatch.setattr(cli, "start_jupyter", start)
    task = asyncio.create_task(cli.astart_jupyter("sb_cancelled"))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert await asyncio.to_thread(closed.wait, 5)


def test_start_jupyter_error_cases() -> None:
    sdk = _MockSDKClient()
    cli = RSIBoxCLI(client=sdk)  # type: ignore[arg-type]

    sdk.sandboxes["sbx_stopped"] = _sample_running_sandbox("sbx_stopped", state="terminated")
    with pytest.raises(RSIBoxCLIError, match="requires a running Box"):
        cli.start_jupyter("sbx_stopped")

    # 4. macOS MPS accelerator rejected on create
    with pytest.raises(ValueError, match="class=mps"):
        cli.start_jupyter(accelerator="class=mps:1")

    # 5. Bootstrap non-zero exit redacts token from error output
    secret = "deadbeef" * 8
    sdk.sandboxes["sbx_fail"] = _sample_running_sandbox(
        "sbx_fail",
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
    assert "sbx_fail" in str(exc_info.value)
    assert secret not in str(exc_info.value)
    assert REDACTED in str(exc_info.value)

    # 6. httpx.HTTPError is wrapped cleanly in RSIBoxCLIError
    sdk.raise_on["list_sandboxes"] = httpx.ConnectError("network down")
    with pytest.raises(RSIBoxCLIError, match="network down"):
        cli.list_boxes()


def test_start_jupyter_waits_for_starting_state_handles_https_and_closes_forward_on_error() -> None:
    token = "0123456789abcdef" * 4
    sdk = _MockSDKClient()
    sdk.sandboxes["sbx_starting"] = _sample_running_sandbox("sbx_starting", state="starting")
    sdk.wait_result = _sample_running_sandbox("sbx_starting", state="running")
    sdk.run_result = RunResult(
        exec_id="exec_s",
        run_id="run_s",
        state="done",
        exit_code=0,
        oom_killed=False,
        stdout=f'RSIBOX_JUPYTER_READY {{"token":"{token}","reused":false}}\n',
        stderr="",
    )
    sdk.forward.url = "https://127.0.0.1:49100"

    cli = RSIBoxCLI(client=sdk)  # type: ignore[arg-type]
    conn = cli.start_jupyter("sbx_starting")
    assert any(name == "wait_until_running" for name, _ in sdk.calls)
    assert conn.ws_url == "wss://127.0.0.1:49100"

    # Error after forward.__enter__() closes the forward cleanly.
    sdk.forward = _Forward()
    sdk.forward.url = "ftp://invalid.scheme"
    sdk.sandboxes["sbx_bad_url"] = _sample_running_sandbox("sbx_bad_url", state="running")
    with pytest.raises(RSIBoxCLIError, match="sbx_bad_url"):
        cli.start_jupyter("sbx_bad_url")
    assert sdk.forward.closed is True


def test_cli_close_ownership_and_download_path_validation(tmp_path: Path) -> None:
    borrowed_sdk = _MockSDKClient()
    borrowed_cli = RSIBoxCLI(client=borrowed_sdk)  # type: ignore[arg-type]
    borrowed_cli.close()
    assert borrowed_sdk.closed is False

    created_clients: list[_MockSDKClient] = []

    def _factory(**kwargs: Any) -> _MockSDKClient:
        _ = kwargs
        client = _MockSDKClient()
        created_clients.append(client)
        return client

    owned_cli = RSIBoxCLI(client_factory=_factory)  # type: ignore[arg-type]
    _ = owned_cli._get_client()
    assert len(created_clients) == 1
    owned_cli.close()
    assert created_clients[0].closed is True

    # Reject backslashes and NUL bytes in remote download source.
    with pytest.raises(ValueError, match="backslashes"):
        borrowed_cli.download_file("sbx_1", r"/root/..\..\evil.txt", tmp_path)
    with pytest.raises(ValueError, match="NUL"):
        borrowed_cli.download_file("sbx_1", "/root/evil\x00.txt", tmp_path)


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
        state="done",
        exit_code=0,
        oom_killed=False,
        stdout="hello\n",
        stderr="",
    )
    sdk.package_set_result = RunResult(
        exec_id="exec_pkg",
        run_id="run_pkg",
        state="done",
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

    # --help and bad arguments must raise ValueError, never SystemExit.
    for bad_call in (
        lambda: magics.rsibox_push("--help"),
        lambda: magics.rsibox_push(""),
        lambda: magics.rsibox_push("--unknown-flag"),
        lambda: magics.rsibox_pull("--help"),
        lambda: magics.rsibox_pull(""),
        lambda: magics.rsibox_gpu("--help"),
        lambda: magics.rsibox_gpu("--bogus"),
    ):
        with pytest.raises(ValueError):
            bad_call()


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


def test_start_jupyter_uses_p2p_cli_forward_when_supported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    token = "0123456789abcdef" * 4
    fake_cli = tmp_path / "rsibox"
    env_dump = tmp_path / "env.json"
    fake_cli.write_text(
        "#!/bin/sh\n"
        f'printf \'{{"argv":"%s","url":"%s","key":"%s","proj":"%s"}}\' "$*" "$RSIBOX_API_URL" "$RSIBOX_API_KEY" "$RSIBOX_PROJECT" > "{env_dump}"\n'
        'printf \'{"box_id":"sbx_p2p","local_host":"127.0.0.1","local_port":51234,"remote_port":8888,"url":"http://127.0.0.1:51234","transport":"p2p"}\\n\'\n'
        "trap 'exit 0' TERM INT\n"
        "sleep 30\n",
        encoding="utf-8",
    )
    fake_cli.chmod(0o755)
    monkeypatch.setattr("rsibox_jupyter.cli._find_rsibox_cli", lambda: str(fake_cli))

    class P2PMockSDK(_MockSDKClient):
        base_url = "https://rsibox.example"

        def compute_health(self) -> dict[str, Any]:
            return {"ok": True, "sandbox_features": ["exposed_ports", "p2p_sessions"]}

    sdk = P2PMockSDK(project="ml-p2p")
    sdk.sandboxes["sbx_p2p"] = _sample_running_sandbox("sbx_p2p", state="running")
    sdk.run_result = RunResult(
        exec_id="exec_p2p",
        run_id="run_p2p",
        state="done",
        exit_code=0,
        oom_killed=False,
        stdout=f'RSIBOX_JUPYTER_READY {{"token":"{token}","reused":true}}\n',
        stderr="",
    )

    cli = RSIBoxCLI(
        client=sdk,  # type: ignore[arg-type]
        base_url="https://rsibox.example",
        api_key="rsi_secret_key",
        project="ml-p2p",
    )
    conn = cli.start_jupyter("sbx_p2p", port=8888)
    try:
        assert conn.url == "http://127.0.0.1:51234"
        assert conn.ws_url == "ws://127.0.0.1:51234"
        assert ("connect_sandbox_port", ("sbx_p2p", 8888)) not in sdk.calls
        recorded = env_dump.read_text(encoding="utf-8")
        assert "rsi_secret_key" not in recorded.split('"url":')[0]
        assert '"key":"rsi_secret_key"' in recorded
        assert '"proj":"ml-p2p"' in recorded
        assert "--expose --transport auto --json" in recorded
    finally:
        conn.close()


def test_start_jupyter_falls_back_to_private_port_when_cli_is_older(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    token = "abcdef0123456789" * 4
    old_cli = tmp_path / "rsibox"
    old_cli.write_text(
        "#!/bin/sh\necho 'Error: unknown flag: --transport' >&2\nexit 1\n",
        encoding="utf-8",
    )
    old_cli.chmod(0o755)
    monkeypatch.setattr("rsibox_jupyter.cli._find_rsibox_cli", lambda: str(old_cli))

    class P2PMockSDK(_MockSDKClient):
        def compute_health(self) -> dict[str, Any]:
            return {"ok": True, "sandbox_features": ["p2p_sessions"]}

    sdk = P2PMockSDK()
    sdk.sandboxes["sbx_old"] = _sample_running_sandbox("sbx_old", state="running")
    sdk.run_result = RunResult(
        exec_id="exec_old",
        run_id="run_old",
        state="done",
        exit_code=0,
        oom_killed=False,
        stdout=f'RSIBOX_JUPYTER_READY {{"token":"{token}","reused":true}}\n',
        stderr="",
    )

    cli = RSIBoxCLI(client=sdk)  # type: ignore[arg-type]
    conn = cli.start_jupyter("sbx_old", port=8888)
    assert conn.url == "http://127.0.0.1:49100"
    assert ("connect_sandbox_port", ("sbx_old", 8888)) in sdk.calls

