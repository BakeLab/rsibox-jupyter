"""Typed RSIBox Python SDK client wrapper, guest Jupyter bootstrap, and secret redaction."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.resources
import json
import math
import os
import posixpath
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Protocol, Self, cast

import httpx
from rsibox import (
    ExecWaitTimeout,
    RsiboxAPIError,
    RsiboxClient,
    RunResult,
    SandboxPortConnection,
    upload_local_file,
)

REDACTED = "***REDACTED***"

DEFAULT_JUPYTER_PORT = 8888
DEFAULT_JUPYTER_WORKSPACE = "/root/workspace"
DEFAULT_JUPYTER_NAME = "jupyter"
DEFAULT_JUPYTER_CORES = 2
DEFAULT_JUPYTER_MEMORY_MB = 4096
DEFAULT_JUPYTER_DISK_MB = 51200
DEFAULT_JUPYTER_LIFE = "24h"
JUPYTER_BOOTSTRAP_TIMEOUT_S = 600
JUPYTER_READY_PREFIX = "RSIBOX_JUPYTER_READY "
_MAX_READY_LINE_LEN = 64 * 1024

_PENDING_SANDBOX_STATES = frozenset({"requested", "queued", "scheduled", "creating", "starting"})
_VALID_ACCELERATOR_CLASSES = frozenset({"cuda", "rocm", "xpu", "mps"})
_VALID_SANDBOX_NETWORKS = frozenset({"gateway", "none"})
_JUPYTER_TOKEN_RE = re.compile(r"^[0-9a-f]{64}$")
_LOOPBACK_HTTP_URL_RE = re.compile(r"^http://127\.0\.0\.1:([1-9][0-9]{0,4})$")
_P2P_FORWARD_START_TIMEOUT_S = 25.0


class _PortForward(Protocol):
    @property
    def url(self) -> str: ...
    def __enter__(self) -> Self: ...
    def close(self) -> None: ...


class _CLIUnsupportedError(RuntimeError):
    """Raised when the local rsibox CLI binary does not support P2P port-forward flags."""


def _find_rsibox_cli() -> str | None:
    exe_name = "rsibox.exe" if os.name == "nt" else "rsibox"
    sibling = Path(sys.executable).resolve().parent / exe_name
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    return shutil.which("rsibox")


class _CLISubprocessPortForward:
    """Loopback forward backed by the bundled native Go ``rsibox box port-forward``."""

    def __init__(
        self,
        cli_bin: str,
        box_id: str,
        port: int,
        *,
        env: Mapping[str, str],
        secrets: Iterable[str] = (),
        start_timeout_s: float = _P2P_FORWARD_START_TIMEOUT_S,
    ) -> None:
        self._cli_bin = cli_bin
        self._box_id = box_id
        self._port = port
        self._env = dict(env)
        self._secrets = tuple(s for s in secrets if s)
        self._start_timeout_s = start_timeout_s
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._url = ""
        self._closed = False
        self._error: Exception | None = None

    @property
    def url(self) -> str:
        with self._lock:
            if not self._url or self._closed:
                raise RuntimeError("Port forward is not open")
            return self._url

    def check(self) -> None:
        with self._lock:
            error = self._error
        if error is not None:
            raise error

    def __enter__(self) -> Self:
        cmd = [
            self._cli_bin,
            "box",
            "port-forward",
            self._box_id,
            f"0:{self._port}",
            "--expose",
            "--transport",
            "auto",
            "--json",
            "--connect-timeout",
            "20s",
        ]
        proc = subprocess.Popen(  # noqa: S603
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=self._env,
        )
        self._proc = proc
        line_q: queue.Queue[str | None] = queue.Queue(maxsize=1)
        stderr_lines: list[str] = []

        def _read_stdout() -> None:
            stdout = proc.stdout
            if stdout is None:
                line_q.put(None)
                return
            try:
                first = stdout.readline()
                line_q.put(first if first else None)
                for _ in stdout:
                    pass
            except OSError:
                with contextlib.suppress(queue.Full):
                    line_q.put(None)

        def _drain_stderr() -> None:
            stderr = proc.stderr
            if stderr is not None:
                try:
                    for line in stderr:
                        if len(stderr_lines) < 32:
                            stderr_lines.append(line.strip())
                except OSError:
                    pass
            rc = proc.wait()
            with self._lock:
                if not self._closed and self._url and rc != 0:
                    detail = redact_secrets(" | ".join(stderr_lines), self._secrets)
                    self._error = RSIBoxCLIError(
                        f"Sandbox connection closed unexpectedly (exit code {rc})"
                        + (f": {detail}" if detail else ""),
                        returncode=rc,
                        secrets=self._secrets,
                    )

        threading.Thread(target=_read_stdout, name="rsibox-p2p-stdout", daemon=True).start()
        stderr_thread = threading.Thread(
            target=_drain_stderr, name="rsibox-p2p-stderr", daemon=True
        )
        stderr_thread.start()

        try:
            first_line = line_q.get(timeout=self._start_timeout_s)
        except queue.Empty:
            self.close()
            raise TimeoutError("Timed out connecting to sandbox") from None

        if not first_line:
            stderr_thread.join(timeout=2.0)
            detail = redact_secrets(" | ".join(stderr_lines), self._secrets)
            self.close()
            lowered = detail.lower()
            if "unknown flag" in lowered or "unknown command" in lowered:
                raise _CLIUnsupportedError(detail)
            raise RSIBoxCLIError(
                f"Failed to connect to sandbox: {detail or 'connection closed before ready'}",
                secrets=self._secrets,
            )

        try:
            payload = json.loads(first_line)
        except json.JSONDecodeError as exc:
            self.close()
            raise RSIBoxCLIError(f"Unexpected sandbox connection response: {exc.msg}") from exc
        raw_url = payload.get("url") if isinstance(payload, dict) else None
        match = _LOOPBACK_HTTP_URL_RE.fullmatch(raw_url) if isinstance(raw_url, str) else None
        if not match or not 1 <= int(match.group(1)) <= 65535:
            self.close()
            raise RSIBoxCLIError(f"Invalid sandbox connection endpoint: {raw_url!r}")
        with self._lock:
            self._url = str(raw_url)
        return self

    def close(self) -> None:
        with self._lock:
            self._closed = True
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=1.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(Authorization\s*:\s*(?:token|Bearer)\s+)([^\s'\"\\,;]+)", re.IGNORECASE),
    re.compile(r'(["\']token["\']\s*:\s*["\'])([^"\']+)(["\'])', re.IGNORECASE),
    re.compile(r"([?&]token=)([^&\s'\"\\]+)", re.IGNORECASE),
    re.compile(r"(\btoken\s*=\s*)([^\s'\"\\,&;]+)", re.IGNORECASE),
    re.compile(r"(JUPYTER_TOKEN\s*=\s*)([^\s'\"\\;]+)"),
)


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Scrub secret tokens and auth headers from strings before logging or raising."""
    if not text:
        return text
    out = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            out = out.replace(secret, REDACTED)
    for pattern in _SECRET_PATTERNS:
        if pattern.groups == 3:
            out = pattern.sub(rf"\1{REDACTED}\3", out)
        else:
            out = pattern.sub(rf"\1{REDACTED}", out)
    return out


class RSIBoxCLIError(RuntimeError):
    """Raised when an RSIBox SDK operation or guest bootstrap fails."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        argv: Sequence[str] = (),
        stderr: str = "",
        status: int | None = None,
        code: str | None = None,
        secrets: Iterable[str] = (),
    ) -> None:
        safe_message = redact_secrets(message, secrets)
        safe_stderr = redact_secrets(stderr, secrets)
        self.returncode = returncode
        self.argv = tuple(redact_secrets(arg, secrets) for arg in argv)
        self.stderr = safe_stderr
        self.status = status
        self.code = code
        super().__init__(safe_message)


def load_jupyter_remote_script() -> str:
    """Load the bundled POSIX shell bootstrap script executed inside Linux sandboxes."""
    return (
        importlib.resources.files("rsibox_jupyter")
        .joinpath("jupyter_remote.sh")
        .read_text(encoding="utf-8")
    )


def parse_size_mib(raw: str | int) -> int:
    """Parse a capacity string (e.g. ``8GiB``, ``4096MiB``, ``50GB``) into MiB."""
    if isinstance(raw, bool):
        raise ValueError(f"invalid size {raw!r}")
    if isinstance(raw, int):
        if raw < 1:
            raise ValueError(f"size {raw} must be at least 1 MiB")
        return raw

    text = str(raw).strip()
    if not text:
        raise ValueError("size cannot be empty (expected e.g. 8GiB, 4096MiB, or 50GB)")

    idx = 0
    while idx < len(text) and (text[idx].isdigit() or text[idx] == "."):
        idx += 1
    num_str = text[:idx]
    unit = text[idx:].strip().lower()
    try:
        val = float(num_str)
    except ValueError as exc:
        raise ValueError(
            f"invalid size {raw!r} (expected positive size like 8GiB, 4096MiB, or 50GB)"
        ) from exc
    if math.isnan(val) or math.isinf(val) or val <= 0:
        raise ValueError(
            f"invalid size {raw!r} (expected positive size like 8GiB, 4096MiB, or 50GB)"
        )

    if unit in ("", "m", "mb", "mib"):
        mib = val
    elif unit in ("g", "gib"):
        mib = val * 1024.0
    elif unit == "gb":
        mib = val * 1000.0 * 1000.0 / (1024.0 * 1024.0) * 1000.0
    elif unit in ("t", "tib"):
        mib = val * 1024.0 * 1024.0
    elif unit == "tb":
        mib = val * 1000.0 * 1000.0 * 1000.0 / (1024.0 * 1024.0) * 1000.0
    else:
        raise ValueError(
            f"unsupported size unit {unit!r} in {raw!r} (use MiB, GiB, GB, TiB, or TB)"
        )

    out = round(mib)
    if out < 1:
        raise ValueError(f"size {raw!r} must be at least 1 MiB")
    return out


def parse_accelerator_spec(raw: str) -> dict[str, Any]:
    """Parse ``MODEL[:COUNT]`` or ``class=cuda|rocm|xpu|mps[:COUNT]`` into an SDK dict."""
    text = raw.strip()
    if not text:
        raise ValueError("accelerator specification cannot be empty")

    count = 1
    target = text
    if ":" in text:
        head, tail = text.rsplit(":", 1)
        try:
            parsed_count = int(tail)
        except ValueError as exc:
            raise ValueError(f"invalid accelerator count in {raw!r}") from exc
        if parsed_count < 1:
            raise ValueError(f"invalid accelerator count in {raw!r}")
        count = parsed_count
        target = head

    if target.lower().startswith("class="):
        cls = target[6:].strip().lower()
        if cls not in _VALID_ACCELERATOR_CLASSES:
            raise ValueError(
                f"unsupported accelerator class {cls!r} (expected cuda, rocm, xpu, or mps)"
            )
        return {"class": cls, "count": count}

    if not target.strip():
        raise ValueError(f"invalid accelerator {raw!r}")
    return {"model": target.strip(), "count": count}


def parse_file_mode(mode: str | int | None) -> int | None:
    """Parse an optional POSIX file mode (int or octal string like ``'0644'``)."""
    if mode is None:
        return None
    if isinstance(mode, bool):
        raise ValueError("file mode must be an integer or octal string")
    if isinstance(mode, int):
        val = mode
    else:
        stripped = str(mode).strip()
        if not stripped:
            return None
        try:
            val = int(stripped, 8)
        except ValueError as exc:
            raise ValueError(f"invalid octal file mode {mode!r}") from exc
    if val < 0 or val > 0o777:
        raise ValueError("file mode must be between 0 and 0o777")
    return val


def validate_jupyter_port(port: int | None) -> int:
    """Validate and normalize the guest loopback Jupyter TCP port."""
    effective = DEFAULT_JUPYTER_PORT if port is None else int(port)
    if isinstance(port, bool) or effective < 1 or effective > 65535:
        raise ValueError("port must be between 1 and 65535")
    return effective


def _validate_abs_posix_path(raw: str, field_name: str) -> str:
    if any(ch in raw for ch in ("\\", "\x00", "\r", "\n")):
        raise ValueError(f"{field_name} must be a clean absolute POSIX path")
    cleaned = posixpath.normpath(raw)
    if not cleaned.startswith("/"):
        raise ValueError(f"{field_name} must be an absolute POSIX path")
    return cleaned


def validate_jupyter_workspace(workspace: str | None) -> str:
    """Validate and clean the absolute POSIX workspace path inside the sandbox."""
    if workspace is None or workspace == "":
        return DEFAULT_JUPYTER_WORKSPACE
    return _validate_abs_posix_path(workspace, "workspace")


def validate_jupyter_python_path(python_path: str | None) -> str | None:
    """Validate and clean an optional absolute guest Python interpreter path."""
    if python_path is None or not python_path.strip():
        return None
    return _validate_abs_posix_path(python_path.strip(), "python_path")


def validate_jupyter_network(network: str | None) -> str:
    """Validate and normalize the sandbox network mode (``gateway`` or ``none``)."""
    if network is None or not network.strip():
        return "gateway"
    normalized = network.strip().lower()
    if normalized not in _VALID_SANDBOX_NETWORKS:
        raise ValueError(f"unsupported network mode {network!r} (expected gateway or none)")
    return normalized


def _http_to_ws_url(url: str) -> str:
    if url.startswith("https://"):
        return "wss://" + url.removeprefix("https://")
    if url.startswith("http://"):
        return "ws://" + url.removeprefix("http://")
    raise RSIBoxCLIError(f"unsupported Jupyter forward URL scheme: {url!r}")


def parse_jupyter_ready_output(raw: str) -> tuple[str, bool]:
    """Extract ``(token, reused)`` from ``RSIBOX_JUPYTER_READY {...}`` bootstrap stdout."""
    found = False
    token = ""
    reused = False
    for line in raw.splitlines():
        line = line.rstrip("\r")
        if len(line) > _MAX_READY_LINE_LEN:
            raise RSIBoxCLIError("jupyter setup output line is too long")
        if not line.startswith(JUPYTER_READY_PREFIX):
            continue
        body = line.removeprefix(JUPYTER_READY_PREFIX)
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RSIBoxCLIError(
                f"invalid jupyter readiness response: {exc.msg}",
            ) from exc
        if not isinstance(parsed, dict):
            raise RSIBoxCLIError("invalid jupyter readiness response: expected JSON object")
        cand_token = parsed.get("token")
        if not isinstance(cand_token, str) or not _JUPYTER_TOKEN_RE.fullmatch(cand_token):
            raise RSIBoxCLIError(
                "invalid jupyter authentication token in readiness response",
                secrets=(str(cand_token),) if cand_token else (),
            )
        token = cand_token
        reused = bool(parsed.get("reused", False))
        found = True
    if not found:
        raise RSIBoxCLIError("jupyter server did not report readiness")
    return token, reused


def _format_gpu_status(status: Mapping[str, Any]) -> str:
    devices = status.get("devices") or []
    if not devices:
        return "No GPU telemetry available"
    lines = ["INDEX  MODEL  UTIL  MEMORY"]
    for idx, dev in enumerate(devices):
        if not isinstance(dev, Mapping):
            continue
        model = str(dev.get("model", "-"))
        util_ratio = dev.get("utilization_ratio")
        util = f"{util_ratio * 100:.0f}%" if isinstance(util_ratio, (int, float)) else "-"
        used = dev.get("memory_used_bytes")
        total = dev.get("memory_total_bytes")
        if isinstance(used, int) and isinstance(total, int):
            mem = f"{used // (1024 * 1024)}/{total // (1024 * 1024)} MiB"
        else:
            mem = "-"
        lines.append(f"{idx}  {model}  {util}  {mem}")
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class AcceleratorInfo:
    """GPU accelerator specification attached to a sandbox."""

    model: str | None = None
    count: int = 1
    gpu_class: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AcceleratorInfo:
        raw_count = data.get("count", 1)
        return cls(
            model=str(data["model"]) if data.get("model") else None,
            count=int(raw_count) if raw_count is not None else 1,
            gpu_class=str(data["class"]) if data.get("class") else None,
        )

    def label(self) -> str:
        base = self.model or self.gpu_class or "GPU"
        return f"{base} x{self.count}" if self.count > 1 else base

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"count": self.count}
        if self.model:
            out["model"] = self.model
        if self.gpu_class:
            out["class"] = self.gpu_class
        return out


@dataclass(frozen=True, slots=True)
class BoxInfo:
    """Typed representation of an RSIBox sandbox record."""

    id: str
    name: str
    state: str
    project_id: str = ""
    region: str | None = None
    node_id: str | None = None
    cores: int | None = None
    memory_mb: int | None = None
    disk_mb: int | None = None
    accelerator: AcceleratorInfo | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BoxInfo:
        raw_spec = data.get("spec")
        spec = raw_spec if isinstance(raw_spec, Mapping) else {}
        raw_cpu = spec.get("cpu")
        cpu = raw_cpu if isinstance(raw_cpu, Mapping) else {}
        raw_accel = spec.get("accelerator")
        accelerator: AcceleratorInfo | None = None
        if isinstance(raw_accel, Mapping):
            accelerator = AcceleratorInfo.from_dict(raw_accel)

        region_val = data.get("region")
        region = str(region_val) if isinstance(region_val, str) and region_val.strip() else None

        raw_cores = cpu.get("vcpus")
        raw_memory = cpu.get("memory_mb")
        raw_disk = spec.get("disk_mb")

        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            state=str(data.get("state", "")),
            project_id=str(data.get("project_id", "")),
            region=region,
            node_id=str(data["node_id"]) if data.get("node_id") else None,
            cores=int(raw_cores) if raw_cores is not None else None,
            memory_mb=int(raw_memory) if raw_memory is not None else None,
            disk_mb=int(raw_disk) if raw_disk is not None else None,
            accelerator=accelerator,
            raw=dict(data),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "state": self.state,
            "project_id": self.project_id,
        }
        if self.region is not None:
            out["region"] = self.region
        if self.node_id is not None:
            out["node_id"] = self.node_id
        if self.cores is not None:
            out["cores"] = self.cores
        if self.memory_mb is not None:
            out["memory_mb"] = self.memory_mb
        if self.disk_mb is not None:
            out["disk_mb"] = self.disk_mb
        if self.accelerator is not None:
            out["accelerator"] = self.accelerator.to_dict()
            out["gpu_label"] = self.accelerator.label()
        return out


@dataclass(frozen=True, slots=True)
class OfferInfo:
    """Typed representation of an RSIBox project GPU/compute offer."""

    id: str
    name: str
    accelerator: str | None = None
    gpu_model: str | None = None
    gpu_count: int = 0
    cores: int | None = None
    memory_mb: int | None = None
    disk_mb: int | None = None
    region: str | None = None
    available: bool = True
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "gpu_count": self.gpu_count,
            "available": self.available,
        }
        if self.accelerator is not None:
            out["accelerator"] = self.accelerator
        if self.gpu_model is not None:
            out["gpu_model"] = self.gpu_model
        if self.cores is not None:
            out["cores"] = self.cores
        if self.memory_mb is not None:
            out["memory_mb"] = self.memory_mb
        if self.disk_mb is not None:
            out["disk_mb"] = self.disk_mb
        if self.region is not None:
            out["region"] = self.region
        return out


def offers_from_project_offers(payload: Mapping[str, Any]) -> list[OfferInfo]:
    """Convert an SDK ``ProjectOffersResponse`` payload into normalized :class:`OfferInfo` items."""
    raw_gpus = payload.get("gpus")
    gpus = raw_gpus if isinstance(raw_gpus, Mapping) else {}
    raw_limits = payload.get("limits")
    limits = raw_limits if isinstance(raw_limits, Mapping) else {}
    per_gpu_limits = gpus.get("per_gpu_limits")
    first_limit: Mapping[str, Any] = (
        per_gpu_limits[0]
        if isinstance(per_gpu_limits, list)
        and per_gpu_limits
        and isinstance(per_gpu_limits[0], Mapping)
        else {}
    )
    cores_raw = (
        first_limit.get("vcpus")
        if first_limit.get("vcpus") is not None
        else limits.get("max_vcpus")
    )
    mem_raw = (
        first_limit.get("memory_mb")
        if first_limit.get("memory_mb") is not None
        else limits.get("max_memory_mb")
    )
    disk_raw = first_limit.get("disk_mb")

    cores = int(cores_raw) if cores_raw is not None else None
    memory_mb = int(mem_raw) if mem_raw is not None else None
    disk_mb = int(disk_raw) if disk_raw is not None else None

    models = [str(m).strip() for m in (gpus.get("models") or []) if str(m).strip()]
    classes = [str(c).strip() for c in (gpus.get("classes") or []) if str(c).strip()]

    offers: list[OfferInfo] = []
    if models:
        for model in models:
            offers.append(
                OfferInfo(
                    id=f"{model.lower()}-1x",
                    name=f"1x {model}",
                    accelerator=f"{model}:1",
                    gpu_model=model,
                    gpu_count=1,
                    cores=cores,
                    memory_mb=memory_mb,
                    disk_mb=disk_mb,
                    available=True,
                    raw=dict(payload),
                )
            )
    elif classes:
        for cls_name in classes:
            offers.append(
                OfferInfo(
                    id=f"class-{cls_name.lower()}-1x",
                    name=f"1x {cls_name.upper()}",
                    accelerator=f"class={cls_name.lower()}:1",
                    gpu_model=None,
                    gpu_count=1,
                    cores=cores,
                    memory_mb=memory_mb,
                    disk_mb=disk_mb,
                    available=True,
                    raw=dict(payload),
                )
            )
    return offers


@dataclass(frozen=True, slots=True)
class JupyterConnectionInfo:
    """Connection metadata for a bootstrapped remote headless Jupyter server."""

    box_id: str
    url: str
    ws_url: str
    token: str = field(repr=False)
    _forward: _PortForward | SandboxPortConnection | None = field(
        default=None, repr=False, compare=False
    )
    port: int = DEFAULT_JUPYTER_PORT
    region: str | None = None
    workspace: str = DEFAULT_JUPYTER_WORKSPACE
    python_path: str | None = None
    created: bool = False
    reused: bool = False

    def __repr__(self) -> str:
        return (
            f"JupyterConnectionInfo(box_id={self.box_id!r}, url={self.url!r}, "
            f"ws_url={self.ws_url!r}, token={REDACTED!r}, "
            f"port={self.port!r}, region={self.region!r}, workspace={self.workspace!r}, "
            f"python_path={self.python_path!r}, created={self.created!r}, reused={self.reused!r})"
        )

    def close(self) -> None:
        """Close this connection's local forward; leave the sandbox running."""
        if self._forward is not None:
            self._forward.close()

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    def auth_headers(self) -> dict[str, str]:
        """Return HTTP/WebSocket Authorization headers (never query parameters)."""
        return {"Authorization": f"token {self.token}"}

    def to_public_dict(self) -> dict[str, Any]:
        """Return a token-free dictionary safe to log or return to browser UI."""
        out: dict[str, Any] = {
            "box_id": self.box_id,
            "url": self.url,
            "ws_url": self.ws_url,
            "port": self.port,
            "workspace": self.workspace,
            "created": self.created,
            "reused": self.reused,
        }
        if self.region is not None:
            out["region"] = self.region
        if self.python_path is not None:
            out["python_path"] = self.python_path
        return out


class RSIBoxCLI:
    """SDK-backed RSIBox client with typed models and guest Jupyter server bootstrap.

    Uses the official ``rsibox`` Python SDK (``RsiboxClient``) directly, inheriting
    credentials, API origin, and saved project from ``RSIBOX_API_KEY``,
    ``RSIBOX_API_URL``, ``RSIBOX_PROJECT``, and ``rsibox login`` / ``rsibox project use``
    without spawning any external CLI subprocesses.
    """

    def __init__(
        self,
        *,
        client: RsiboxClient | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        project: str | None = None,
        timeout: float = 180.0,
        client_factory: Callable[..., RsiboxClient] | None = None,
    ) -> None:
        self._client = client
        self._owns_client = client is None
        self._client_lock = threading.Lock()
        self.base_url = base_url
        self._api_key = api_key
        self.project = project
        self.timeout = timeout
        self._client_factory = client_factory or RsiboxClient

    def _get_client(self) -> RsiboxClient:
        with self._client_lock:
            if self._client is None:
                try:
                    self._client = self._client_factory(
                        base_url=self.base_url,
                        api_key=self._api_key,
                        project=self.project,
                        timeout_s=min(float(self.timeout), 60.0),
                    )
                except (FileNotFoundError, ValueError, OSError) as exc:
                    raise RSIBoxCLIError(
                        str(exc),
                        secrets=(self._api_key,) if self._api_key else (),
                    ) from exc
            return self._client

    def close(self) -> None:
        """Close the underlying SDK client if created and owned by this wrapper."""
        with self._client_lock:
            client = self._client
            if not self._owns_client or client is None:
                return
            self._client = None
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    def _wrap_error(self, exc: Exception, *, secrets: Iterable[str] = ()) -> RSIBoxCLIError:
        if isinstance(exc, RSIBoxCLIError):
            return exc
        all_secrets = list(secrets)
        if self._api_key:
            all_secrets.append(self._api_key)
        if isinstance(exc, RsiboxAPIError):
            return RSIBoxCLIError(
                str(exc),
                status=exc.status,
                code=exc.code,
                secrets=all_secrets,
            )
        return RSIBoxCLIError(str(exc), secrets=all_secrets)

    def _resolve_project_slug(self, client: RsiboxClient, project: str | None = None) -> str:
        slug = (
            (project or "").strip()
            or (self.project or "").strip()
            or (os.environ.get("RSIBOX_PROJECT") or "").strip()
            or (getattr(client, "project", None) or "").strip()
        )
        if slug:
            return slug
        projects = client.list_projects().get("items") or []
        if not projects:
            raise RSIBoxCLIError("no projects accessible to this credential")
        for item in projects:
            if item.get("slug") == "default":
                return "default"
        first_slug = str(projects[0].get("slug", "")).strip()
        if not first_slug:
            raise RSIBoxCLIError("no project slug returned by RSIBox API")
        return first_slug

    @staticmethod
    def _validate_jupyter_box(box: Mapping[str, Any]) -> None:
        state = str(box.get("state", ""))
        if state != "running":
            raise RSIBoxCLIError(f"box is {state}; jupyter requires a running Box")
        raw_spec = box.get("spec")
        spec = raw_spec if isinstance(raw_spec, Mapping) else {}
        runtime = str(spec.get("runtime", ""))
        if runtime != "sandbox-vm":
            raise RSIBoxCLIError("jupyter requires a Linux sandbox-vm Box")

    def _prepare_jupyter(
        self,
        client: RsiboxClient,
        box_id: str,
        *,
        port: int,
        workspace: str,
        no_install: bool,
        python_path: str | None = None,
    ) -> tuple[str, bool]:
        install_mode = "no-install" if no_install else "auto"
        script = load_jupyter_remote_script()
        cmd = ["sh", "-c", script, "rsibox-jupyter", str(port), workspace, install_mode]
        if python_path is not None:
            cmd.append(python_path)
        result = client.run(
            box_id,
            cmd,
            cwd="/",
            env={"HOME": "/root", "NO_COLOR": "1"},
            user="root",
            timeout_s=JUPYTER_BOOTSTRAP_TIMEOUT_S,
        )
        if result.exit_code != 0 or result.state != "done":
            detail = (result.stderr or result.stdout or "").strip()
            code_part = (
                f"exited with code {result.exit_code}"
                if result.exit_code is not None
                else f"ended in state {result.state!r}"
            )
            msg = f"jupyter bootstrap on box {box_id} {code_part}"
            if detail:
                msg = f"{msg}: {detail}"
            raise RSIBoxCLIError(
                msg,
                returncode=result.exit_code,
                stderr=result.stderr,
            )
        return parse_jupyter_ready_output(result.stdout)

    # ---- Synchronous SDK methods ----

    def list_boxes(
        self,
        *,
        states: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[BoxInfo]:
        client = self._get_client()
        try:
            resp = client.list_sandboxes(
                limit=limit,
                state=list(states) if states else None,
            )
        except (RsiboxAPIError, httpx.HTTPError, TimeoutError, OSError, RuntimeError) as exc:
            raise self._wrap_error(exc) from exc
        items = resp.get("items") or []
        return [BoxInfo.from_dict(item) for item in items if isinstance(item, Mapping)]

    def get_box(self, box_id: str) -> BoxInfo:
        client = self._get_client()
        try:
            payload = client.get_sandbox(box_id)
        except (RsiboxAPIError, httpx.HTTPError, TimeoutError, OSError, RuntimeError) as exc:
            raise self._wrap_error(exc) from exc
        if not isinstance(payload, Mapping):
            raise RSIBoxCLIError("get_sandbox returned a non-object response")
        return BoxInfo.from_dict(payload)

    def stop_box(self, box_id: str) -> None:
        client = self._get_client()
        try:
            client.stop_sandbox(box_id)
        except (RsiboxAPIError, httpx.HTTPError, TimeoutError, OSError, RuntimeError) as exc:
            raise self._wrap_error(exc) from exc

    def list_projects(self) -> list[dict[str, Any]]:
        client = self._get_client()
        try:
            resp = client.list_projects()
        except (RsiboxAPIError, httpx.HTTPError, TimeoutError, OSError, RuntimeError) as exc:
            raise self._wrap_error(exc) from exc
        return [dict(item) for item in (resp.get("items") or []) if isinstance(item, Mapping)]

    def get_project_offers(self, project: str | None = None) -> dict[str, Any]:
        client = self._get_client()
        try:
            slug = self._resolve_project_slug(client, project)
            resp = client.get_project_offers(slug)
        except (RsiboxAPIError, httpx.HTTPError, TimeoutError, OSError, RuntimeError) as exc:
            raise self._wrap_error(exc) from exc
        return dict(resp)

    def list_offers(self, project: str | None = None) -> list[OfferInfo]:
        payload = self.get_project_offers(project=project)
        return offers_from_project_offers(payload)

    def upload_file(
        self,
        box_id: str,
        source: str | os.PathLike[str],
        destination: str,
        *,
        mode: str | int | None = None,
    ) -> dict[str, Any]:
        parsed_mode = parse_file_mode(mode)
        client = self._get_client()
        try:
            receipt = upload_local_file(
                client,
                box_id,
                source,
                destination,
                mode=parsed_mode,
            )
        except (
            RsiboxAPIError,
            httpx.HTTPError,
            TimeoutError,
            OSError,
            ValueError,
            RuntimeError,
        ) as exc:
            raise self._wrap_error(exc) from exc
        return dict(receipt)

    def upload(
        self,
        box_id: str,
        source: str,
        destination: str,
        *,
        mode: str | None = None,
    ) -> str:
        receipt = self.upload_file(box_id, source, destination, mode=mode)
        sha_short = str(receipt.get("sha256", ""))[:12]
        size = int(receipt.get("size", 0))
        return f"Uploaded {source} -> {box_id}:{destination} ({size} bytes, sha256={sha_short})"

    def download_file(
        self,
        box_id: str,
        source: str,
        destination: str | os.PathLike[str] | None = None,
    ) -> dict[str, Any]:
        if "\\" in source or "\x00" in source:
            raise ValueError("remote source path must not contain backslashes or NUL bytes")
        default_name = posixpath.basename(source.rstrip("/"))
        if default_name in {"", ".", ".."}:
            default_name = "download"
        dest_path = Path(destination) if destination else Path(default_name)
        if dest_path.is_dir():
            dest_path = dest_path / default_name

        client = self._get_client()
        tmp_path: Path | None = None
        try:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=dest_path.parent, prefix=".rsibox-download-", delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                receipt = client.download_file(box_id, source, cast("BinaryIO", tmp.file))
            os.replace(tmp_path, dest_path)
            tmp_path = None
        except (
            RsiboxAPIError,
            httpx.HTTPError,
            TimeoutError,
            OSError,
            ValueError,
            RuntimeError,
        ) as exc:
            raise self._wrap_error(exc) from exc
        finally:
            # Also covers KeyboardInterrupt / cancellation: never leave partial files.
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)

        return {
            "path": str(dest_path),
            "size": int(receipt.get("size", 0)),
            "sha256": str(receipt.get("sha256", "")),
        }

    def download(
        self,
        box_id: str,
        source: str,
        destination: str | None = None,
    ) -> str:
        receipt = self.download_file(box_id, source, destination)
        sha_short = str(receipt.get("sha256", ""))[:12]
        size = int(receipt.get("size", 0))
        return (
            f"Downloaded {box_id}:{source} -> {receipt['path']} ({size} bytes, sha256={sha_short})"
        )

    def gpu_status(self, box_id: str) -> str:
        client = self._get_client()
        try:
            status = client.get_sandbox_gpu_status(box_id)
        except (RsiboxAPIError, httpx.HTTPError, TimeoutError, OSError, RuntimeError) as exc:
            raise self._wrap_error(exc) from exc
        return _format_gpu_status(status)

    def exec(
        self,
        box_id: str,
        cmd: Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        user: str | int | None = None,
        timeout_s: int | None = None,
        idempotency_key: str | None = None,
    ) -> RunResult:
        client = self._get_client()
        try:
            return client.run(
                box_id,
                cmd,
                cwd=cwd,
                env=env,
                user=user,
                timeout_s=timeout_s,
                idempotency_key=idempotency_key,
            )
        except (
            RsiboxAPIError,
            ExecWaitTimeout,
            httpx.HTTPError,
            TimeoutError,
            OSError,
            RuntimeError,
        ) as exc:
            raise self._wrap_error(exc) from exc

    def package_set(
        self,
        box_id: str,
        preset: str,
        *,
        timeout_s: int = 1800,
    ) -> RunResult:
        client = self._get_client()
        try:
            return client.package_set(box_id, preset, timeout_s=timeout_s)
        except (
            RsiboxAPIError,
            ExecWaitTimeout,
            httpx.HTTPError,
            TimeoutError,
            OSError,
            RuntimeError,
        ) as exc:
            raise self._wrap_error(exc) from exc

    def _gateway_features(self, client: RsiboxClient) -> frozenset[str]:
        health_fn = getattr(client, "compute_health", None)
        if not callable(health_fn):
            return frozenset()
        try:
            health = health_fn()
        except Exception:
            return frozenset()
        features = health.get("sandbox_features") if isinstance(health, Mapping) else None
        if not isinstance(features, Sequence) or isinstance(features, (str, bytes)):
            return frozenset()
        return frozenset(str(item) for item in features if isinstance(item, str))

    def _open_jupyter_forward(
        self,
        client: RsiboxClient,
        box_id: str,
        port: int,
        *,
        gateway_features: frozenset[str] | None = None,
    ) -> _PortForward | SandboxPortConnection:
        features = (
            self._gateway_features(client) if gateway_features is None else gateway_features
        )
        cli_bin = _find_rsibox_cli() if "p2p_sessions" in features else None
        if cli_bin:
            env = os.environ.copy()
            base_url = (self.base_url or getattr(client, "base_url", None) or "").strip()
            project = (self.project or getattr(client, "project", None) or "").strip()
            if base_url:
                env["RSIBOX_API_URL"] = base_url
            if project:
                env["RSIBOX_PROJECT"] = project
            if self._api_key:
                env["RSIBOX_API_KEY"] = self._api_key
            p2p_fwd = _CLISubprocessPortForward(
                cli_bin,
                box_id,
                port,
                env=env,
                secrets=(self._api_key,) if self._api_key else (),
            )
            try:
                p2p_fwd.__enter__()
                return p2p_fwd
            except (_CLIUnsupportedError, FileNotFoundError, PermissionError):
                with contextlib.suppress(Exception):
                    p2p_fwd.close()
        forward = client.connect_sandbox_port(box_id, port)
        try:
            forward.__enter__()
            return forward
        except BaseException:
            with contextlib.suppress(Exception):
                forward.close()
            raise

    def start_jupyter(
        self,
        box_id: str | None = None,
        *,
        accelerator: str | None = None,
        cores: int | None = None,
        memory: str | int | None = None,
        disk: str | int | None = None,
        life: str | None = None,
        name: str | None = None,
        region: str | None = None,
        network: str | None = None,
        idempotency_key: str | None = None,
        port: int | None = None,
        workspace: str | None = None,
        python_path: str | None = None,
        no_install: bool = False,
    ) -> JupyterConnectionInfo:
        """Create or attach to a Linux RSIBox sandbox and bootstrap headless ``jupyter-server``."""
        _ = region  # Placement region is server-assigned metadata in the 1.4.0 public API.
        effective_port = validate_jupyter_port(port)
        effective_workspace = validate_jupyter_workspace(workspace)
        effective_python = validate_jupyter_python_path(python_path)

        created = not bool(box_id)
        spec: dict[str, Any] | None = None
        if created:
            effective_network = validate_jupyter_network(network)
            effective_cores = DEFAULT_JUPYTER_CORES if cores is None else int(cores)
            if isinstance(cores, bool) or effective_cores < 1:
                raise ValueError("cores must be a positive integer")
            effective_memory_mb = (
                DEFAULT_JUPYTER_MEMORY_MB if memory is None else parse_size_mib(memory)
            )
            effective_disk_mb = DEFAULT_JUPYTER_DISK_MB if disk is None else parse_size_mib(disk)

            spec = {
                "runtime": "sandbox-vm",
                "network": effective_network,
                "cpu": {
                    "vcpus": effective_cores,
                    "memory_mb": effective_memory_mb,
                },
                "disk_mb": effective_disk_mb,
                "life": (life or "").strip() or DEFAULT_JUPYTER_LIFE,
            }
            if accelerator:
                accel_req = parse_accelerator_spec(accelerator)
                if accel_req.get("class") == "mps":
                    raise ValueError("jupyter requires Linux; accelerator class=mps requires macOS")
                spec["accelerator"] = accel_req

        client = self._get_client()
        gateway_features = self._gateway_features(client)
        if spec is not None and "exposed_ports" in gateway_features:
            spec["exposed_ports"] = [
                {"port": effective_port, "name": "jupyter", "protocol": "http"}
            ]
        resolved_id: str | None = box_id
        try:
            if spec is not None:
                box: Mapping[str, Any] = client.create_sandbox(
                    spec,
                    name=(name or "").strip() or DEFAULT_JUPYTER_NAME,
                    idempotency_key=idempotency_key or None,
                )
                resolved_id = str(box.get("id", ""))
                if not resolved_id:
                    raise RSIBoxCLIError("sandbox response is missing its ID")
                if str(box.get("state", "")) != "running":
                    box = client.wait_until_running(
                        resolved_id,
                        timeout_s=max(float(self.timeout), 300.0),
                    )
            elif box_id:
                box = client.get_sandbox(box_id)
                resolved_id = str(box.get("id", ""))
                if resolved_id != box_id:
                    raise RSIBoxCLIError("sandbox response has invalid identity")
                if str(box.get("state", "")) in _PENDING_SANDBOX_STATES:
                    box = client.wait_until_running(
                        resolved_id,
                        timeout_s=max(float(self.timeout), 300.0),
                    )
            else:  # pragma: no cover - `created` is defined as `not box_id`
                raise RSIBoxCLIError("box_id is required to attach to an existing Box")

            self._validate_jupyter_box(box)
            token, reused = self._prepare_jupyter(
                client,
                resolved_id,
                port=effective_port,
                workspace=effective_workspace,
                no_install=no_install,
                python_path=effective_python,
            )
            forward = self._open_jupyter_forward(
                client, resolved_id, effective_port, gateway_features=gateway_features
            )
            try:
                base_url = forward.url
                ws_url = _http_to_ws_url(base_url)
                region_val = box.get("region")
                resolved_region = (
                    str(region_val).strip()
                    if isinstance(region_val, str) and region_val.strip()
                    else None
                )
                return JupyterConnectionInfo(
                    box_id=resolved_id,
                    url=base_url,
                    ws_url=ws_url,
                    token=token,
                    _forward=forward,
                    port=effective_port,
                    region=resolved_region,
                    workspace=effective_workspace,
                    python_path=effective_python,
                    created=created,
                    reused=reused,
                )
            except BaseException:
                with contextlib.suppress(Exception):
                    forward.close()
                raise
        except (
            RSIBoxCLIError,
            RsiboxAPIError,
            ExecWaitTimeout,
            httpx.HTTPError,
            TimeoutError,
            OSError,
            RuntimeError,
        ) as exc:
            wrapped = self._wrap_error(exc)
            if resolved_id and resolved_id not in str(wrapped):
                wrapped = RSIBoxCLIError(
                    f"box {resolved_id}: {wrapped}",
                    returncode=wrapped.returncode,
                    argv=wrapped.argv,
                    stderr=wrapped.stderr,
                    status=wrapped.status,
                    code=wrapped.code,
                )
            raise wrapped from exc

    # ---- Async methods (non-blocking wrappers around synchronous SDK calls) ----

    async def alist_boxes(
        self,
        *,
        states: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[BoxInfo]:
        return await asyncio.to_thread(self.list_boxes, states=states, limit=limit)

    async def aget_box(self, box_id: str) -> BoxInfo:
        return await asyncio.to_thread(self.get_box, box_id)

    async def astop_box(self, box_id: str) -> None:
        await asyncio.to_thread(self.stop_box, box_id)

    async def alist_projects(self) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.list_projects)

    async def aget_project_offers(self, project: str | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self.get_project_offers, project=project)

    async def alist_offers(self, project: str | None = None) -> list[OfferInfo]:
        return await asyncio.to_thread(self.list_offers, project=project)

    async def aupload_file(
        self,
        box_id: str,
        source: str | os.PathLike[str],
        destination: str,
        *,
        mode: str | int | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self.upload_file, box_id, source, destination, mode=mode)

    async def aupload(
        self,
        box_id: str,
        source: str,
        destination: str,
        *,
        mode: str | None = None,
    ) -> str:
        return await asyncio.to_thread(self.upload, box_id, source, destination, mode=mode)

    async def adownload_file(
        self,
        box_id: str,
        source: str,
        destination: str | os.PathLike[str] | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self.download_file, box_id, source, destination)

    async def adownload(
        self,
        box_id: str,
        source: str,
        destination: str | None = None,
    ) -> str:
        return await asyncio.to_thread(self.download, box_id, source, destination)

    async def agpu_status(self, box_id: str) -> str:
        return await asyncio.to_thread(self.gpu_status, box_id)

    async def aexec(
        self,
        box_id: str,
        cmd: Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        user: str | int | None = None,
        timeout_s: int | None = None,
        idempotency_key: str | None = None,
    ) -> RunResult:
        return await asyncio.to_thread(
            self.exec,
            box_id,
            cmd,
            cwd=cwd,
            env=env,
            user=user,
            timeout_s=timeout_s,
            idempotency_key=idempotency_key,
        )

    async def apackage_set(
        self,
        box_id: str,
        preset: str,
        *,
        timeout_s: int = 1800,
    ) -> RunResult:
        return await asyncio.to_thread(self.package_set, box_id, preset, timeout_s=timeout_s)

    async def astart_jupyter(
        self,
        box_id: str | None = None,
        *,
        accelerator: str | None = None,
        cores: int | None = None,
        memory: str | int | None = None,
        disk: str | int | None = None,
        life: str | None = None,
        name: str | None = None,
        region: str | None = None,
        network: str | None = None,
        idempotency_key: str | None = None,
        port: int | None = None,
        workspace: str | None = None,
        python_path: str | None = None,
        no_install: bool = False,
    ) -> JupyterConnectionInfo:
        lock = threading.Lock()
        cancelled = False
        result: JupyterConnectionInfo | None = None

        def start() -> JupyterConnectionInfo:
            nonlocal result
            conn = self.start_jupyter(
                box_id,
                accelerator=accelerator,
                cores=cores,
                memory=memory,
                disk=disk,
                life=life,
                name=name,
                region=region,
                network=network,
                idempotency_key=idempotency_key,
                port=port,
                workspace=workspace,
                python_path=python_path,
                no_install=no_install,
            )
            with lock:
                if not cancelled:
                    result = conn
                    return conn
            conn.close()
            return conn

        try:
            return await asyncio.to_thread(start)
        except asyncio.CancelledError:
            with lock:
                cancelled = True
                conn = result
            if conn is not None:
                await conn.aclose()
            raise
