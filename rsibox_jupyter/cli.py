"""Typed RSIBox Python SDK client wrapper, guest Jupyter bootstrap, and secret redaction."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.resources
import ipaddress
import json
import math
import os
import posixpath
import re
import tempfile
import time
import urllib.error
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, cast

from rsibox import ExecWaitTimeout, RsiboxAPIError, RsiboxClient, RunResult, upload_local_file

REDACTED = "***REDACTED***"

DEFAULT_JUPYTER_PORT = 8888
DEFAULT_JUPYTER_WORKSPACE = "/root/workspace"
DEFAULT_JUPYTER_NAME = "jupyter"
DEFAULT_JUPYTER_CORES = 2
DEFAULT_JUPYTER_MEMORY_MB = 4096
DEFAULT_JUPYTER_DISK_MB = 51200
DEFAULT_JUPYTER_LIFE = "24h"
DEFAULT_JUPYTER_ALLOW_CIDRS: tuple[str, ...] = ("0.0.0.0/0",)
INGRESS_TLS_PORT = 443
MAX_INGRESS_ALLOW_CIDRS = 16
JUPYTER_TUNNEL_WAIT_MAX_S = 15.0
JUPYTER_TUNNEL_POLL_DELAY_S = 0.5
JUPYTER_BOOTSTRAP_TIMEOUT_S = 600
JUPYTER_READY_PREFIX = "RSIBOX_JUPYTER_READY "
_MAX_READY_LINE_LEN = 64 * 1024

_PENDING_SANDBOX_STATES = frozenset({"requested", "queued", "scheduled", "creating"})
_VALID_ACCELERATOR_CLASSES = frozenset({"cuda", "rocm", "xpu", "mps"})
_JUPYTER_TOKEN_RE = re.compile(r"^[0-9a-f]{64}$")
_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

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


def normalize_allow_cidrs(cidrs: Sequence[str] | None) -> list[str]:
    """Validate and canonicalize IPv4 ingress allow-list CIDRs."""
    raw_list = list(cidrs) if cidrs else list(DEFAULT_JUPYTER_ALLOW_CIDRS)
    if len(raw_list) > MAX_INGRESS_ALLOW_CIDRS:
        raise ValueError(f"allow_cidrs must contain at most {MAX_INGRESS_ALLOW_CIDRS} IPv4 CIDRs")
    networks: list[ipaddress.IPv4Network] = []
    for entry in raw_list:
        try:
            net = ipaddress.IPv4Network(str(entry).strip(), strict=False)
        except ValueError as exc:
            raise ValueError(
                f"allow_cidrs entry {entry!r} must be an IPv4 CIDR such as 203.0.113.7/32"
            ) from exc
        networks.append(net)
    networks.sort(key=lambda n: (int(n.network_address), n.prefixlen))
    canonical: list[str] = []
    for net in networks:
        s = str(net)
        if not canonical or canonical[-1] != s:
            canonical.append(s)
    return canonical


def validate_jupyter_port(port: int | None) -> int:
    """Validate and normalize the guest loopback Jupyter TCP port."""
    effective = DEFAULT_JUPYTER_PORT if port is None else int(port)
    if isinstance(port, bool) or effective < 1 or effective > 65535:
        raise ValueError("port must be between 1 and 65535")
    return effective


def validate_jupyter_workspace(workspace: str | None) -> str:
    """Validate and clean the absolute POSIX workspace path inside the sandbox."""
    if workspace is None or workspace == "":
        return DEFAULT_JUPYTER_WORKSPACE
    if any(ch in workspace for ch in ("\\", "\x00", "\r", "\n")):
        raise ValueError("workspace must be a clean absolute POSIX path")
    cleaned = posixpath.normpath(workspace)
    if not cleaned.startswith("/"):
        raise ValueError("workspace must be an absolute POSIX path")
    return cleaned


def valid_tunnel_host(host: str) -> bool:
    """Return True iff ``host`` is a lowercase multi-label DNS name without trailing dot."""
    if not host or len(host) > 253 or host != host.lower():
        return False
    labels = host.split(".")
    return len(labels) >= 2 and all(_HOST_LABEL_RE.fullmatch(label) for label in labels)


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
class TunnelInfo:
    """Public TLS ingress endpoint exposed by a running RSIBox sandbox."""

    port: int
    host: str
    tls_port: int = INGRESS_TLS_PORT

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TunnelInfo:
        return cls(
            port=int(data["port"]),
            host=str(data["host"]),
            tls_port=int(data.get("tls_port", INGRESS_TLS_PORT)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "port": self.port,
            "host": self.host,
            "tls_port": self.tls_port,
        }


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
    tunnels: tuple[TunnelInfo, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BoxInfo:
        raw_spec = data.get("spec")
        spec = raw_spec if isinstance(raw_spec, Mapping) else {}
        raw_cpu = spec.get("cpu")
        cpu = raw_cpu if isinstance(raw_cpu, Mapping) else {}
        raw_accel = spec.get("accelerator") or data.get("accelerator")
        accelerator: AcceleratorInfo | None = None
        if isinstance(raw_accel, Mapping):
            accelerator = AcceleratorInfo.from_dict(raw_accel)
        elif isinstance(raw_accel, str) and raw_accel.strip():
            accelerator = AcceleratorInfo(model=raw_accel.strip())

        raw_tunnels = data.get("tunnels") or []
        tunnels = tuple(
            TunnelInfo.from_dict(item) for item in raw_tunnels if isinstance(item, Mapping)
        )

        region_val = data.get("region")
        region = str(region_val) if isinstance(region_val, str) and region_val.strip() else None

        raw_cores = cpu.get("vcpus") if cpu.get("vcpus") is not None else spec.get("cores")
        raw_memory = (
            cpu.get("memory_mb") if cpu.get("memory_mb") is not None else spec.get("memory_mb")
        )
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
            tunnels=tunnels,
            raw=dict(data),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "state": self.state,
            "project_id": self.project_id,
            "tunnels": [t.to_dict() for t in self.tunnels],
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

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OfferInfo:
        region_val = data.get("region")
        region = str(region_val) if isinstance(region_val, str) and region_val.strip() else None
        gpu_model = data.get("gpu_model") or data.get("model")
        accelerator = data.get("accelerator")
        if accelerator is None and gpu_model:
            count = int(data.get("gpu_count", 1) or 1)
            accelerator = f"{gpu_model}:{count}"
        raw_cores = data.get("cores") if data.get("cores") is not None else data.get("vcpus")
        return cls(
            id=str(data.get("id") or data.get("slug") or data.get("name") or ""),
            name=str(data.get("name") or data.get("id") or ""),
            accelerator=str(accelerator) if accelerator else None,
            gpu_model=str(gpu_model) if gpu_model else None,
            gpu_count=int(data.get("gpu_count", 0) or 0),
            cores=int(raw_cores) if raw_cores is not None else None,
            memory_mb=int(data["memory_mb"]) if data.get("memory_mb") is not None else None,
            disk_mb=int(data["disk_mb"]) if data.get("disk_mb") is not None else None,
            region=region,
            available=bool(data.get("available", True)),
            raw=dict(data),
        )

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
    for key in ("offers", "items", "accelerators"):
        val = payload.get(key)
        if isinstance(val, list):
            return [OfferInfo.from_dict(item) for item in val if isinstance(item, Mapping)]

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
    tunnel_host: str = ""
    port: int = DEFAULT_JUPYTER_PORT
    region: str | None = None
    workspace: str = DEFAULT_JUPYTER_WORKSPACE
    created: bool = False
    reused: bool = False

    def __repr__(self) -> str:
        return (
            f"JupyterConnectionInfo(box_id={self.box_id!r}, url={self.url!r}, "
            f"ws_url={self.ws_url!r}, token={REDACTED!r}, tunnel_host={self.tunnel_host!r}, "
            f"port={self.port!r}, region={self.region!r}, workspace={self.workspace!r}, "
            f"created={self.created!r}, reused={self.reused!r})"
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JupyterConnectionInfo:
        url = str(data.get("url", "")).rstrip("/")
        ws_url = str(data.get("ws_url", "")).rstrip("/")
        if not ws_url and url:
            if url.startswith("https://"):
                ws_url = "wss://" + url.removeprefix("https://")
            elif url.startswith("http://"):
                ws_url = "ws://" + url.removeprefix("http://")
        token = str(data.get("token", ""))
        box_id = str(data.get("box_id", ""))
        if not box_id or not url or not ws_url or not token:
            raise RSIBoxCLIError(
                "Jupyter connection response is missing required fields "
                "(box_id, url, ws_url, token)",
                secrets=(token,),
            )
        region_val = data.get("region")
        region = str(region_val) if isinstance(region_val, str) and region_val.strip() else None
        return cls(
            box_id=box_id,
            url=url,
            ws_url=ws_url,
            token=token,
            tunnel_host=str(data.get("tunnel_host", "")),
            port=int(data.get("port", DEFAULT_JUPYTER_PORT)),
            region=region,
            workspace=str(data.get("workspace", DEFAULT_JUPYTER_WORKSPACE)),
            created=bool(data.get("created", False)),
            reused=bool(data.get("reused", False)),
        )

    def auth_headers(self) -> dict[str, str]:
        """Return HTTP/WebSocket Authorization headers (never query parameters)."""
        return {"Authorization": f"token {self.token}"}

    def to_public_dict(self) -> dict[str, Any]:
        """Return a token-free dictionary safe to log or return to browser UI."""
        out: dict[str, Any] = {
            "box_id": self.box_id,
            "url": self.url,
            "ws_url": self.ws_url,
            "tunnel_host": self.tunnel_host,
            "port": self.port,
            "workspace": self.workspace,
            "created": self.created,
            "reused": self.reused,
        }
        if self.region is not None:
            out["region"] = self.region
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
        tunnel_wait_max_s: float = JUPYTER_TUNNEL_WAIT_MAX_S,
        tunnel_poll_delay_s: float = JUPYTER_TUNNEL_POLL_DELAY_S,
        client_factory: Callable[..., RsiboxClient] | None = None,
    ) -> None:
        self._client = client
        self.base_url = base_url
        self._api_key = api_key
        self.project = project
        self.timeout = timeout
        self.tunnel_wait_max_s = tunnel_wait_max_s
        self.tunnel_poll_delay_s = tunnel_poll_delay_s
        self._client_factory = client_factory or RsiboxClient

    def _get_client(self) -> RsiboxClient:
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
        network = str(box.get("network", ""))
        if network != "gateway":
            raise RSIBoxCLIError("jupyter requires gateway networking for TLS ingress")

    @staticmethod
    def _find_jupyter_tunnel(box: Mapping[str, Any], port: int) -> Mapping[str, Any] | None:
        tunnels = box.get("tunnels")
        if not isinstance(tunnels, list):
            return None
        for tunnel in tunnels:
            if not isinstance(tunnel, Mapping):
                continue
            if int(tunnel.get("port", 0)) != port:
                continue
            host = str(tunnel.get("host", ""))
            if not valid_tunnel_host(host):
                raise RSIBoxCLIError(f"invalid tunnel host {host!r} for port {port}")
            return tunnel
        return None

    def _resolve_jupyter_tunnel(
        self,
        client: RsiboxClient,
        box: Mapping[str, Any],
        port: int,
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        found = self._find_jupyter_tunnel(box, port)
        if found is not None:
            return found, box

        raw_spec = box.get("spec")
        spec = raw_spec if isinstance(raw_spec, Mapping) else {}
        ingress = spec.get("ingress") if isinstance(spec.get("ingress"), Mapping) else None
        ingress_ports = ingress.get("ports") if isinstance(ingress, Mapping) else None
        box_id = str(box.get("id", ""))
        if not isinstance(ingress_ports, list) or port not in ingress_ports:
            raise RSIBoxCLIError(
                f"box {box_id} does not expose ingress port {port}; "
                f"create a Box with ingress port {port} (or launch without box_id)"
            )

        deadline = time.monotonic() + max(0.0, float(self.tunnel_wait_max_s))
        current: Mapping[str, Any] = box
        while time.monotonic() < deadline:
            if self.tunnel_poll_delay_s > 0:
                time.sleep(min(self.tunnel_poll_delay_s, max(0.0, deadline - time.monotonic())))
            refreshed = client.get_sandbox(box_id)
            if refreshed.get("id") != box_id:
                raise RSIBoxCLIError("sandbox response has invalid identity")
            current = refreshed
            if str(current.get("state", "")) != "running":
                raise RSIBoxCLIError(
                    f"box is {current.get('state')}; jupyter requires a running Box"
                )
            found = self._find_jupyter_tunnel(current, port)
            if found is not None:
                return found, current

        raise RSIBoxCLIError(
            f"box {box_id} configures ingress port {port}, but its tunnel hostname "
            "is not available yet; retry shortly"
        )

    @staticmethod
    def _jupyter_endpoint_urls(tunnel: Mapping[str, Any]) -> tuple[str, str]:
        host = str(tunnel["host"])
        tls_port = int(tunnel.get("tls_port") or INGRESS_TLS_PORT)
        authority = f"{host}:{tls_port}" if tls_port not in (0, INGRESS_TLS_PORT) else host
        return f"https://{authority}", f"wss://{authority}"

    def _prepare_jupyter(
        self,
        client: RsiboxClient,
        box_id: str,
        *,
        port: int,
        workspace: str,
        no_install: bool,
    ) -> tuple[str, bool]:
        install_mode = "no-install" if no_install else "auto"
        script = load_jupyter_remote_script()
        result = client.run(
            box_id,
            ["sh", "-c", script, "rsibox-jupyter", str(port), workspace, install_mode],
            cwd="/",
            env={"HOME": "/root", "NO_COLOR": "1"},
            user="root",
            timeout_s=JUPYTER_BOOTSTRAP_TIMEOUT_S,
        )
        if result.exit_code != 0 or result.state not in {"done", "succeeded"}:
            detail = (result.stderr or result.stdout or "").strip()
            code_part = (
                f"exited with code {result.exit_code}"
                if result.exit_code is not None
                else f"ended in state {result.state!r}"
            )
            msg = f"jupyter bootstrap {code_part}"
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
        except (RsiboxAPIError, urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            raise self._wrap_error(exc) from exc
        items = resp.get("items") or []
        return [BoxInfo.from_dict(item) for item in items if isinstance(item, Mapping)]

    def get_box(self, box_id: str) -> BoxInfo:
        client = self._get_client()
        try:
            payload = client.get_sandbox(box_id)
        except (RsiboxAPIError, urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            raise self._wrap_error(exc) from exc
        if not isinstance(payload, Mapping):
            raise RSIBoxCLIError("get_sandbox returned a non-object response")
        return BoxInfo.from_dict(payload)

    def stop_box(self, box_id: str) -> None:
        client = self._get_client()
        try:
            client.stop_sandbox(box_id)
        except (RsiboxAPIError, urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            raise self._wrap_error(exc) from exc

    def list_projects(self) -> list[dict[str, Any]]:
        client = self._get_client()
        try:
            resp = client.list_projects()
        except (RsiboxAPIError, urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            raise self._wrap_error(exc) from exc
        return [dict(item) for item in (resp.get("items") or []) if isinstance(item, Mapping)]

    def get_project_offers(self, project: str | None = None) -> dict[str, Any]:
        client = self._get_client()
        try:
            slug = self._resolve_project_slug(client, project)
            resp = client.get_project_offers(slug)
        except (RsiboxAPIError, urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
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
            urllib.error.URLError,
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
            urllib.error.URLError,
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
        except (RsiboxAPIError, urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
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
            urllib.error.URLError,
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
            urllib.error.URLError,
            TimeoutError,
            OSError,
            RuntimeError,
        ) as exc:
            raise self._wrap_error(exc) from exc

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
        allow_cidrs: Sequence[str] | None = None,
        idempotency_key: str | None = None,
        port: int | None = None,
        workspace: str | None = None,
        no_install: bool = False,
    ) -> JupyterConnectionInfo:
        """Create or attach to a Linux RSIBox sandbox and bootstrap headless ``jupyter-server``."""
        _ = region  # Placement region is server-assigned metadata in the 1.4.0 public API.
        effective_port = validate_jupyter_port(port)
        effective_workspace = validate_jupyter_workspace(workspace)

        created = not bool(box_id)
        spec: dict[str, Any] | None = None
        if created:
            effective_cores = DEFAULT_JUPYTER_CORES if cores is None else int(cores)
            if isinstance(cores, bool) or effective_cores < 1:
                raise ValueError("cores must be a positive integer")
            effective_memory_mb = (
                DEFAULT_JUPYTER_MEMORY_MB if memory is None else parse_size_mib(memory)
            )
            effective_disk_mb = DEFAULT_JUPYTER_DISK_MB if disk is None else parse_size_mib(disk)
            effective_cidrs = normalize_allow_cidrs(allow_cidrs)

            spec = {
                "runtime": "sandbox-vm",
                "network": "gateway",
                "cpu": {
                    "vcpus": effective_cores,
                    "memory_mb": effective_memory_mb,
                },
                "disk_mb": effective_disk_mb,
                "life": (life or "").strip() or DEFAULT_JUPYTER_LIFE,
                "ingress": {
                    "ports": [effective_port],
                    "allow_cidrs": effective_cidrs,
                },
            }
            if accelerator:
                accel_req = parse_accelerator_spec(accelerator)
                if accel_req.get("class") == "mps":
                    raise ValueError("jupyter requires Linux; accelerator class=mps requires macOS")
                spec["accelerator"] = accel_req

        client = self._get_client()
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
            tunnel, box = self._resolve_jupyter_tunnel(client, box, effective_port)
            token, reused = self._prepare_jupyter(
                client,
                resolved_id,
                port=effective_port,
                workspace=effective_workspace,
                no_install=no_install,
            )
        except (
            RSIBoxCLIError,
            RsiboxAPIError,
            ExecWaitTimeout,
            urllib.error.URLError,
            TimeoutError,
            OSError,
            RuntimeError,
        ) as exc:
            raise self._wrap_error(exc) from exc

        base_url, ws_url = self._jupyter_endpoint_urls(tunnel)
        region_val = box.get("region")
        resolved_region = (
            str(region_val).strip() if isinstance(region_val, str) and region_val.strip() else None
        )
        return JupyterConnectionInfo(
            box_id=resolved_id,
            url=base_url,
            ws_url=ws_url,
            token=token,
            tunnel_host=str(tunnel["host"]),
            port=effective_port,
            region=resolved_region,
            workspace=effective_workspace,
            created=created,
            reused=reused,
        )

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
        allow_cidrs: Sequence[str] | None = None,
        idempotency_key: str | None = None,
        port: int | None = None,
        workspace: str | None = None,
        no_install: bool = False,
    ) -> JupyterConnectionInfo:
        return await asyncio.to_thread(
            self.start_jupyter,
            box_id,
            accelerator=accelerator,
            cores=cores,
            memory=memory,
            disk=disk,
            life=life,
            name=name,
            region=region,
            allow_cidrs=allow_cidrs,
            idempotency_key=idempotency_key,
            port=port,
            workspace=workspace,
            no_install=no_install,
        )
