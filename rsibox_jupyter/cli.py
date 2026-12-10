"""Subprocess wrapper around the `rsibox` CLI with typed models and strict token redaction."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

REDACTED = "***REDACTED***"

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
    """Raised when invoking the `rsibox` CLI fails or returns invalid output."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        argv: Sequence[str] = (),
        stderr: str = "",
        secrets: Iterable[str] = (),
    ) -> None:
        safe_message = redact_secrets(message, secrets)
        safe_stderr = redact_secrets(stderr, secrets)
        self.returncode = returncode
        self.argv = tuple(redact_secrets(arg, secrets) for arg in argv)
        self.stderr = safe_stderr
        super().__init__(safe_message)


@dataclass(frozen=True, slots=True)
class TunnelInfo:
    """Public TLS ingress endpoint exposed by a running RSIBox sandbox."""

    port: int
    host: str
    tls_port: int = 443

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TunnelInfo:
        return cls(
            port=int(data["port"]),
            host=str(data["host"]),
            tls_port=int(data.get("tls_port", 443)),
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
    def from_dict(cls, data: dict[str, Any]) -> AcceleratorInfo:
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
    def from_dict(cls, data: dict[str, Any]) -> BoxInfo:
        spec = data.get("spec") if isinstance(data.get("spec"), dict) else {}
        raw_accel = spec.get("accelerator") or data.get("accelerator")
        accelerator: AcceleratorInfo | None = None
        if isinstance(raw_accel, dict):
            accelerator = AcceleratorInfo.from_dict(raw_accel)
        elif isinstance(raw_accel, str) and raw_accel.strip():
            accelerator = AcceleratorInfo(model=raw_accel.strip())

        raw_tunnels = data.get("tunnels") or []
        tunnels = tuple(
            TunnelInfo.from_dict(item) for item in raw_tunnels if isinstance(item, dict)
        )

        region_val = data.get("region")
        region = str(region_val) if isinstance(region_val, str) and region_val.strip() else None

        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            state=str(data.get("state", "")),
            project_id=str(data.get("project_id", "")),
            region=region,
            node_id=str(data["node_id"]) if data.get("node_id") else None,
            cores=int(spec["cores"]) if spec.get("cores") is not None else None,
            memory_mb=int(spec["memory_mb"]) if spec.get("memory_mb") is not None else None,
            disk_mb=int(spec["disk_mb"]) if spec.get("disk_mb") is not None else None,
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
    def from_dict(cls, data: dict[str, Any]) -> OfferInfo:
        region_val = data.get("region")
        region = str(region_val) if isinstance(region_val, str) and region_val.strip() else None
        gpu_model = data.get("gpu_model") or data.get("model")
        accelerator = data.get("accelerator")
        if accelerator is None and gpu_model:
            count = int(data.get("gpu_count", 1) or 1)
            accelerator = f"{gpu_model}:{count}"
        return cls(
            id=str(data.get("id") or data.get("slug") or data.get("name") or ""),
            name=str(data.get("name") or data.get("id") or ""),
            accelerator=str(accelerator) if accelerator else None,
            gpu_model=str(gpu_model) if gpu_model else None,
            gpu_count=int(data.get("gpu_count", 0) or 0),
            cores=int(data["cores"]) if data.get("cores") is not None else None,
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


@dataclass(frozen=True, slots=True)
class JupyterConnectionInfo:
    """Connection metadata returned by `rsibox jupyter [BOX_ID] --json --no-browser`."""

    box_id: str
    url: str
    ws_url: str
    token: str = field(repr=False)
    tunnel_host: str = ""
    port: int = 8888
    region: str | None = None
    workspace: str = "/root/workspace"
    created: bool = False

    def __repr__(self) -> str:
        return (
            f"JupyterConnectionInfo(box_id={self.box_id!r}, url={self.url!r}, "
            f"ws_url={self.ws_url!r}, token={REDACTED!r}, tunnel_host={self.tunnel_host!r}, "
            f"port={self.port!r}, region={self.region!r}, workspace={self.workspace!r}, "
            f"created={self.created!r})"
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JupyterConnectionInfo:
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
                "rsibox jupyter --json response is missing required connection fields "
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
            port=int(data.get("port", 8888)),
            region=region,
            workspace=str(data.get("workspace", "/root/workspace")),
            created=bool(data.get("created", False)),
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
        }
        if self.region is not None:
            out["region"] = self.region
        return out


class RSIBoxCLI:
    """Thin, typed wrapper over the local `rsibox` CLI binary.

    Never hardcodes any control plane URL or tunnel domain; all authentication,
    profile selection, project slug, and routing are inherited from `rsibox`.
    """

    def __init__(
        self,
        executable: str = "rsibox",
        *,
        project: str | None = None,
        timeout: float = 180.0,
    ) -> None:
        self.executable = executable
        self.project = project
        self.timeout = timeout

    def _base_argv(self) -> list[str]:
        argv = [self.executable]
        if self.project:
            argv.extend(["--project", self.project])
        return argv

    def build_list_boxes_argv(
        self,
        *,
        states: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[str]:
        argv = [*self._base_argv(), "box", "ls", "--json"]
        if limit is not None:
            argv.extend(["--limit", str(limit)])
        if states:
            for state in states:
                argv.extend(["--state", state])
        return argv

    def build_get_box_argv(self, box_id: str) -> list[str]:
        return [*self._base_argv(), "box", "get", box_id, "--json"]

    def build_stop_box_argv(self, box_id: str) -> list[str]:
        return [*self._base_argv(), "box", "stop", box_id]

    def build_upload_argv(
        self,
        box_id: str,
        source: str,
        destination: str,
        *,
        mode: str | None = None,
    ) -> list[str]:
        argv = [*self._base_argv(), "box", "upload", box_id, source, destination]
        if mode is not None:
            argv.extend(["--mode", mode])
        return argv

    def build_download_argv(
        self,
        box_id: str,
        source: str,
        destination: str | None = None,
    ) -> list[str]:
        argv = [*self._base_argv(), "box", "download", box_id, source]
        if destination is not None:
            argv.append(destination)
        return argv

    def build_gpu_argv(self, box_id: str) -> list[str]:
        return [*self._base_argv(), "box", "gpu", box_id]

    def build_list_offers_argv(self) -> list[str]:
        return [*self._base_argv(), "project", "offers", "--json"]

    def build_start_jupyter_argv(
        self,
        box_id: str | None = None,
        *,
        accelerator: str | None = None,
        cores: int | None = None,
        memory: str | None = None,
        disk: str | None = None,
        life: str | None = None,
        name: str | None = None,
        region: str | None = None,
        allow_cidrs: Sequence[str] | None = None,
        idempotency_key: str | None = None,
        port: int | None = None,
        workspace: str | None = None,
        no_install: bool = False,
    ) -> list[str]:
        argv = [*self._base_argv(), "jupyter"]
        if box_id:
            argv.append(box_id)
        else:
            if name:
                argv.extend(["--name", name])
            if accelerator:
                argv.extend(["--accelerator", accelerator])
            if cores is not None:
                argv.extend(["--cores", str(cores)])
            if memory:
                argv.extend(["--memory", memory])
            if disk:
                argv.extend(["--disk", disk])
            if life:
                argv.extend(["--life", life])
            if region:
                argv.extend(["--region", region])
            if allow_cidrs:
                for cidr in allow_cidrs:
                    argv.extend(["--allow-cidr", cidr])
            if idempotency_key:
                argv.extend(["--idempotency-key", idempotency_key])

        if port is not None:
            argv.extend(["--port", str(port)])
        if workspace:
            argv.extend(["--workspace", workspace])
        if no_install:
            argv.append("--no-install")
        argv.extend(["--json", "--no-browser"])
        return argv

    def _run_sync(self, argv: Sequence[str], *, timeout: float | None = None) -> str:
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            proc = subprocess.run(
                list(argv),
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RSIBoxCLIError(
                f"RSIBox CLI executable {self.executable!r} was not found on PATH.",
                argv=argv,
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RSIBoxCLIError(
                f"RSIBox CLI command timed out after {effective_timeout:.1f}s.",
                argv=argv,
                stderr=str(exc.stderr or ""),
            ) from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RSIBoxCLIError(
                f"rsibox CLI exited with code {proc.returncode}: {detail}",
                returncode=proc.returncode,
                argv=argv,
                stderr=proc.stderr or "",
            )
        return proc.stdout

    async def _run_async(self, argv: Sequence[str]) -> str:
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise RSIBoxCLIError(
                f"RSIBox CLI executable {self.executable!r} was not found on PATH.",
                argv=argv,
            ) from exc

        try:
            async with asyncio.timeout(self.timeout):
                stdout_b, stderr_b = await proc.communicate()
        except TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise RSIBoxCLIError(
                f"RSIBox CLI command timed out after {self.timeout:.1f}s.",
                argv=argv,
            ) from exc

        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            detail = (stderr or stdout).strip()
            raise RSIBoxCLIError(
                f"rsibox CLI exited with code {proc.returncode}: {detail}",
                returncode=proc.returncode,
                argv=argv,
                stderr=stderr,
            )
        return stdout

    @staticmethod
    def _parse_json(raw: str, argv: Sequence[str]) -> Any:
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RSIBoxCLIError(
                f"rsibox CLI returned invalid JSON: {exc.msg}",
                argv=argv,
                stderr=raw,
            ) from exc

    @staticmethod
    def _extract_list(payload: Any, keys: tuple[str, ...]) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            for key in keys:
                val = payload.get(key)
                if isinstance(val, list):
                    return [item for item in val if isinstance(item, dict)]
        return []

    # ---- Synchronous methods ----

    def list_boxes(
        self,
        *,
        states: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[BoxInfo]:
        argv = self.build_list_boxes_argv(states=states, limit=limit)
        payload = self._parse_json(self._run_sync(argv), argv)
        items = self._extract_list(payload, ("items", "sandboxes", "boxes"))
        return [BoxInfo.from_dict(item) for item in items]

    def get_box(self, box_id: str) -> BoxInfo:
        argv = self.build_get_box_argv(box_id)
        payload = self._parse_json(self._run_sync(argv), argv)
        if not isinstance(payload, dict):
            raise RSIBoxCLIError("rsibox box get returned a non-object JSON payload", argv=argv)
        return BoxInfo.from_dict(payload)

    def stop_box(self, box_id: str) -> None:
        argv = self.build_stop_box_argv(box_id)
        self._run_sync(argv)

    def upload(
        self,
        box_id: str,
        source: str,
        destination: str,
        *,
        mode: str | None = None,
    ) -> str:
        argv = self.build_upload_argv(box_id, source, destination, mode=mode)
        return self._run_sync(argv).strip()

    def download(
        self,
        box_id: str,
        source: str,
        destination: str | None = None,
    ) -> str:
        argv = self.build_download_argv(box_id, source, destination)
        return self._run_sync(argv).strip()

    def gpu_status(self, box_id: str) -> str:
        argv = self.build_gpu_argv(box_id)
        return self._run_sync(argv).strip()

    def list_offers(self) -> list[OfferInfo]:
        argv = self.build_list_offers_argv()
        payload = self._parse_json(self._run_sync(argv), argv)
        items = self._extract_list(payload, ("offers", "items", "accelerators"))
        return [OfferInfo.from_dict(item) for item in items]

    def start_jupyter(
        self,
        box_id: str | None = None,
        *,
        accelerator: str | None = None,
        cores: int | None = None,
        memory: str | None = None,
        disk: str | None = None,
        life: str | None = None,
        name: str | None = None,
        region: str | None = None,
        allow_cidrs: Sequence[str] | None = None,
        idempotency_key: str | None = None,
        port: int | None = None,
        workspace: str | None = None,
        no_install: bool = False,
    ) -> JupyterConnectionInfo:
        argv = self.build_start_jupyter_argv(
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
        payload = self._parse_json(self._run_sync(argv), argv)
        if not isinstance(payload, dict):
            raise RSIBoxCLIError("rsibox jupyter returned a non-object JSON payload", argv=argv)
        return JupyterConnectionInfo.from_dict(payload)

    # ---- Async methods ----

    async def alist_boxes(
        self,
        *,
        states: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[BoxInfo]:
        argv = self.build_list_boxes_argv(states=states, limit=limit)
        payload = self._parse_json(await self._run_async(argv), argv)
        items = self._extract_list(payload, ("items", "sandboxes", "boxes"))
        return [BoxInfo.from_dict(item) for item in items]

    async def aget_box(self, box_id: str) -> BoxInfo:
        argv = self.build_get_box_argv(box_id)
        payload = self._parse_json(await self._run_async(argv), argv)
        if not isinstance(payload, dict):
            raise RSIBoxCLIError("rsibox box get returned a non-object JSON payload", argv=argv)
        return BoxInfo.from_dict(payload)

    async def astop_box(self, box_id: str) -> None:
        argv = self.build_stop_box_argv(box_id)
        await self._run_async(argv)

    async def aupload(
        self,
        box_id: str,
        source: str,
        destination: str,
        *,
        mode: str | None = None,
    ) -> str:
        argv = self.build_upload_argv(box_id, source, destination, mode=mode)
        return (await self._run_async(argv)).strip()

    async def adownload(
        self,
        box_id: str,
        source: str,
        destination: str | None = None,
    ) -> str:
        argv = self.build_download_argv(box_id, source, destination)
        return (await self._run_async(argv)).strip()

    async def agpu_status(self, box_id: str) -> str:
        argv = self.build_gpu_argv(box_id)
        return (await self._run_async(argv)).strip()

    async def alist_offers(self) -> list[OfferInfo]:
        argv = self.build_list_offers_argv()
        payload = self._parse_json(await self._run_async(argv), argv)
        items = self._extract_list(payload, ("offers", "items", "accelerators"))
        return [OfferInfo.from_dict(item) for item in items]

    async def astart_jupyter(
        self,
        box_id: str | None = None,
        *,
        accelerator: str | None = None,
        cores: int | None = None,
        memory: str | None = None,
        disk: str | None = None,
        life: str | None = None,
        name: str | None = None,
        region: str | None = None,
        allow_cidrs: Sequence[str] | None = None,
        idempotency_key: str | None = None,
        port: int | None = None,
        workspace: str | None = None,
        no_install: bool = False,
    ) -> JupyterConnectionInfo:
        argv = self.build_start_jupyter_argv(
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
        payload = self._parse_json(await self._run_async(argv), argv)
        if not isinstance(payload, dict):
            raise RSIBoxCLIError("rsibox jupyter returned a non-object JSON payload", argv=argv)
        return JupyterConnectionInfo.from_dict(payload)
