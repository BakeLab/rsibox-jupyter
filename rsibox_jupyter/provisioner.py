"""Jupyter ``KernelProvisionerBase`` implementation for remote RSIBox GPU sandboxes."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import secrets
import signal
from typing import Any, cast
from urllib.parse import quote

import httpx
from jupyter_client.connect import KernelConnectionInfo
from jupyter_client.provisioning.provisioner_base import KernelProvisionerBase
from traitlets import Bool, Float, Int, Unicode

from rsibox_jupyter.cli import JupyterConnectionInfo, RSIBoxCLI, redact_secrets
from rsibox_jupyter.zmq_ws_bridge import ZmqWsBridge, allocate_loopback_ports

logger = logging.getLogger(__name__)


def env_bool(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _extract_port(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 0


def kernel_api_url(base_url: str, kernel_id: str, suffix: str = "") -> str:
    """Build ``{base}/api/kernels/{id}{suffix}`` with the kernel ID safely path-encoded."""
    return f"{base_url.rstrip('/')}/api/kernels/{quote(kernel_id, safe='')}{suffix}"


class RSIBoxKernelProvisioner(KernelProvisionerBase):
    """Provision remote Jupyter kernels running inside RSIBox GPU/CPU sandboxes.

    Connects local Jupyter clients (JupyterLab 4, Notebook 7+, console, nbconvert,
    papermill) to the remote kernel via a local 5-socket loopback ZMQ <-> single
    authenticated WebSocket bridge.
    """

    box_id = Unicode("", allow_none=True).tag(config=True)
    accelerator = Unicode("", allow_none=True).tag(config=True)
    cores = Int(0).tag(config=True)
    memory = Unicode("", allow_none=True).tag(config=True)
    disk = Unicode("", allow_none=True).tag(config=True)
    life = Unicode("", allow_none=True).tag(config=True)
    box_name = Unicode("", allow_none=True).tag(config=True)
    region = Unicode("", allow_none=True).tag(config=True)
    network = Unicode("", allow_none=True).tag(config=True)
    workspace = Unicode("/root/workspace").tag(config=True)
    python_path = Unicode("", allow_none=True).tag(config=True)
    port = Int(8888).tag(config=True)
    no_install = Bool(False).tag(config=True)
    remote_kernel_name = Unicode("python3").tag(config=True)
    remote_kernel_id = Unicode("", allow_none=True).tag(config=True)
    auto_stop_on_shutdown = Bool(False).tag(config=True)
    project = Unicode("", allow_none=True).tag(config=True)
    base_url = Unicode("", allow_none=True).tag(config=True)
    ping_interval = Float(30.0).tag(config=True)
    ping_timeout = Float(20.0).tag(config=True)
    reconnect_base_delay = Float(0.5).tag(config=True)
    reconnect_max_delay = Float(30.0).tag(config=True)
    connect_timeout = Float(30.0).tag(config=True)

    def __init__(self, *, cli: RSIBoxCLI | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._cli = cli
        self._owns_cli = cli is None
        self._conn: JupyterConnectionInfo | None = None
        self._active_remote_kernel_id: str | None = None
        self._created_remote_kernel = False
        self._bridge: ZmqWsBridge | None = None
        self._http: httpx.AsyncClient | None = None
        self._exit_code: int | None = None

    def _get_cli(self) -> RSIBoxCLI:
        if self._cli is None:
            project = self.project or os.environ.get("RSIBOX_PROJECT") or None
            base_url = self.base_url or os.environ.get("RSIBOX_API_URL") or None
            self._cli = RSIBoxCLI(base_url=base_url, project=project)
        return self._cli

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=self.connect_timeout)
        return self._http

    @property
    def connection(self) -> JupyterConnectionInfo | None:
        """Current RSIBox Jupyter connection info (token is redacted in repr)."""
        return self._conn

    @property
    def active_remote_kernel_id(self) -> str | None:
        """Remote Jupyter Server kernel UUID managed by this provisioner."""
        return self._active_remote_kernel_id

    @property
    def bridge(self) -> ZmqWsBridge | None:
        """Active local ZMQ <-> remote WebSocket bridge."""
        return self._bridge

    @property
    def has_process(self) -> bool:
        return self._bridge is not None and self._bridge.is_running

    def _effective_box_id(self) -> str | None:
        if self._conn is not None:
            return self._conn.box_id
        candidate = (self.box_id or os.environ.get("RSIBOX_JUPYTER_BOX_ID") or "").strip()
        return candidate or None

    def _effective_auto_stop(self) -> bool:
        return bool(self.auto_stop_on_shutdown) or env_bool("RSIBOX_JUPYTER_AUTO_STOP")

    async def _ensure_remote_kernel(self, conn: JupyterConnectionInfo) -> tuple[str, bool]:
        """Return ``(kernel_id, created)`` for the remote kernel this provisioner drives."""
        http = self._get_http()
        headers = conn.auth_headers()
        requested_id = (
            self.remote_kernel_id or os.environ.get("RSIBOX_JUPYTER_KERNEL_ID") or ""
        ).strip()
        if requested_id:
            resp = await http.get(kernel_api_url(conn.url, requested_id), headers=headers)
            if resp.status_code == 200:
                return requested_id, False

        resp = await http.post(
            f"{conn.url}/api/kernels",
            headers=headers,
            json={"name": self.remote_kernel_name},
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                redact_secrets(
                    f"Failed to start remote kernel on box {conn.box_id} "
                    f"(HTTP {resp.status_code}): {resp.text}",
                    (conn.token,),
                )
            )
        kernel_id = kernel_id_from_response(resp)
        if not kernel_id:
            raise RuntimeError(f"Remote Jupyter server returned no kernel ID for box {conn.box_id}")
        return kernel_id, True

    async def _delete_remote_kernel(self, conn: JupyterConnectionInfo, kernel_id: str) -> None:
        http = self._get_http()
        with contextlib.suppress(httpx.HTTPError):
            await http.delete(kernel_api_url(conn.url, kernel_id), headers=conn.auth_headers())

    def _finalize_env(self, env: dict[str, str]) -> None:
        if self.kernel_spec is not None:
            super()._finalize_env(env)

    async def pre_launch(self, **kwargs: Any) -> dict[str, Any]:
        try:
            return await self._pre_launch(**kwargs)
        except BaseException:
            try:
                if (
                    self._conn is not None
                    and self._created_remote_kernel
                    and self._active_remote_kernel_id
                ):
                    await self._delete_remote_kernel(self._conn, self._active_remote_kernel_id)
            finally:
                self._active_remote_kernel_id = None
                self._created_remote_kernel = False
                await self.cleanup()
            raise

    async def _pre_launch(self, **kwargs: Any) -> dict[str, Any]:
        """Attach/create RSIBox sandbox, start remote kernel, and reserve local ZMQ ports."""
        cli = self._get_cli()
        target_box_id = self._effective_box_id()
        accelerator = (
            self.accelerator or os.environ.get("RSIBOX_JUPYTER_ACCELERATOR") or ""
        ).strip()
        region = (self.region or os.environ.get("RSIBOX_JUPYTER_REGION") or "").strip()
        network = (self.network or os.environ.get("RSIBOX_JUPYTER_NETWORK") or "").strip()
        python_path = (self.python_path or os.environ.get("RSIBOX_JUPYTER_PYTHON") or "").strip()

        if target_box_id:
            conn = await cli.astart_jupyter(
                target_box_id,
                port=self.port,
                workspace=self.workspace or None,
                python_path=python_path or None,
                no_install=self.no_install,
            )
        else:
            conn = await cli.astart_jupyter(
                accelerator=accelerator or None,
                cores=self.cores or None,
                memory=self.memory or None,
                disk=self.disk or None,
                life=self.life or None,
                name=self.box_name or None,
                region=region or None,
                network=network or None,
                port=self.port,
                workspace=self.workspace or None,
                python_path=python_path or None,
                no_install=self.no_install,
            )

        self._conn = conn
        (
            self._active_remote_kernel_id,
            self._created_remote_kernel,
        ) = await self._ensure_remote_kernel(conn)
        self._exit_code = None

        port_keys = ("shell_port", "iopub_port", "stdin_port", "control_port", "hb_port")
        km = self.parent
        if km is not None:
            ports = {port_key: _extract_port(getattr(km, port_key, 0)) for port_key in port_keys}
        else:
            ports = {
                port_key: _extract_port(self.connection_info.get(port_key, 0))
                for port_key in port_keys
            }

        missing_ports = [port_key for port_key in port_keys if ports[port_key] == 0]
        if missing_ports:
            allocated = allocate_loopback_ports(len(missing_ports), "127.0.0.1")
            for port_key, port in zip(missing_ports, allocated, strict=True):
                ports[port_key] = port

        if km is not None:
            km.ip = "127.0.0.1"
            km.transport = "tcp"
            for port_key, port in ports.items():
                setattr(km, port_key, port)
            if "env" in kwargs:
                jupyter_session = kwargs["env"].get("JPY_SESSION_NAME", "")
                km.write_connection_file(jupyter_session=jupyter_session)
            else:
                km.write_connection_file()
            self.connection_info = cast("KernelConnectionInfo", dict(km.get_connection_info()))
        else:
            hmac_key = self.connection_info.get("key") or secrets.token_hex(32).encode("ascii")
            self.connection_info = cast(
                "KernelConnectionInfo",
                {
                    "ip": "127.0.0.1",
                    "transport": "tcp",
                    **ports,
                    "signature_scheme": str(
                        self.connection_info.get("signature_scheme", "hmac-sha256")
                    ),
                    "key": hmac_key,
                },
            )

        extra_arguments = kwargs.pop("extra_arguments", [])
        cmd = (
            list(self.kernel_spec.argv) + list(extra_arguments)
            if self.kernel_spec is not None
            else []
        )
        return await super().pre_launch(cmd=cmd, **kwargs)

    async def launch_kernel(self, cmd: list[str], **kwargs: Any) -> KernelConnectionInfo:
        """Start the local ZMQ <-> remote WebSocket bridge and return connection info."""
        if self._conn is None or self._active_remote_kernel_id is None:
            raise RuntimeError("pre_launch() must be called before launch_kernel()")

        ws_channels_url = kernel_api_url(
            self._conn.ws_url, self._active_remote_kernel_id, "/channels"
        )
        bridge = ZmqWsBridge(
            connection_info=self.connection_info,
            ws_url=ws_channels_url,
            token=self._conn.token,
            kernel_id=self._active_remote_kernel_id,
            ping_interval=self.ping_interval,
            ping_timeout=self.ping_timeout,
            reconnect_base_delay=self.reconnect_base_delay,
            reconnect_max_delay=self.reconnect_max_delay,
        )
        try:
            self.connection_info = cast("KernelConnectionInfo", await bridge.start())
            async with asyncio.timeout(self.connect_timeout):
                await bridge.wait_connected()
        except BaseException:
            try:
                await bridge.stop()
                # Don't leak a remote kernel (and its GPU memory) that nothing will ever
                # connect to; a pre-existing kernel we merely re-attached to is left alone.
                if self._created_remote_kernel:
                    await self._delete_remote_kernel(self._conn, self._active_remote_kernel_id)
            finally:
                await bridge.stop()
                self._active_remote_kernel_id = None
                self._created_remote_kernel = False
                await self.cleanup()
            raise

        self._bridge = bridge
        self._exit_code = None
        return self.connection_info.copy()

    async def poll(self) -> int | None:
        if self.has_process:
            return None
        if self._exit_code is None and self._bridge is not None and self._bridge.fatal_error:
            # The remote kernel is gone for good; report a non-zero exit so the
            # kernel restarter / UI notice instead of hanging on a dead kernel.
            return 1
        return 0 if self._exit_code is None else self._exit_code

    async def wait(self) -> int | None:
        if self._bridge is not None:
            await self._bridge.wait_stopped()
        if self._exit_code is None:
            self._exit_code = (
                1 if self._bridge is not None and self._bridge.fatal_error is not None else 0
            )
        return self._exit_code

    async def send_signal(self, signum: int) -> None:
        if signum == 0:
            if not self.has_process:
                raise ProcessLookupError("RSIBox kernel bridge is not running")
            return

        if signum == signal.SIGINT:
            if self._conn is None or self._active_remote_kernel_id is None:
                return
            http = self._get_http()
            resp = await http.post(
                kernel_api_url(self._conn.url, self._active_remote_kernel_id, "/interrupt"),
                headers=self._conn.auth_headers(),
            )
            if resp.status_code >= 400 and resp.status_code != 404:
                raise RuntimeError(
                    redact_secrets(
                        f"Failed to interrupt remote kernel {self._active_remote_kernel_id} "
                        f"(HTTP {resp.status_code}): {resp.text}",
                        (self._conn.token,),
                    )
                )
            return

        sigkill = getattr(signal, "SIGKILL", None)
        if sigkill is not None and signum == sigkill:
            await self.kill()
            return

        if signum == signal.SIGTERM:
            await self.terminate()

    async def _shutdown_remote(self, *, restart: bool = False) -> None:
        bridge = self._bridge
        self._bridge = None
        if bridge is not None:
            await bridge.stop()
        self._exit_code = 0

        conn = self._conn
        kernel_id = self._active_remote_kernel_id
        self._active_remote_kernel_id = None
        self._created_remote_kernel = False

        stopped_box = False
        try:
            if conn is not None and kernel_id is not None:
                await self._delete_remote_kernel(conn, kernel_id)

            # Non-destructive to sandbox by default; only stop sandbox if explicitly opted in.
            if conn is not None and not restart and self._effective_auto_stop():
                await self._get_cli().astop_box(conn.box_id)
                stopped_box = True
        finally:
            await self._close_connection(preserve_box_id=not stopped_box)

    async def terminate(self, restart: bool = False) -> None:
        await self._shutdown_remote(restart=restart)

    async def kill(self, restart: bool = False) -> None:
        await self._shutdown_remote(restart=restart)

    async def cleanup(self, restart: bool = False) -> None:
        if self._bridge is not None:
            await self._bridge.stop()
            self._bridge = None
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        await self._close_connection()
        if not restart and self._owns_cli and self._cli is not None:
            cli, self._cli = self._cli, None
            await cli.aclose()
        if self._exit_code is None:
            self._exit_code = 0

    async def _close_connection(self, *, preserve_box_id: bool = True) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            self.box_id = conn.box_id if preserve_box_id else ""
            await conn.aclose()

    async def get_provisioner_info(self) -> dict[str, Any]:
        info = await super().get_provisioner_info()
        info["box_id"] = self._conn.box_id if self._conn is not None else self.box_id
        info["remote_kernel_id"] = self._active_remote_kernel_id
        info["region"] = self._conn.region if self._conn is not None else self.region
        info["python_path"] = (
            self._conn.python_path if self._conn is not None else (self.python_path or None)
        )
        info["port"] = self._conn.port if self._conn is not None else self.port
        info["workspace"] = self._conn.workspace if self._conn is not None else self.workspace
        info["project"] = self.project or (self._cli.project if self._cli is not None else None)
        info["base_url"] = self.base_url or (self._cli.base_url if self._cli is not None else None)
        return info

    async def load_provisioner_info(self, provisioner_info: dict[str, Any]) -> None:
        await super().load_provisioner_info(provisioner_info)
        if provisioner_info.get("box_id"):
            self.box_id = str(provisioner_info["box_id"])
        if provisioner_info.get("remote_kernel_id"):
            self.remote_kernel_id = str(provisioner_info["remote_kernel_id"])
        if provisioner_info.get("region"):
            self.region = str(provisioner_info["region"])
        if provisioner_info.get("python_path"):
            self.python_path = str(provisioner_info["python_path"])
        raw_port = provisioner_info.get("port")
        if raw_port is not None and not isinstance(raw_port, bool):
            self.port = int(raw_port)
        if provisioner_info.get("workspace"):
            self.workspace = str(provisioner_info["workspace"])
        if provisioner_info.get("project"):
            self.project = str(provisioner_info["project"])
        if provisioner_info.get("base_url"):
            self.base_url = str(provisioner_info["base_url"])


def kernel_id_from_response(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
    except ValueError:
        return ""
    if not isinstance(payload, dict):
        return ""
    kernel_id = payload.get("id")
    return kernel_id.strip() if isinstance(kernel_id, str) else ""
