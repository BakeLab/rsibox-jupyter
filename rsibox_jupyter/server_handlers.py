"""Authenticated Jupyter Server v2 REST handlers for RSIBox sandbox management."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import tornado.web
from jupyter_client.kernelspec import KernelSpecManager
from jupyter_server.auth.decorator import authorized
from jupyter_server.base.handlers import APIHandler
from jupyter_server.utils import url_path_join

from rsibox_jupyter.cli import (
    JupyterConnectionInfo,
    RSIBoxCLI,
    RSIBoxCLIError,
    redact_secrets,
    validate_jupyter_network,
    validate_jupyter_python_path,
)


def _opt_str(payload: dict[str, Any], name: str) -> str | None:
    if name not in payload or payload[name] is None:
        return None
    value = payload[name]
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    stripped = value.strip()
    return stripped or None


def _opt_int(payload: dict[str, Any], name: str) -> int | None:
    if name not in payload or payload[name] is None:
        return None
    value = payload[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _opt_size(payload: dict[str, Any], name: str) -> str | int | None:
    if name not in payload or payload[name] is None:
        return None
    value = payload[name]
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(f"{name} must be a size string or integer MiB")
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


def _opt_bool(payload: dict[str, Any], name: str, *, default: bool = False) -> bool:
    if name not in payload or payload[name] is None:
        return default
    value = payload[name]
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value


class _RSIBoxBaseHandler(APIHandler):
    """Shared base handler providing access to the configured :class:`RSIBoxCLI`."""

    auth_resource = "kernels"

    def get_cli(self) -> RSIBoxCLI:
        cli = self.settings.get("rsibox_cli")
        if isinstance(cli, RSIBoxCLI):
            return cli
        project = os.environ.get("RSIBOX_PROJECT") or None
        cli = RSIBoxCLI(project=project)
        self.settings["rsibox_cli"] = cli
        return cli

    def _read_json_body(self) -> dict[str, Any]:
        if self.request.body:
            try:
                raw = self.request.body.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise tornado.web.HTTPError(
                    400, reason="Request body must be valid UTF-8"
                ) from exc
        else:
            raw = "{}"
        try:
            payload = json.loads(raw or "{}")
        except json.JSONDecodeError as exc:
            raise tornado.web.HTTPError(
                400, reason=f"Invalid JSON request body: {exc.msg}"
            ) from exc
        if not isinstance(payload, dict):
            raise tornado.web.HTTPError(400, reason="Request body must be a JSON object")
        return payload

    def _write_cli_error(self, exc: RSIBoxCLIError) -> None:
        self.set_status(502)
        _ = self.finish(json.dumps({"error": redact_secrets(str(exc))}))


class BoxesHandler(_RSIBoxBaseHandler):
    """``GET /rsibox/boxes`` — list sandboxes or inspect one selected sandbox."""

    @tornado.web.authenticated
    @authorized
    async def get(self) -> None:
        box_id = self.get_query_argument("box_id", default="").strip()
        if box_id:
            try:
                box = await self.get_cli().aget_box(box_id)
            except RSIBoxCLIError as exc:
                self._write_cli_error(exc)
                return
            _ = self.finish(json.dumps({"boxes": [box.to_dict()]}))
            return

        states = self.get_query_arguments("state") or None
        limit_raw = self.get_query_argument("limit", default=None)
        limit: int | None = None
        if limit_raw is not None:
            try:
                limit = int(limit_raw)
            except ValueError as exc:
                raise tornado.web.HTTPError(400, reason="limit must be an integer") from exc
            if limit < 1:
                raise tornado.web.HTTPError(400, reason="limit must be at least 1")

        try:
            boxes = await self.get_cli().alist_boxes(states=states, limit=limit)
        except RSIBoxCLIError as exc:
            self._write_cli_error(exc)
            return

        _ = self.finish(json.dumps({"boxes": [box.to_dict() for box in boxes]}))


class OffersHandler(_RSIBoxBaseHandler):
    """``GET /rsibox/offers`` — list available compute/GPU offers for the active project."""

    @tornado.web.authenticated
    @authorized
    async def get(self) -> None:
        try:
            offers = await self.get_cli().alist_offers()
        except RSIBoxCLIError as exc:
            self._write_cli_error(exc)
            return

        _ = self.finish(json.dumps({"offers": [offer.to_dict() for offer in offers]}))


class ConnectHandler(_RSIBoxBaseHandler):
    """``POST /rsibox/connect`` — attach to or create an RSIBox Jupyter sandbox.

    Connection tokens are never returned in HTTP responses or persisted in kernelspecs.
    """

    def _install_box_kernel(self, conn: JupyterConnectionInfo) -> str:
        """Persist a token-free kernelspec so notebooks reopen on the selected box."""
        manager: KernelSpecManager = self.settings["kernel_spec_manager"]
        config: dict[str, Any] = {
            "box_id": conn.box_id,
            "port": conn.port,
            "workspace": conn.workspace,
        }
        argv = [
            "python",
            "-m",
            "rsibox_jupyter.launcher",
            "-f",
            "{connection_file}",
            "--box-id",
            conn.box_id,
        ]
        if conn.python_path:
            config["python_path"] = conn.python_path
            argv.extend(["--python", conn.python_path])
        cli = self.get_cli()
        if cli.project:
            config["project"] = cli.project
        if cli.base_url:
            config["base_url"] = cli.base_url
        identity = json.dumps(config, sort_keys=True).encode("utf-8")
        kernel_name = f"rsibox-box-{hashlib.sha256(identity).hexdigest()}"
        spec: dict[str, Any] = {
            "argv": argv,
            "display_name": f"RSIBox ({conn.box_id})",
            "language": "python",
            "interrupt_mode": "signal",
            "metadata": {
                "debugger": False,
                "kernel_provisioner": {
                    "provisioner_name": "rsibox-provisioner",
                    "config": config,
                },
            },
        }
        with tempfile.TemporaryDirectory(prefix="rsibox-kernel-") as source:
            Path(source, "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
            manager.install_kernel_spec(source, kernel_name=kernel_name, user=True)
        return kernel_name

    @tornado.web.authenticated
    @authorized
    async def post(self) -> None:
        payload = self._read_json_body()

        try:
            if "allow_cidrs" in payload:
                raise ValueError(
                    "allow_cidrs is no longer supported; Jupyter uses authenticated private port connections"
                )
            box_id = _opt_str(payload, "box_id")
            port = _opt_int(payload, "port")
            workspace = _opt_str(payload, "workspace")
            no_install = _opt_bool(payload, "no_install", default=False)
            python_path = validate_jupyter_python_path(_opt_str(payload, "python_path"))

            raw_network = _opt_str(payload, "network")
            network = validate_jupyter_network(raw_network) if raw_network is not None else None

            if box_id:
                conn = await self.get_cli().astart_jupyter(
                    box_id,
                    port=port,
                    workspace=workspace,
                    python_path=python_path,
                    no_install=no_install,
                )
            else:
                conn = await self.get_cli().astart_jupyter(
                    accelerator=_opt_str(payload, "accelerator"),
                    cores=_opt_int(payload, "cores"),
                    memory=_opt_size(payload, "memory"),
                    disk=_opt_size(payload, "disk"),
                    life=_opt_str(payload, "life"),
                    name=_opt_str(payload, "name"),
                    region=_opt_str(payload, "region"),
                    network=network,
                    port=port,
                    workspace=workspace,
                    python_path=python_path,
                    no_install=no_install,
                )
        except (ValueError, TypeError) as exc:
            raise tornado.web.HTTPError(400, reason=f"Invalid connect parameter: {exc}") from exc
        except RSIBoxCLIError as exc:
            self._write_cli_error(exc)
            return

        try:
            response = conn.to_public_dict()
            response.pop("url", None)
            response.pop("ws_url", None)
            response["kernel_name"] = await asyncio.to_thread(self._install_box_kernel, conn)
            _ = self.finish(json.dumps(response))
        finally:
            await conn.aclose()


def setup_handlers(web_app: Any, *, cli: RSIBoxCLI | None = None) -> None:
    """Register all ``/rsibox/*`` routes on a Jupyter Server Tornado ``web_app``."""
    if cli is not None:
        web_app.settings["rsibox_cli"] = cli

    base_url = web_app.settings.get("base_url", "/")
    handlers = [
        (url_path_join(base_url, "rsibox", "boxes"), BoxesHandler),
        (url_path_join(base_url, "rsibox", "offers"), OffersHandler),
        (url_path_join(base_url, "rsibox", "connect"), ConnectHandler),
    ]
    web_app.add_handlers(".*$", handlers)
