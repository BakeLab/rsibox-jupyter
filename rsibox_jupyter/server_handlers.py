"""Authenticated Jupyter Server v2 REST handlers for RSIBox sandbox management."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import tornado.web
from jupyter_client.kernelspec import KernelSpecManager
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


class _RSIBoxBaseHandler(APIHandler):
    """Shared base handler providing access to the configured :class:`RSIBoxCLI`."""

    def get_cli(self) -> RSIBoxCLI:
        cli = self.settings.get("rsibox_cli")
        if isinstance(cli, RSIBoxCLI):
            return cli
        project = os.environ.get("RSIBOX_PROJECT") or None
        cli = RSIBoxCLI(project=project)
        self.settings["rsibox_cli"] = cli
        return cli

    def _read_json_body(self) -> dict[str, Any]:
        raw = self.request.body.decode("utf-8") if self.request.body else "{}"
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

        try:
            boxes = await self.get_cli().alist_boxes(states=states, limit=limit)
        except RSIBoxCLIError as exc:
            self._write_cli_error(exc)
            return

        _ = self.finish(json.dumps({"boxes": [box.to_dict() for box in boxes]}))


class OffersHandler(_RSIBoxBaseHandler):
    """``GET /rsibox/offers`` — list available compute/GPU offers for the active project."""

    @tornado.web.authenticated
    async def get(self) -> None:
        try:
            offers = await self.get_cli().alist_offers()
        except RSIBoxCLIError as exc:
            self._write_cli_error(exc)
            return

        _ = self.finish(json.dumps({"offers": [offer.to_dict() for offer in offers]}))


class ConnectHandler(_RSIBoxBaseHandler):
    """``POST /rsibox/connect`` — attach to or create an RSIBox Jupyter sandbox.

    Connection tokens are retained exclusively in server memory and are never
    returned in HTTP responses to the browser.
    """

    def _install_box_kernel(self, conn: JupyterConnectionInfo) -> str:
        """Persist a token-free kernelspec so notebooks reopen on the selected box."""
        manager: KernelSpecManager = self.settings["kernel_spec_manager"]
        spec = manager.get_kernel_spec("rsibox-cpu").to_dict()
        config: dict[str, Any] = {
            "box_id": conn.box_id,
            "port": conn.port,
            "workspace": conn.workspace,
        }
        if conn.python_path:
            config["python_path"] = conn.python_path
        cli = self.get_cli()
        if cli.project:
            config["project"] = cli.project
        if cli.base_url:
            config["base_url"] = cli.base_url
        identity = json.dumps(config, sort_keys=True).encode("utf-8")
        kernel_name = f"rsibox-box-{hashlib.sha256(identity).hexdigest()}"
        spec["display_name"] = f"RSIBox ({conn.box_id})"
        spec["metadata"]["kernel_provisioner"] = {
            "provisioner_name": "rsibox-provisioner",
            "config": config,
        }
        with tempfile.TemporaryDirectory(prefix="rsibox-kernel-") as source:
            Path(source, "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
            manager.install_kernel_spec(source, kernel_name=kernel_name, user=True)
        return kernel_name

    @tornado.web.authenticated
    async def post(self) -> None:
        payload = self._read_json_body()
        box_id = str(payload.get("box_id", "")).strip() or None

        try:
            if "allow_cidrs" in payload:
                raise ValueError("allow_cidrs is no longer supported; Jupyter uses authenticated private port connections")
            raw_python = payload.get("python_path")
            if raw_python is not None and not isinstance(raw_python, str):
                raise TypeError("python_path must be a string")
            python_path = validate_jupyter_python_path(raw_python)

            raw_network = payload.get("network")
            if raw_network is not None and not isinstance(raw_network, str):
                raise TypeError("network must be a string")
            network = validate_jupyter_network(raw_network) if raw_network is not None else None

            if box_id:
                conn = await self.get_cli().astart_jupyter(
                    box_id,
                    port=int(payload["port"]) if payload.get("port") is not None else None,
                    workspace=str(payload["workspace"]) if payload.get("workspace") else None,
                    python_path=python_path,
                    no_install=bool(payload.get("no_install", False)),
                )
            else:
                conn = await self.get_cli().astart_jupyter(
                    accelerator=str(payload["accelerator"]) if payload.get("accelerator") else None,
                    cores=int(payload["cores"]) if payload.get("cores") is not None else None,
                    memory=str(payload["memory"]) if payload.get("memory") else None,
                    disk=str(payload["disk"]) if payload.get("disk") else None,
                    life=str(payload["life"]) if payload.get("life") else None,
                    name=str(payload["name"]) if payload.get("name") else None,
                    region=str(payload["region"]) if payload.get("region") else None,
                    network=network,
                    port=int(payload["port"]) if payload.get("port") is not None else None,
                    workspace=str(payload["workspace"]) if payload.get("workspace") else None,
                    python_path=python_path,
                    no_install=bool(payload.get("no_install", False)),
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
            response["kernel_name"] = self._install_box_kernel(conn)
            _ = self.finish(json.dumps(response))
        finally:
            await conn.aclose()


class UploadHandler(_RSIBoxBaseHandler):
    """``POST /rsibox/upload`` — upload a local file to a running RSIBox sandbox."""

    @tornado.web.authenticated
    async def post(self) -> None:
        payload = self._read_json_body()
        box_id = str(payload.get("box_id", "")).strip()
        source = str(payload.get("source", "")).strip()
        destination = str(payload.get("destination", "")).strip()
        mode = str(payload["mode"]).strip() if payload.get("mode") else None
        if not box_id or not source or not destination:
            raise tornado.web.HTTPError(
                400, reason="box_id, source, and destination are required fields"
            )

        try:
            output = await self.get_cli().aupload(box_id, source, destination, mode=mode)
        except (ValueError, TypeError) as exc:
            raise tornado.web.HTTPError(400, reason=f"Invalid upload parameter: {exc}") from exc
        except RSIBoxCLIError as exc:
            self._write_cli_error(exc)
            return

        _ = self.finish(json.dumps({"ok": True, "box_id": box_id, "output": output}))


class DownloadHandler(_RSIBoxBaseHandler):
    """``POST /rsibox/download`` — download a file from a running RSIBox sandbox."""

    @tornado.web.authenticated
    async def post(self) -> None:
        payload = self._read_json_body()
        box_id = str(payload.get("box_id", "")).strip()
        source = str(payload.get("source", "")).strip()
        destination = str(payload["destination"]).strip() if payload.get("destination") else None
        if not box_id or not source:
            raise tornado.web.HTTPError(400, reason="box_id and source are required fields")

        try:
            output = await self.get_cli().adownload(box_id, source, destination)
        except RSIBoxCLIError as exc:
            self._write_cli_error(exc)
            return

        _ = self.finish(json.dumps({"ok": True, "box_id": box_id, "output": output}))


def setup_handlers(web_app: Any, *, cli: RSIBoxCLI | None = None) -> None:
    """Register all ``/rsibox/*`` routes on a Jupyter Server Tornado ``web_app``."""
    if cli is not None:
        web_app.settings["rsibox_cli"] = cli

    base_url = web_app.settings.get("base_url", "/")
    handlers = [
        (url_path_join(base_url, "rsibox", "boxes"), BoxesHandler),
        (url_path_join(base_url, "rsibox", "offers"), OffersHandler),
        (url_path_join(base_url, "rsibox", "connect"), ConnectHandler),
        (url_path_join(base_url, "rsibox", "upload"), UploadHandler),
        (url_path_join(base_url, "rsibox", "download"), DownloadHandler),
    ]
    web_app.add_handlers(".*$", handlers)
