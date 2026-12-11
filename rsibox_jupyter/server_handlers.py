"""Authenticated Jupyter Server v2 REST handlers for RSIBox sandbox management."""

from __future__ import annotations

import json
import os
import posixpath
from pathlib import Path
from typing import TYPE_CHECKING, Any

import tornado.web
from jupyter_core.paths import is_hidden
from jupyter_server.base.handlers import APIHandler
from jupyter_server.utils import url_path_join

from rsibox_jupyter.attach import get_attached_box, set_attached_box
from rsibox_jupyter.cli import RSIBoxCLI, RSIBoxCLIError, redact_secrets

if TYPE_CHECKING:
    from rsibox_jupyter.cli import JupyterConnectionInfo


class _BadRequestError(ValueError):
    """Client-side validation failure reported as HTTP 400 with a JSON ``error`` body."""


def _opt_str(payload: dict[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _BadRequestError(f"{key} must be a string")
    return value.strip() or None


def _opt_int(payload: dict[str, Any], key: str) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    # bool is an int subclass; reject it (and floats) instead of silently coercing.
    if isinstance(value, bool) or not isinstance(value, int):
        raise _BadRequestError(f"{key} must be an integer")
    return value


def _opt_bool(payload: dict[str, Any], key: str) -> bool:
    value = payload.get(key, False)
    if not isinstance(value, bool):
        # bool("false") is True; refuse to guess.
        raise _BadRequestError(f"{key} must be a boolean")
    return value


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
        try:
            raw = self.request.body.decode("utf-8") if self.request.body else "{}"
            payload = json.loads(raw or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _BadRequestError("Invalid JSON request body") from exc
        if not isinstance(payload, dict):
            raise _BadRequestError("Request body must be a JSON object")
        return payload

    def _write_json_error(self, status: int, message: str) -> None:
        self.set_status(status)
        _ = self.finish(json.dumps({"error": redact_secrets(message)}))

    def _write_cli_error(self, exc: RSIBoxCLIError) -> None:
        self._write_json_error(502, str(exc))

    def _root_dir(self) -> Path:
        root = self.settings.get("server_root_dir") or os.getcwd()
        return Path(os.path.expanduser(str(root))).resolve()

    def _allow_hidden(self) -> bool:
        manager = self.settings.get("contents_manager")
        return bool(getattr(manager, "allow_hidden", False))

    def resolve_local_path(self, raw: str, *, field: str) -> Path:
        """Resolve a client-supplied local path inside the Jupyter ``root_dir``.

        Relative paths are interpreted like the file browser does (relative to the
        server root, not the process CWD). Paths escaping the root (``..``, absolute
        paths elsewhere, symlinks) and hidden files are refused, matching the
        confinement the Contents API enforces.
        """
        root = self._root_dir()
        candidate = Path(os.path.expanduser(raw))
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve()
        if resolved != root and not resolved.is_relative_to(root):
            raise _BadRequestError(f"{field} must be inside the Jupyter root directory")
        if not self._allow_hidden() and resolved != root and is_hidden(str(resolved), str(root)):
            raise _BadRequestError(f"{field} must not be a hidden file or directory")
        return resolved


class BoxesHandler(_RSIBoxBaseHandler):
    """``GET /rsibox/boxes`` — list sandboxes in the active RSIBox project."""

    @tornado.web.authenticated
    async def get(self) -> None:
        states = self.get_query_arguments("state") or None
        limit_raw = self.get_query_argument("limit", default=None)
        limit: int | None = None
        if limit_raw is not None:
            try:
                limit = int(limit_raw)
            except ValueError:
                self._write_json_error(400, "limit must be an integer")
                return
            if limit < 1:
                self._write_json_error(400, "limit must be a positive integer")
                return

        try:
            boxes = await self.get_cli().alist_boxes(states=states, limit=limit)
        except RSIBoxCLIError as exc:
            self._write_cli_error(exc)
            return

        attached = get_attached_box()
        if (
            attached is not None
            and states is None
            and limit is None
            and any(
                box.id == attached and box.state in {"stopped", "terminated", "deleted", "failed"}
                for box in boxes
            )
        ):
            # Clear only a sandbox explicitly reported as stopped. A paginated
            # listing may omit a still-running attachment.
            set_attached_box(None)
            attached = None

        _ = self.finish(
            json.dumps({"boxes": [box.to_dict() for box in boxes], "attached_box_id": attached})
        )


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
    returned in HTTP responses to the browser. The resulting sandbox becomes the
    target for RSIBox kernels subsequently launched by this server.
    """

    @tornado.web.authenticated
    async def post(self) -> None:
        try:
            payload = self._read_json_body()
            box_id = _opt_str(payload, "box_id")
            port = _opt_int(payload, "port")
            workspace = _opt_str(payload, "workspace")
            no_install = _opt_bool(payload, "no_install")
            if box_id:
                conn = await self.get_cli().astart_jupyter(
                    box_id, port=port, workspace=workspace, no_install=no_install
                )
            else:
                raw_cidrs = payload.get("allow_cidrs")
                if raw_cidrs is not None and (
                    not isinstance(raw_cidrs, list)
                    or not all(isinstance(c, str) for c in raw_cidrs)
                ):
                    raise _BadRequestError("allow_cidrs must be a list of IPv4 CIDR strings")
                conn = await self.get_cli().astart_jupyter(
                    accelerator=_opt_str(payload, "accelerator"),
                    cores=_opt_int(payload, "cores"),
                    memory=_opt_str(payload, "memory"),
                    disk=_opt_str(payload, "disk"),
                    life=_opt_str(payload, "life"),
                    name=_opt_str(payload, "name"),
                    region=_opt_str(payload, "region"),
                    allow_cidrs=list(raw_cidrs) if raw_cidrs else None,
                    port=port,
                    workspace=workspace,
                    no_install=no_install,
                )
        except _BadRequestError as exc:
            self._write_json_error(400, str(exc))
            return
        except (ValueError, TypeError) as exc:
            self._write_json_error(400, f"Invalid connect parameter: {exc}")
            return
        except RSIBoxCLIError as exc:
            self._write_cli_error(exc)
            return

        connections: dict[str, JupyterConnectionInfo] = self.settings.setdefault(
            "rsibox_connections", {}
        )
        connections[conn.box_id] = conn
        set_attached_box(conn.box_id)
        _ = self.finish(json.dumps(conn.to_public_dict()))


class UploadHandler(_RSIBoxBaseHandler):
    """``POST /rsibox/upload`` — upload a file under the Jupyter root to a sandbox."""

    @tornado.web.authenticated
    async def post(self) -> None:
        try:
            payload = self._read_json_body()
            box_id = _opt_str(payload, "box_id")
            source = _opt_str(payload, "source")
            destination = _opt_str(payload, "destination")
            mode = _opt_str(payload, "mode")
            if not box_id or not source or not destination:
                raise _BadRequestError("box_id, source, and destination are required fields")
            local_source = self.resolve_local_path(source, field="source")
            output = await self.get_cli().aupload(box_id, str(local_source), destination, mode=mode)
        except _BadRequestError as exc:
            self._write_json_error(400, str(exc))
            return
        except (ValueError, TypeError) as exc:
            self._write_json_error(400, f"Invalid upload parameter: {exc}")
            return
        except RSIBoxCLIError as exc:
            self._write_cli_error(exc)
            return

        _ = self.finish(json.dumps({"ok": True, "box_id": box_id, "output": output}))


class DownloadHandler(_RSIBoxBaseHandler):
    """``POST /rsibox/download`` — download a sandbox file into the Jupyter root."""

    @tornado.web.authenticated
    async def post(self) -> None:
        try:
            payload = self._read_json_body()
            box_id = _opt_str(payload, "box_id")
            source = _opt_str(payload, "source")
            destination = _opt_str(payload, "destination")
            if not box_id or not source:
                raise _BadRequestError("box_id and source are required fields")
            if destination is None:
                destination = "."
            local_dest = self.resolve_local_path(destination, field="destination")
            if local_dest.is_dir():
                # Resolve the final file name here so it is subject to the same checks.
                name = posixpath.basename(source.rstrip("/"))
                if name in {"", ".", ".."}:
                    name = "download"
                local_dest = self.resolve_local_path(str(local_dest / name), field="destination")
            output = await self.get_cli().adownload(box_id, source, str(local_dest))
        except _BadRequestError as exc:
            self._write_json_error(400, str(exc))
            return
        except (ValueError, TypeError) as exc:
            self._write_json_error(400, f"Invalid download parameter: {exc}")
            return
        except RSIBoxCLIError as exc:
            self._write_cli_error(exc)
            return

        _ = self.finish(json.dumps({"ok": True, "box_id": box_id, "output": output}))


def setup_handlers(web_app: tornado.web.Application, *, cli: RSIBoxCLI | None = None) -> None:
    """Register all ``/rsibox/*`` routes on a Jupyter Server Tornado ``web_app``."""
    if cli is not None:
        web_app.settings["rsibox_cli"] = cli
    web_app.settings.setdefault("rsibox_connections", {})

    base_url = str(web_app.settings.get("base_url", "/"))
    handlers: list[tuple[str, type[_RSIBoxBaseHandler]]] = [
        (url_path_join(base_url, "rsibox", "boxes"), BoxesHandler),
        (url_path_join(base_url, "rsibox", "offers"), OffersHandler),
        (url_path_join(base_url, "rsibox", "connect"), ConnectHandler),
        (url_path_join(base_url, "rsibox", "upload"), UploadHandler),
        (url_path_join(base_url, "rsibox", "download"), DownloadHandler),
    ]
    web_app.add_handlers(".*$", handlers)
