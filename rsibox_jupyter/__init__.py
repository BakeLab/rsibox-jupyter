"""RSIBox Jupyter ecosystem extension (KernelProvisionerBase + JupyterLab 4)."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "_jupyter_labextension_paths",
    "_jupyter_server_extension_points",
    "_load_jupyter_server_extension",
    "load_jupyter_server_extension",
]


def _jupyter_server_extension_points() -> list[dict[str, str]]:
    """Declare jupyter_server v2 extension entry point."""
    return [{"module": "rsibox_jupyter"}]


def _jupyter_labextension_paths() -> list[dict[str, str]]:
    """Declare prebuilt JupyterLab 4 extension mapping."""
    return [{"src": "labextension", "dest": "@rsibox/jupyter"}]


def _load_jupyter_server_extension(server_app: Any) -> None:
    """Register RSIBox REST handlers on the Jupyter Server web application."""
    from rsibox_jupyter.server_handlers import setup_handlers

    setup_handlers(server_app.web_app)
    if getattr(server_app, "log", None) is not None:
        server_app.log.info("Registered rsibox_jupyter server extension v%s", __version__)


# Compatibility alias for both jupyter_server 2.x loader conventions.
load_jupyter_server_extension = _load_jupyter_server_extension
