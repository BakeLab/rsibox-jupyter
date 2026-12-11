"""Server-process record of the RSIBox sandbox the JupyterLab sidebar is attached to.

``POST /rsibox/connect`` records the attached sandbox here and the kernel provisioner
(which runs inside the same Jupyter Server process) launches RSIBox kernels on it,
instead of provisioning a brand-new sandbox for every notebook.
"""

from __future__ import annotations

import threading

_lock = threading.Lock()
_attached_box_id: str | None = None


def set_attached_box(box_id: str | None) -> None:
    """Record (or clear, with ``None``) the sandbox new RSIBox kernels should attach to."""
    global _attached_box_id
    cleaned = (box_id or "").strip() or None
    with _lock:
        _attached_box_id = cleaned


def get_attached_box() -> str | None:
    """Return the sandbox ID recorded by :func:`set_attached_box`, if any."""
    with _lock:
        return _attached_box_id
