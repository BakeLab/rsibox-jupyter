"""IPython line magics backed by the official `rsibox` Python SDK (`%rsibox_push`, `%rsibox_pull`, `%rsibox_gpu`)."""

from __future__ import annotations

import argparse
import os
import shlex
from collections.abc import Callable
from typing import Any, NoReturn, ParamSpec, TypeVar, cast

from IPython.core.error import UsageError
from IPython.core.magic import Magics, line_magic, magics_class

from rsibox_jupyter.cli import RSIBoxCLI


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _line_magic(func: Callable[_P, _R]) -> Callable[_P, _R]:
    # IPython's decorator returns the original function at runtime, but its
    # annotations describe only the optional name/decorator-factory form.
    register = cast("Callable[[Callable[_P, _R]], Callable[_P, _R]]", line_magic)
    return register(func)


class _MagicArgumentParser(argparse.ArgumentParser):
    """``ArgumentParser`` that reports problems as IPython ``UsageError``.

    Plain argparse calls ``sys.exit()`` on bad input and on ``-h``; inside a magic
    that surfaces as a confusing ``SystemExit`` traceback (and, depending on the
    Python version, ``exit_on_error=False`` does not cover every error path).
    """

    def error(self, message: str) -> NoReturn:
        raise UsageError(f"{self.format_usage().strip()}\n{self.prog}: error: {message}")

    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        raise UsageError((message or self.format_help()).strip())


def _parse_line(parser: argparse.ArgumentParser, line: str) -> argparse.Namespace:
    try:
        argv = shlex.split(line)
    except ValueError as exc:  # e.g. unbalanced quotes
        raise UsageError(f"{parser.prog}: could not parse arguments: {exc}") from exc
    try:
        return parser.parse_args(argv)
    except argparse.ArgumentError as exc:
        raise UsageError(f"{parser.prog}: error: {exc}") from exc


def _resolve_box_id(explicit: str | None) -> str:
    candidate = (
        (explicit or "").strip()
        or os.environ.get("RSIBOX_JUPYTER_BOX_ID", "").strip()
        or os.environ.get("RSIBOX_BOX_ID", "").strip()
    )
    if not candidate:
        raise UsageError(
            "No RSIBox sandbox ID specified. Pass --box BOX_ID or set RSIBOX_JUPYTER_BOX_ID."
        )
    return candidate


@magics_class
class RSIBoxMagics(Magics):
    """Line magics for uploading, downloading, and inspecting GPU status on RSIBox sandboxes."""

    def __init__(self, shell: Any = None, *, cli: RSIBoxCLI | None = None) -> None:
        super().__init__(shell)
        self._cli = cli or RSIBoxCLI(project=os.environ.get("RSIBOX_PROJECT") or None)

    @_line_magic
    def rsibox_push(self, line: str) -> str:
        """Upload a local file to an RSIBox sandbox: ``%rsibox_push LOCAL REMOTE [--box ID]``."""
        parser = _MagicArgumentParser(prog="%rsibox_push", exit_on_error=False)
        parser.add_argument("source", help="Local source file path")
        parser.add_argument("destination", help="Remote destination path inside sandbox")
        parser.add_argument("--box", default=None, help="Target RSIBox sandbox ID")
        parser.add_argument("--mode", default=None, help="Optional octal file mode")
        args = _parse_line(parser, line)

        box_id = _resolve_box_id(args.box)
        output = self._cli.upload(box_id, args.source, args.destination, mode=args.mode)
        return output or f"Uploaded {args.source} -> {box_id}:{args.destination}"

    @_line_magic
    def rsibox_pull(self, line: str) -> str:
        """Download a file from an RSIBox sandbox: ``%rsibox_pull REMOTE [LOCAL] [--box ID]``."""
        parser = _MagicArgumentParser(prog="%rsibox_pull", exit_on_error=False)
        parser.add_argument("source", help="Remote source file path inside sandbox")
        parser.add_argument("destination", nargs="?", default=None, help="Local destination path")
        parser.add_argument("--box", default=None, help="Target RSIBox sandbox ID")
        args = _parse_line(parser, line)

        box_id = _resolve_box_id(args.box)
        output = self._cli.download(box_id, args.source, args.destination)
        return output or f"Downloaded {box_id}:{args.source}"

    @_line_magic
    def rsibox_gpu(self, line: str = "") -> dict[str, Any]:
        """Inspect sandbox details and GPU status: ``%rsibox_gpu [--box ID]``."""
        parser = _MagicArgumentParser(prog="%rsibox_gpu", exit_on_error=False)
        parser.add_argument("--box", default=None, help="Target RSIBox sandbox ID")
        args = _parse_line(parser, line)

        box_id = _resolve_box_id(args.box)
        box = self._cli.get_box(box_id)
        gpu_text = self._cli.gpu_status(box_id)
        summary: dict[str, Any] = {
            "box": box.to_dict(),
            "gpu_status": gpu_text,
        }
        if gpu_text:
            print(gpu_text)
        return summary


def load_ipython_extension(ipython: Any) -> None:
    """Register RSIBox magics when loaded via ``%load_ext rsibox_jupyter.magics``."""
    ipython.register_magics(RSIBoxMagics(ipython))
