"""Fallback CLI entrypoint: ``python -m rsibox_jupyter.launcher -f <connection_file>``.

Used by Jupyter frontends that launch ``kernel.json`` ``argv`` directly instead of
going through ``jupyter_client.provisioning.KernelProvisionerBase``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import signal
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from rsibox_jupyter.cli import RSIBoxCLI, redact_secrets
from rsibox_jupyter.provisioner import env_bool, kernel_api_url, kernel_id_from_response
from rsibox_jupyter.zmq_ws_bridge import ZmqWsBridge

logger = logging.getLogger(__name__)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m rsibox_jupyter.launcher",
        description="Bridge a Jupyter connection file to a remote RSIBox sandbox kernel.",
    )
    parser.add_argument(
        "-f",
        "--connection-file",
        required=True,
        help="Path to the Jupyter kernel connection JSON file.",
    )
    parser.add_argument(
        "--box-id",
        default=os.environ.get("RSIBOX_JUPYTER_BOX_ID", ""),
        help="Attach to an existing RSIBox sandbox ID instead of creating a new one.",
    )
    parser.add_argument(
        "--accelerator",
        default=os.environ.get("RSIBOX_JUPYTER_ACCELERATOR", ""),
        help="GPU accelerator spec when creating a new sandbox (e.g. class=cuda:1).",
    )
    parser.add_argument(
        "--region",
        default=os.environ.get("RSIBOX_JUPYTER_REGION", ""),
        help="Optional target region slug when creating a new sandbox.",
    )
    parser.add_argument(
        "--network",
        default=os.environ.get("RSIBOX_JUPYTER_NETWORK", ""),
        help="Sandbox network mode when creating a new sandbox (gateway or none).",
    )
    parser.add_argument(
        "--python",
        dest="python_path",
        default=os.environ.get("RSIBOX_JUPYTER_PYTHON", ""),
        help="Optional absolute guest Python interpreter path (e.g. /root/.venv/bin/python).",
    )
    parser.add_argument(
        "--kernel-name",
        default=os.environ.get("RSIBOX_JUPYTER_KERNEL_NAME", "python3"),
        help="Remote kernelspec name to launch inside the sandbox.",
    )
    parser.add_argument(
        "--auto-stop",
        action="store_true",
        default=env_bool("RSIBOX_JUPYTER_AUTO_STOP"),
        help="Stop the RSIBox sandbox when this launcher exits (default: keep sandbox running).",
    )
    return parser.parse_args(argv)


async def run_launcher(
    connection_file: Path,
    *,
    box_id: str | None = None,
    accelerator: str | None = None,
    region: str | None = None,
    network: str | None = None,
    python_path: str | None = None,
    kernel_name: str = "python3",
    auto_stop: bool = False,
    cli: RSIBoxCLI | None = None,
    connect_timeout: float = 30.0,
) -> int:
    """Connect the local ZMQ ports in ``connection_file`` to a remote RSIBox kernel.

    Returns ``0`` on SIGTERM and ``1`` when the
    bridge permanently loses the remote kernel, so the parent notices a dead kernel.
    """
    raw_text = await asyncio.to_thread(connection_file.read_text, encoding="utf-8")
    raw = json.loads(raw_text)
    if not isinstance(raw, dict):
        raise TypeError(f"Connection file {connection_file} does not contain a JSON object")

    key = raw.get("key", "")
    connection_info: dict[str, Any] = dict(raw)
    connection_info["key"] = key.encode("utf-8") if isinstance(key, str) else bytes(key)

    owns_cli = cli is None
    rsibox = cli or RSIBoxCLI(project=os.environ.get("RSIBOX_PROJECT") or None)
    try:
        if box_id:
            conn = await rsibox.astart_jupyter(box_id, python_path=python_path or None)
        else:
            conn = await rsibox.astart_jupyter(
                accelerator=accelerator or None,
                region=region or None,
                network=network or None,
                python_path=python_path or None,
            )

        remote_kernel_id: str | None = None
        bridge: ZmqWsBridge | None = None
        stop_event = asyncio.Event()
        exit_code = 0

        async with httpx.AsyncClient(timeout=30.0) as http:
            try:
                resp = await http.post(
                    f"{conn.url.rstrip('/')}/api/kernels",
                    headers=conn.auth_headers(),
                    json={"name": kernel_name},
                )
                if resp.status_code >= 400:
                    raise RuntimeError(
                        redact_secrets(
                            f"Failed to start remote kernel on {conn.box_id} "
                            f"(HTTP {resp.status_code}): {resp.text}",
                            (conn.token,),
                        )
                    )
                remote_kernel_id = kernel_id_from_response(resp)
                if not remote_kernel_id:
                    raise RuntimeError(
                        f"Remote Jupyter server returned no kernel ID for box {conn.box_id}"
                    )

                bridge = ZmqWsBridge(
                    connection_info=connection_info,
                    ws_url=kernel_api_url(conn.ws_url, remote_kernel_id, "/channels"),
                    token=conn.token,
                    kernel_id=remote_kernel_id,
                )
                await bridge.start()
                async with asyncio.timeout(connect_timeout):
                    await bridge.wait_connected()

                loop = asyncio.get_running_loop()
                background_tasks: set[asyncio.Task[None]] = set()
                interrupt_url = kernel_api_url(conn.url, remote_kernel_id, "/interrupt")

                def _handle_sigint() -> None:
                    async def _interrupt() -> None:
                        with contextlib.suppress(httpx.HTTPError):
                            await http.post(interrupt_url, headers=conn.auth_headers())

                    task = loop.create_task(_interrupt())
                    background_tasks.add(task)
                    task.add_done_callback(background_tasks.discard)

                installed: list[signal.Signals] = []
                for sig, handler in (
                    (signal.SIGINT, _handle_sigint),
                    (signal.SIGTERM, stop_event.set),
                ):
                    with contextlib.suppress(NotImplementedError):
                        loop.add_signal_handler(sig, handler)
                        installed.append(sig)

                stop_waiter = asyncio.ensure_future(stop_event.wait())
                bridge_waiter = asyncio.ensure_future(bridge.wait_finished())
                try:
                    await asyncio.wait(
                        {stop_waiter, bridge_waiter}, return_when=asyncio.FIRST_COMPLETED
                    )
                finally:
                    stop_waiter.cancel()
                    bridge_waiter.cancel()
                    for sig in installed:
                        loop.remove_signal_handler(sig)
                    pending = [stop_waiter, bridge_waiter, *background_tasks]
                    for task in pending:
                        task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                if bridge.fatal_error is not None:
                    exit_code = 1
            finally:
                # Runs on success, failure (e.g. connect timeout) and cancellation alike so a
                # failed launch never leaks local ZMQ sockets or a remote GPU kernel.
                if bridge is not None:
                    await bridge.stop()
                if remote_kernel_id:
                    with contextlib.suppress(httpx.HTTPError):
                        await http.delete(
                            kernel_api_url(conn.url, remote_kernel_id),
                            headers=conn.auth_headers(),
                        )
                try:
                    if auto_stop:
                        await rsibox.astop_box(conn.box_id)
                finally:
                    await conn.aclose()

        return exit_code
    finally:
        if owns_cli:
            await rsibox.aclose()


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    try:
        return asyncio.run(
            run_launcher(
                Path(args.connection_file),
                box_id=args.box_id or None,
                accelerator=args.accelerator or None,
                region=args.region or None,
                network=args.network or None,
                python_path=args.python_path or None,
                kernel_name=args.kernel_name,
                auto_stop=bool(args.auto_stop),
            )
        )
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        logger.error("RSIBox kernel launcher failed: %s", redact_secrets(str(exc)))
        return 1


if __name__ == "__main__":
    sys.exit(main())
