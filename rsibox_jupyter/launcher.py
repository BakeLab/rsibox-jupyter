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
        "--kernel-name",
        default=os.environ.get("RSIBOX_JUPYTER_KERNEL_NAME", "python3"),
        help="Remote kernelspec name to launch inside the sandbox.",
    )
    parser.add_argument(
        "--auto-stop",
        action="store_true",
        default=os.environ.get("RSIBOX_JUPYTER_AUTO_STOP", "").lower() in {"1", "true", "yes"},
        help="Stop the RSIBox sandbox when this launcher exits (default: keep sandbox running).",
    )
    return parser.parse_args(argv)


async def run_launcher(
    connection_file: Path,
    *,
    box_id: str | None = None,
    accelerator: str | None = None,
    region: str | None = None,
    kernel_name: str = "python3",
    auto_stop: bool = False,
    cli: RSIBoxCLI | None = None,
) -> int:
    """Connect the local ZMQ ports in ``connection_file`` to a remote RSIBox kernel."""
    raw_text = await asyncio.to_thread(connection_file.read_text, encoding="utf-8")
    raw = json.loads(raw_text)
    if not isinstance(raw, dict):
        raise ValueError(f"Connection file {connection_file} does not contain a JSON object")

    key = raw.get("key", "")
    connection_info: dict[str, Any] = dict(raw)
    connection_info["key"] = key.encode("utf-8") if isinstance(key, str) else bytes(key)

    rsibox = cli or RSIBoxCLI(project=os.environ.get("RSIBOX_PROJECT") or None)
    if box_id:
        conn = await rsibox.astart_jupyter(box_id)
    else:
        conn = await rsibox.astart_jupyter(
            accelerator=accelerator or None,
            region=region or None,
        )

    remote_kernel_id: str | None = None
    bridge: ZmqWsBridge | None = None
    stop_event = asyncio.Event()

    async with httpx.AsyncClient(timeout=30.0) as http:
        resp = await http.post(
            f"{conn.url}/api/kernels",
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
        remote_kernel_id = str(resp.json()["id"])

        ws_url = f"{conn.ws_url.rstrip('/')}/api/kernels/{remote_kernel_id}/channels"
        bridge = ZmqWsBridge(
            connection_info=connection_info,
            ws_url=ws_url,
            token=conn.token,
            kernel_id=remote_kernel_id,
        )
        await bridge.start()
        async with asyncio.timeout(30.0):
            await bridge.wait_connected()

        loop = asyncio.get_running_loop()
        background_tasks: set[asyncio.Task[None]] = set()

        def _handle_sigint() -> None:
            if remote_kernel_id is None:
                return

            async def _interrupt() -> None:
                with contextlib.suppress(httpx.HTTPError):
                    await http.post(
                        f"{conn.url}/api/kernels/{remote_kernel_id}/interrupt",
                        headers=conn.auth_headers(),
                    )

            task = loop.create_task(_interrupt())
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)

        def _handle_term() -> None:
            stop_event.set()

        for sig, handler in ((signal.SIGINT, _handle_sigint), (signal.SIGTERM, _handle_term)):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, handler)

        try:
            await stop_event.wait()
        finally:
            await bridge.stop()
            if remote_kernel_id is not None:
                with contextlib.suppress(httpx.HTTPError):
                    await http.delete(
                        f"{conn.url}/api/kernels/{remote_kernel_id}",
                        headers=conn.auth_headers(),
                    )
            if auto_stop:
                await rsibox.astop_box(conn.box_id)

    return 0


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
