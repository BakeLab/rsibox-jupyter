"""End-to-end tests for ZmqWsBridge, RSIBoxKernelProvisioner, and fallback launcher."""

from __future__ import annotations

import asyncio
import contextlib
import json
import signal
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import Any

import pytest
import websockets
import zmq
import zmq.asyncio
from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Request, Response
from websockets.typing import Subprotocol

from rsibox_jupyter.cli import JupyterConnectionInfo, RSIBoxCLI
from rsibox_jupyter.launcher import run_launcher
from rsibox_jupyter.provisioner import RSIBoxKernelProvisioner, kernel_api_url
from rsibox_jupyter.wire import (
    WS_V1_SUBPROTOCOL,
    JupyterMessage,
    decode_ws_message,
    encode_ws_message,
    message_to_zmq_frames,
    zmq_frames_to_message,
)
from rsibox_jupyter.zmq_ws_bridge import (
    BridgeConnectionError,
    ZmqWsBridge,
    allocate_loopback_ports,
)


@dataclass
class MockJupyterServer:
    """In-process loopback mock Jupyter Server supporting REST + WebSocket v1 channels."""

    token: str = "test-secret-token-0123456789abcdef"
    kernel_id: str = "kern-mock-001"
    host: str = "127.0.0.1"
    port: int = 0
    created_kernels: list[str] = field(default_factory=list)
    interrupted_kernels: list[str] = field(default_factory=list)
    deleted_kernels: list[str] = field(default_factory=list)
    ws_connections: list[ServerConnection] = field(default_factory=list)
    ws_connect_count: int = 0
    saw_token_in_query: bool = False
    _server: Any = None

    @property
    def http_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}"

    def _check_auth(self, headers: Headers, path: str) -> bool:
        if "token=" in path:
            self.saw_token_in_query = True
            return False
        return headers.get("Authorization") == f"token {self.token}"

    def _process_request(self, connection: ServerConnection, request: Request) -> Response | None:
        if not self._check_auth(request.headers, request.path):
            return Response(
                HTTPStatus.FORBIDDEN,
                "Forbidden",
                Headers([("Content-Type", "application/json")]),
                b'{"error":"forbidden"}',
            )

        # Let WebSocket upgrade proceed for /api/kernels/{id}/channels
        if request.path.endswith("/channels"):
            return None

        method = getattr(connection, "_http_method", None)
        # Note: websockets ServerConnection process_request handles GET only;
        # REST POST/DELETE are handled by the lightweight asyncio HTTP helper below.
        _ = method
        return Response(
            HTTPStatus.NOT_FOUND,
            "Not Found",
            Headers([("Content-Type", "application/json")]),
            b'{"error":"not found"}',
        )

    async def _ws_handler(self, ws: ServerConnection) -> None:
        self.ws_connect_count += 1
        self.ws_connections.append(ws)
        subprotocol = ws.subprotocol
        try:
            async for raw in ws:
                msg = decode_ws_message(raw, subprotocol=subprotocol)
                if msg.msg_type == "kernel_info_request":
                    reply = JupyterMessage(
                        channel="shell",
                        header={
                            "msg_id": f"reply-{uuid.uuid4().hex[:8]}",
                            "msg_type": "kernel_info_reply",
                            "session": msg.header.get("session", ""),
                            "version": "5.3",
                        },
                        parent_header=msg.header,
                        metadata={},
                        content={
                            "status": "ok",
                            "protocol_version": "5.3",
                            "implementation": "rsibox-mock",
                        },
                    )
                    await ws.send(encode_ws_message(reply, subprotocol=subprotocol))
                elif msg.msg_type == "execute_request":
                    code = str(msg.content.get("code", ""))
                    stream_msg = JupyterMessage(
                        channel="iopub",
                        header={
                            "msg_id": f"iopub-{uuid.uuid4().hex[:8]}",
                            "msg_type": "stream",
                            "session": msg.header.get("session", ""),
                            "version": "5.3",
                        },
                        parent_header=msg.header,
                        metadata={},
                        content={"name": "stdout", "text": f"executed:{code}"},
                        buffers=msg.buffers,
                    )
                    await ws.send(encode_ws_message(stream_msg, subprotocol=subprotocol))

                    reply = JupyterMessage(
                        channel="shell",
                        header={
                            "msg_id": f"exec-{uuid.uuid4().hex[:8]}",
                            "msg_type": "execute_reply",
                            "session": msg.header.get("session", ""),
                            "version": "5.3",
                        },
                        parent_header=msg.header,
                        metadata={},
                        content={"status": "ok", "execution_count": 1},
                        buffers=msg.buffers,
                    )
                    await ws.send(encode_ws_message(reply, subprotocol=subprotocol))
        except websockets.exceptions.ConnectionClosed:
            pass

    async def start(self) -> None:
        self._server = await serve(
            self._ws_handler,
            self.host,
            0,
            subprotocols=[Subprotocol(WS_V1_SUBPROTOCOL)],
            process_request=self._process_request,
        )
        sock = next(iter(self._server.sockets))
        self.port = int(sock.getsockname()[1])

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()


class MockJupyterRESTServer:
    """Minimal loopback HTTP REST server for ``/api/kernels`` lifecycle endpoints."""

    def __init__(self, token: str, kernel_id: str) -> None:
        self.token = token
        self.kernel_id = kernel_id
        self.host = "127.0.0.1"
        self.port = 0
        self.created: list[dict[str, Any]] = []
        self.interrupted: list[str] = []
        self.deleted: list[str] = []
        self.saw_token_in_query = False
        self._server: asyncio.AbstractServer | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = (await reader.readline()).decode("utf-8", errors="replace").strip()
            if not req_line:
                return
            parts = req_line.split(" ")
            method, path = parts[0], parts[1]
            headers: dict[str, str] = {}
            while True:
                line = (await reader.readline()).decode("utf-8", errors="replace")
                if line in ("\r\n", "\n", ""):
                    break
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_len = int(headers.get("content-length", "0"))
            body = await reader.readexactly(content_len) if content_len > 0 else b""

            if "token=" in path:
                self.saw_token_in_query = True
            if headers.get("authorization") != f"token {self.token}":
                await self._write(writer, 403, {"error": "forbidden"})
                return

            if method == "POST" and path == "/api/kernels":
                payload = json.loads(body.decode("utf-8") or "{}")
                self.created.append(payload)
                await self._write(
                    writer,
                    201,
                    {"id": self.kernel_id, "name": payload.get("name", "python3")},
                )
            elif method == "POST" and path == f"/api/kernels/{self.kernel_id}/interrupt":
                self.interrupted.append(self.kernel_id)
                await self._write(writer, 204, None)
            elif method == "DELETE" and path == f"/api/kernels/{self.kernel_id}":
                self.deleted.append(self.kernel_id)
                await self._write(writer, 204, None)
            elif method == "GET" and path == f"/api/kernels/{self.kernel_id}":
                await self._write(writer, 200, {"id": self.kernel_id, "name": "python3"})
            else:
                await self._write(writer, 404, {"error": "not found"})
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    @staticmethod
    async def _write(
        writer: asyncio.StreamWriter, status: int, body: dict[str, Any] | None
    ) -> None:
        raw = b"" if body is None else json.dumps(body).encode("utf-8")
        reason = HTTPStatus(status).phrase
        header = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode()
        writer.write(header + raw)
        await writer.drain()

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, self.host, 0)
        sock = next(iter(self._server.sockets))
        self.port = int(sock.getsockname()[1])

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()


class FakeCLI(RSIBoxCLI):
    """In-memory RSIBoxCLI returning the mock server endpoints and tracking stop calls."""

    def __init__(self, conn: JupyterConnectionInfo) -> None:
        super().__init__()
        self._conn = conn
        self.stopped_boxes: list[str] = []

    async def astart_jupyter(self, *args: Any, **kwargs: Any) -> JupyterConnectionInfo:
        return self._conn

    async def astop_box(self, box_id: str) -> None:
        self.stopped_boxes.append(box_id)


async def _send_shell(
    sock: zmq.asyncio.Socket,
    key: bytes,
    msg_type: str,
    content: dict[str, Any],
    *,
    buffers: tuple[bytes, ...] = (),
) -> str:
    msg_id = f"req-{uuid.uuid4().hex[:10]}"
    msg = JupyterMessage(
        channel="shell",
        header={
            "msg_id": msg_id,
            "msg_type": msg_type,
            "session": "test-session",
            "version": "5.3",
        },
        parent_header={},
        metadata={},
        content=content,
        buffers=buffers,
    )
    frames = message_to_zmq_frames(msg, key=key, identities=())
    await sock.send_multipart(frames)
    return msg_id


@pytest.mark.asyncio
async def test_provisioner_end_to_end_execute_interrupt_reconnect_and_shutdown() -> None:
    token = "a" * 64
    ws_server = MockJupyterServer(token=token)
    rest_server = MockJupyterRESTServer(token=token, kernel_id=ws_server.kernel_id)
    await ws_server.start()
    await rest_server.start()

    conn = JupyterConnectionInfo(
        box_id="sbx_e2e",
        url=rest_server.url,
        ws_url=ws_server.ws_url,
        token=token,
        port=ws_server.port,
        region="us-west-2",
        created=True,
    )
    cli = FakeCLI(conn)
    provisioner = RSIBoxKernelProvisioner(
        cli=cli,
        reconnect_base_delay=0.05,
        reconnect_max_delay=0.2,
        ping_interval=30.0,
    )

    ctx = zmq.asyncio.Context()
    shell_sock = ctx.socket(zmq.DEALER)
    iopub_sock = ctx.socket(zmq.SUB)
    hb_sock = ctx.socket(zmq.REQ)

    try:
        kwargs = await provisioner.pre_launch()
        info = await provisioner.launch_kernel(kwargs.get("cmd", []))
        assert provisioner.has_process is True
        assert await provisioner.poll() is None
        assert provisioner.active_remote_kernel_id == ws_server.kernel_id
        assert provisioner.bridge is not None
        assert provisioner.bridge.negotiated_subprotocol == WS_V1_SUBPROTOCOL

        raw_key: str | bytes = info["key"]
        key = raw_key.encode() if isinstance(raw_key, str) else raw_key
        ip = info["ip"]
        shell_sock.connect(f"tcp://{ip}:{info['shell_port']}")
        iopub_sock.setsockopt(zmq.SUBSCRIBE, b"")
        iopub_sock.connect(f"tcp://{ip}:{info['iopub_port']}")
        hb_sock.connect(f"tcp://{ip}:{info['hb_port']}")
        await asyncio.sleep(0.05)  # allow ZMQ SUB subscription handshake

        # 1. Local heartbeat works directly on loopback.
        await hb_sock.send(b"ping-hb")
        assert await asyncio.wait_for(hb_sock.recv(), timeout=3.0) == b"ping-hb"

        # 2. kernel_info_request -> kernel_info_reply over ZMQ <-> WS v1.
        req_id = await _send_shell(shell_sock, key, "kernel_info_request", {})
        reply_frames = await asyncio.wait_for(shell_sock.recv_multipart(), timeout=3.0)
        reply = zmq_frames_to_message(reply_frames, channel="shell", key=key)
        assert reply.msg_type == "kernel_info_reply"
        assert reply.parent_msg_id == req_id
        assert reply.content["implementation"] == "rsibox-mock"

        # 3. execute_request with binary buffer -> iopub stream + shell execute_reply.
        exec_id = await _send_shell(
            shell_sock,
            key,
            "execute_request",
            {"code": "1 + 1"},
            buffers=(b"\x01\x02\x03gpu",),
        )
        iopub_frames = await asyncio.wait_for(iopub_sock.recv_multipart(), timeout=3.0)
        iopub_msg = zmq_frames_to_message(iopub_frames, channel="iopub", key=key)
        assert iopub_msg.msg_type == "stream"
        assert iopub_msg.parent_msg_id == exec_id
        assert iopub_msg.content["text"] == "executed:1 + 1"
        assert iopub_msg.buffers == (b"\x01\x02\x03gpu",)

        exec_reply_frames = await asyncio.wait_for(shell_sock.recv_multipart(), timeout=3.0)
        exec_reply = zmq_frames_to_message(exec_reply_frames, channel="shell", key=key)
        assert exec_reply.msg_type == "execute_reply"
        assert exec_reply.content["status"] == "ok"
        assert exec_reply.buffers == (b"\x01\x02\x03gpu",)

        # 4. SIGINT maps to POST /api/kernels/{id}/interrupt with auth header.
        await provisioner.send_signal(signal.SIGINT)
        assert rest_server.interrupted == [ws_server.kernel_id]

        # 5. Simulate transient network drop -> local hb stays alive & bridge auto-reconnects!
        assert len(ws_server.ws_connections) == 1
        await ws_server.ws_connections[0].close(code=1011, reason="simulated drop")

        # Heartbeat stays responsive during reconnect.
        await hb_sock.send(b"ping-during-blip")
        assert await asyncio.wait_for(hb_sock.recv(), timeout=3.0) == b"ping-during-blip"

        # Wait for automatic reconnect to the SAME kernel ID.
        for _ in range(40):
            if provisioner.bridge.connect_count >= 2 and provisioner.bridge.is_connected:
                break
            await asyncio.sleep(0.05)
        assert provisioner.bridge.connect_count >= 2
        assert provisioner.active_remote_kernel_id == ws_server.kernel_id

        # Execute works seamlessly after reconnect!
        post_id = await _send_shell(shell_sock, key, "execute_request", {"code": "after_drop"})
        post_reply_frames = await asyncio.wait_for(shell_sock.recv_multipart(), timeout=3.0)
        post_reply = zmq_frames_to_message(post_reply_frames, channel="shell", key=key)
        assert post_reply.parent_msg_id == post_id
        assert post_reply.content["status"] == "ok"

        # 6. Default shutdown deletes remote kernel but does NOT stop the sandbox!
        await provisioner.terminate()
        await provisioner.cleanup()
        assert provisioner.has_process is False
        assert await provisioner.poll() == 0
        assert rest_server.deleted == [ws_server.kernel_id]
        assert cli.stopped_boxes == []
        assert ws_server.saw_token_in_query is False
        assert rest_server.saw_token_in_query is False
    finally:
        shell_sock.close(linger=0)
        iopub_sock.close(linger=0)
        hb_sock.close(linger=0)
        ctx.term()
        await ws_server.stop()
        await rest_server.stop()


@pytest.mark.asyncio
async def test_provisioner_auto_stop_on_shutdown_flag() -> None:
    token = "b" * 64
    ws_server = MockJupyterServer(token=token, kernel_id="kern-autostop")
    rest_server = MockJupyterRESTServer(token=token, kernel_id=ws_server.kernel_id)
    await ws_server.start()
    await rest_server.start()

    conn = JupyterConnectionInfo(
        box_id="sbx_autostop",
        url=rest_server.url,
        ws_url=ws_server.ws_url,
        token=token,
    )
    cli = FakeCLI(conn)
    provisioner = RSIBoxKernelProvisioner(cli=cli, auto_stop_on_shutdown=True)

    try:
        kwargs = await provisioner.pre_launch()
        await provisioner.launch_kernel(kwargs.get("cmd", []))
        await provisioner.terminate()
        await provisioner.cleanup()
        assert rest_server.deleted == ["kern-autostop"]
        assert cli.stopped_boxes == ["sbx_autostop"]
        assert provisioner.box_id == ""
    finally:
        await ws_server.stop()
        await rest_server.stop()


@pytest.mark.asyncio
async def test_fallback_launcher_reads_connection_file(tmp_path: Path) -> None:
    token = "abcd" * 16
    ws_server = MockJupyterServer(token=token, kernel_id="kern-launcher")
    rest_server = MockJupyterRESTServer(token=token, kernel_id=ws_server.kernel_id)
    await ws_server.start()
    await rest_server.start()

    ports = allocate_loopback_ports(5, "127.0.0.1")
    conn_file = tmp_path / "kernel-test.json"
    conn_file.write_text(
        json.dumps(
            {
                "ip": "127.0.0.1",
                "transport": "tcp",
                "shell_port": ports[0],
                "iopub_port": ports[1],
                "stdin_port": ports[2],
                "control_port": ports[3],
                "hb_port": ports[4],
                "signature_scheme": "hmac-sha256",
                "key": "launcher-key",
            }
        ),
        encoding="utf-8",
    )

    conn = JupyterConnectionInfo(
        box_id="sbx_launch",
        url=rest_server.url,
        ws_url=ws_server.ws_url,
        token=token,
    )
    cli = FakeCLI(conn)

    task = asyncio.create_task(run_launcher(conn_file, cli=cli))
    ctx = zmq.asyncio.Context()
    hb_sock = ctx.socket(zmq.REQ)
    try:
        for _ in range(40):
            if ws_server.ws_connect_count >= 1:
                break
            await asyncio.sleep(0.05)
        assert ws_server.ws_connect_count == 1

        hb_sock.connect(f"tcp://127.0.0.1:{ports[4]}")
        await hb_sock.send(b"hello-launcher")
        assert await asyncio.wait_for(hb_sock.recv(), timeout=3.0) == b"hello-launcher"

        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        assert rest_server.deleted == ["kern-launcher"]
        assert cli.stopped_boxes == []
    finally:
        hb_sock.close(linger=0)
        ctx.term()
        await ws_server.stop()
        await rest_server.stop()


# ---------------------------------------------------------------------------
# Regression tests for bridge / provisioner / launcher lifecycle bugs.
# ---------------------------------------------------------------------------


@dataclass
class _ScriptedWSServer:
    """WebSocket server that rejects handshakes with ``reject_status`` or closes at once."""

    reject_status: HTTPStatus | None = None
    accept_first: int = 0
    connects: int = 0
    handshakes: int = 0
    port: int = 0
    _server: Any = None

    def _process_request(self, connection: ServerConnection, request: Request) -> Response | None:
        self.handshakes += 1
        if self.reject_status is not None and self.handshakes > self.accept_first:
            return connection.respond(self.reject_status, "rejected\n")
        return None

    async def _handler(self, ws: ServerConnection) -> None:
        self.connects += 1
        await ws.close(code=1000, reason="clean close")

    async def start(self) -> None:
        self._server = await serve(
            self._handler,
            "127.0.0.1",
            0,
            subprotocols=[Subprotocol(WS_V1_SUBPROTOCOL)],
            process_request=self._process_request,
        )
        self.port = int(next(iter(self._server.sockets)).getsockname()[1])

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    async def stop(self) -> None:
        self._server.close()
        await self._server.wait_closed()


def _bridge_conn_info() -> dict[str, Any]:
    return {"ip": "127.0.0.1", "transport": "tcp", "key": b"k", "signature_scheme": "hmac-sha256"}


@pytest.mark.asyncio
async def test_bridge_backs_off_after_clean_remote_close() -> None:
    """A remote that accepts then closes cleanly must not cause a hot reconnect loop."""
    server = _ScriptedWSServer()
    await server.start()
    bridge = ZmqWsBridge(
        connection_info=_bridge_conn_info(),
        ws_url=f"{server.ws_url}/api/kernels/k/channels",
        token="t" * 64,
        reconnect_base_delay=0.1,
        reconnect_max_delay=5.0,
    )
    try:
        await bridge.start()
        await asyncio.sleep(0.6)
        # Backoff 0.1 + 0.2 + 0.4 s allows at most ~3-4 connections in 0.6 s; the old
        # code reconnected immediately after every clean close (hundreds of times).
        assert 1 <= server.connects <= 4
        assert bridge.is_running
    finally:
        await bridge.stop()
        await server.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [HTTPStatus.FORBIDDEN, HTTPStatus.NOT_FOUND])
async def test_bridge_gives_up_on_fatal_handshake_status(status: HTTPStatus) -> None:
    """Bad token / deleted kernel: fail fast instead of retrying forever."""
    server = _ScriptedWSServer(reject_status=status)
    await server.start()
    bridge = ZmqWsBridge(
        connection_info=_bridge_conn_info(),
        ws_url=f"{server.ws_url}/api/kernels/k/channels",
        token="secret-token-value-0123456789",
        reconnect_base_delay=0.01,
    )
    try:
        await bridge.start()
        with pytest.raises(BridgeConnectionError) as exc_info:
            async with asyncio.timeout(3.0):
                await bridge.wait_connected()
        assert str(int(status)) in str(exc_info.value)
        assert "secret-token-value" not in str(exc_info.value)
        assert bridge.fatal_error is not None
        assert bridge.is_running is False
        assert server.handshakes == 1
    finally:
        await bridge.stop()
        await server.stop()
    assert bridge._sockets == {}


def test_kernel_api_url_encodes_kernel_id() -> None:
    assert kernel_api_url("https://h/", "abc-123", "/channels") == (
        "https://h/api/kernels/abc-123/channels"
    )
    assert kernel_api_url("https://h", "../../api/status") == (
        "https://h/api/kernels/..%2F..%2Fapi%2Fstatus"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", [False, True])
async def test_failed_launch_only_deletes_kernels_it_created(existing: bool) -> None:
    token = "c" * 64
    ws_server = _ScriptedWSServer(reject_status=HTTPStatus.FORBIDDEN)
    rest_server = MockJupyterRESTServer(token=token, kernel_id="kern-leak")
    await ws_server.start()
    await rest_server.start()
    conn = JupyterConnectionInfo(
        box_id="sbx_leak", url=rest_server.url, ws_url=ws_server.ws_url, token=token
    )
    provisioner = RSIBoxKernelProvisioner(
        cli=FakeCLI(conn),
        connect_timeout=5.0,
        remote_kernel_id="kern-leak" if existing else "",
    )
    try:
        kwargs = await provisioner.pre_launch()
        with pytest.raises(BridgeConnectionError):
            await provisioner.launch_kernel(kwargs.get("cmd", []))
        assert rest_server.created == ([] if existing else [{"name": "python3"}])
        assert rest_server.deleted == ([] if existing else ["kern-leak"])
        assert provisioner.active_remote_kernel_id is None
        assert provisioner.has_process is False
    finally:
        await provisioner.cleanup()
        await ws_server.stop()
        await rest_server.stop()


@pytest.mark.asyncio
async def test_provisioner_reports_dead_kernel_when_remote_kernel_disappears() -> None:
    token = "d" * 64
    # First handshake succeeds (then the remote closes), every later one is a 404.
    ws_server = _ScriptedWSServer(reject_status=HTTPStatus.NOT_FOUND, accept_first=1)
    rest_server = MockJupyterRESTServer(token=token, kernel_id="kern-gone")
    await ws_server.start()
    await rest_server.start()
    conn = JupyterConnectionInfo(
        box_id="sbx_gone", url=rest_server.url, ws_url=ws_server.ws_url, token=token
    )
    provisioner = RSIBoxKernelProvisioner(
        cli=FakeCLI(conn), reconnect_base_delay=0.01, reconnect_max_delay=0.05
    )
    try:
        kwargs = await provisioner.pre_launch()
        info = await provisioner.launch_kernel(kwargs.get("cmd", []))
        assert provisioner.bridge is not None

        # Wait must resolve with exit code 1 (no deadlock), close sockets, and stop HB.
        exit_code = await asyncio.wait_for(provisioner.wait(), timeout=3.0)
        assert exit_code == 1
        assert await provisioner.poll() == 1
        assert provisioner.bridge._sockets == {}
        assert provisioner.bridge._tasks == []

        ctx = zmq.asyncio.Context()
        hb_sock = ctx.socket(zmq.REQ)
        hb_sock.setsockopt(zmq.LINGER, 0)
        hb_sock.setsockopt(zmq.RCVTIMEO, 200)
        try:
            hb_sock.connect(f"tcp://{info['ip']}:{info['hb_port']}")
            await hb_sock.send(b"ping-dead")
            with pytest.raises(zmq.Again):
                await hb_sock.recv()
        finally:
            hb_sock.close(linger=0)
            ctx.term()
    finally:
        await provisioner.terminate()
        await provisioner.cleanup()
        await ws_server.stop()
        await rest_server.stop()
    assert rest_server.deleted == ["kern-gone"]


@pytest.mark.asyncio
async def test_provisioner_preserves_nonzero_ports_on_restart() -> None:
    token = "e" * 64
    rest_server = MockJupyterRESTServer(token=token, kernel_id="kern-ports")
    await rest_server.start()
    conn = JupyterConnectionInfo(
        box_id="sbx_ports",
        url=rest_server.url,
        ws_url="ws://127.0.0.1:1",
        token=token,
    )

    class _FakeKernelManager:
        def __init__(self, ports: dict[str, int]) -> None:
            self.ip = "127.0.0.1"
            self.transport = "tcp"
            self.shell_port = ports["shell_port"]
            self.iopub_port = ports["iopub_port"]
            self.stdin_port = ports["stdin_port"]
            self.control_port = ports["control_port"]
            self.hb_port = ports["hb_port"]
            self.wrote = 0

        def write_connection_file(self, *, jupyter_session: str = "") -> None:
            _ = jupyter_session
            self.wrote += 1

        def get_connection_info(self) -> dict[str, Any]:
            return {
                "ip": self.ip,
                "transport": self.transport,
                "shell_port": self.shell_port,
                "iopub_port": self.iopub_port,
                "stdin_port": self.stdin_port,
                "control_port": self.control_port,
                "hb_port": self.hb_port,
                "signature_scheme": "hmac-sha256",
                "key": b"restart-key",
            }

    try:
        preset = allocate_loopback_ports(5, "127.0.0.1")
        km = _FakeKernelManager(
            {
                "shell_port": preset[0],
                "iopub_port": preset[1],
                "stdin_port": preset[2],
                "control_port": preset[3],
                "hb_port": preset[4],
            }
        )
        provisioner = RSIBoxKernelProvisioner(cli=FakeCLI(conn), parent=km)
        await provisioner.pre_launch()
        assert (
            provisioner.connection_info["shell_port"],
            provisioner.connection_info["iopub_port"],
            provisioner.connection_info["stdin_port"],
            provisioner.connection_info["control_port"],
            provisioner.connection_info["hb_port"],
        ) == tuple(preset)
        assert km.wrote == 1
        await provisioner.cleanup(restart=True)

        # Standalone provisioner (parent=None) also preserves existing non-zero ports.
        standalone = RSIBoxKernelProvisioner(cli=FakeCLI(conn))
        standalone.connection_info.update(
            {
                "shell_port": preset[0],
                "iopub_port": 0,
                "stdin_port": preset[2],
                "control_port": 0,
                "hb_port": preset[4],
            }
        )
        await standalone.pre_launch()
        assert standalone.connection_info["shell_port"] == preset[0]
        assert standalone.connection_info["stdin_port"] == preset[2]
        assert standalone.connection_info["hb_port"] == preset[4]
        assert int(standalone.connection_info["iopub_port"]) > 0
        assert int(standalone.connection_info["control_port"]) > 0
        await standalone.cleanup()
    finally:
        await rest_server.stop()


@pytest.mark.asyncio
async def test_provisioner_info_round_trips_and_cleanup_handles_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ClosableForward:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    fwd = _ClosableForward()
    conn = JupyterConnectionInfo(
        box_id="sbx_info",
        url="http://127.0.0.1:49100",
        ws_url="ws://127.0.0.1:49100",
        token="a" * 64,
        _forward=fwd,  # type: ignore[arg-type]
        port=9999,
        region="us-east-1",
        workspace="/root/work",
        python_path="/opt/venv/bin/python",
    )
    prov = RSIBoxKernelProvisioner(
        cli=FakeCLI(conn),
        project="proj-a",
        base_url="https://api.rsibox.test",
    )
    prov._conn = conn
    prov._active_remote_kernel_id = "kern-info"

    saved = await prov.get_provisioner_info()
    assert saved["port"] == 9999
    assert saved["workspace"] == "/root/work"
    assert saved["project"] == "proj-a"
    assert saved["base_url"] == "https://api.rsibox.test"

    restored = RSIBoxKernelProvisioner()
    await restored.load_provisioner_info(saved)
    assert restored.box_id == "sbx_info"
    assert restored.remote_kernel_id == "kern-info"
    assert restored.port == 9999
    assert restored.workspace == "/root/work"
    assert restored.project == "proj-a"
    assert restored.base_url == "https://api.rsibox.test"

    # Cancellation inside _delete_remote_kernel during pre_launch still closes conn & http.
    async def _fail_pre_launch(**kwargs: Any) -> dict[str, Any]:
        _ = kwargs
        prov._conn = conn
        prov._active_remote_kernel_id = "kern-info"
        prov._created_remote_kernel = True
        _ = prov._get_http()
        raise RuntimeError("boom")

    async def _cancel_delete(c: JupyterConnectionInfo, kid: str) -> None:
        _ = (c, kid)
        raise asyncio.CancelledError

    monkeypatch.setattr(prov, "_pre_launch", _fail_pre_launch)
    monkeypatch.setattr(prov, "_delete_remote_kernel", _cancel_delete)
    with pytest.raises(asyncio.CancelledError):
        await prov.pre_launch()
    assert fwd.closed is True
    assert prov._conn is None
    assert prov._http is None

    # cleanup(restart=False) closes an owned RSIBoxCLI; cleanup(restart=True) keeps it open.
    closed_count = 0

    class _OwnedCLI(RSIBoxCLI):
        async def aclose(self) -> None:
            nonlocal closed_count
            closed_count += 1

    owned_prov = RSIBoxKernelProvisioner()
    owned_prov._cli = _OwnedCLI()
    await owned_prov.cleanup(restart=True)
    assert closed_count == 0
    assert owned_prov._cli is not None
    await owned_prov.cleanup(restart=False)
    assert closed_count == 1
    assert owned_prov._cli is None


@pytest.mark.asyncio
async def test_ws_sender_preserves_message_on_cancelled_error() -> None:
    bridge = ZmqWsBridge(
        connection_info=_bridge_conn_info(),
        ws_url="ws://127.0.0.1:1/api/kernels/k/channels",
        token="t" * 64,
    )
    msg = JupyterMessage(
        channel="shell",
        header={"msg_id": "m1", "msg_type": "kernel_info_request", "session": "s", "version": "5.3"},
        parent_header={},
        metadata={},
        content={},
    )

    class _CancellingWS:
        async def send(self, frame: bytes | str) -> None:
            _ = frame
            raise asyncio.CancelledError

    # Reconnect path (`_stop_event` not set): message must be pushed back for resend.
    await bridge._outbound.put(msg)
    with pytest.raises(asyncio.CancelledError):
        await bridge._ws_sender(_CancellingWS(), WS_V1_SUBPROTOCOL)  # type: ignore[arg-type]
    assert bridge._pending_resend == [msg]

    # Stop path (`_stop_event` set): cancelled send must not re-queue.
    bridge._pending_resend.clear()
    await bridge._outbound.put(msg)

    class _StopAndCancelWS:
        async def send(self, frame: bytes | str) -> None:
            _ = frame
            bridge._stop_event.set()
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await bridge._ws_sender(_StopAndCancelWS(), WS_V1_SUBPROTOCOL)  # type: ignore[arg-type]
    assert bridge._pending_resend == []


@pytest.mark.asyncio
async def test_launcher_cleans_up_when_bridge_cannot_connect(tmp_path: Path) -> None:
    token = "f" * 64
    ws_server = _ScriptedWSServer(reject_status=HTTPStatus.FORBIDDEN)
    rest_server = MockJupyterRESTServer(token=token, kernel_id="kern-launch-fail")
    await ws_server.start()
    await rest_server.start()
    ports = allocate_loopback_ports(5, "127.0.0.1")
    conn_file = tmp_path / "kernel.json"
    conn_file.write_text(
        json.dumps(
            {
                "ip": "127.0.0.1",
                "transport": "tcp",
                "shell_port": ports[0],
                "iopub_port": ports[1],
                "stdin_port": ports[2],
                "control_port": ports[3],
                "hb_port": ports[4],
                "signature_scheme": "hmac-sha256",
                "key": "k",
            }
        ),
        encoding="utf-8",
    )
    conn = JupyterConnectionInfo(
        box_id="sbx_lf", url=rest_server.url, ws_url=ws_server.ws_url, token=token
    )
    try:
        with pytest.raises(BridgeConnectionError):
            await run_launcher(conn_file, cli=FakeCLI(conn), connect_timeout=5.0)
        assert rest_server.deleted == ["kern-launch-fail"]
        # Local ZMQ ports were released.
        ctx = zmq.Context()
        try:
            for port in ports:
                sock = ctx.socket(zmq.ROUTER)
                sock.setsockopt(zmq.LINGER, 0)
                sock.bind(f"tcp://127.0.0.1:{port}")
                sock.close()
        finally:
            ctx.term()
    finally:
        await ws_server.stop()
        await rest_server.stop()
