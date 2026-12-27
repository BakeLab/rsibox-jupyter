"""Local loopback ZMQ <-> single authenticated remote Jupyter WebSocket bridge.

Bridges 5 local 127.0.0.1 ZMQ sockets (ROUTER for shell/control/stdin, PUB for iopub,
REP for hb) to 1 authenticated remote Jupyter channels
WebSocket using ``Authorization: token <token>`` headers.

Design highlights:
- Uses ``v1.kernel.websocket.jupyter.org`` binary framing only.
- Sends WebSocket PING keepalives every 30s.
- Answers ZMQ heartbeat (``hb``) locally so brief Wi-Fi drops never kill local clients.
- Exponential-backoff auto-reconnect preserves remote kernel ID and GPU VRAM.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import zmq
import zmq.asyncio
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import InvalidStatus, WebSocketException
from websockets.typing import Subprotocol

from rsibox_jupyter.cli import redact_secrets
from rsibox_jupyter.wire import (
    WS_V1_SUBPROTOCOL,
    JupyterMessage,
    WireProtocolError,
    decode_ws_message,
    encode_ws_message,
    message_to_zmq_frames,
    zmq_frames_to_message,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from websockets.asyncio.client import ClientConnection

logger = logging.getLogger(__name__)

_ROUTED_CHANNELS = ("shell", "control", "stdin")
_MAX_ROUTING_ENTRIES = 4096
# HTTP statuses on the WebSocket upgrade that will never succeed on retry: bad/expired
# token or the remote kernel no longer exists. Retrying forever would leave local
# clients talking to a dead kernel (the local heartbeat keeps answering).
_FATAL_HANDSHAKE_STATUSES = frozenset({401, 403, 404, 410})


class BridgeConnectionError(ConnectionError):
    """Raised when the bridge permanently fails to reach the remote kernel."""


def allocate_loopback_ports(count: int = 5, host: str = "127.0.0.1") -> list[int]:
    """Reserve ``count`` distinct ephemeral TCP ports on loopback."""
    sockets: list[socket.socket] = []
    ports: list[int] = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind((host, 0))
            ports.append(int(sock.getsockname()[1]))
            sockets.append(sock)
    finally:
        for sock in sockets:
            sock.close()
    return ports


class ZmqWsBridge:
    """Asyncio bridge between 5 local ZMQ sockets and 1 remote Jupyter channels WebSocket."""

    def __init__(
        self,
        *,
        connection_info: Mapping[str, Any],
        ws_url: str,
        token: str,
        kernel_id: str = "",
        ping_interval: float = 30.0,
        ping_timeout: float = 20.0,
        reconnect_base_delay: float = 0.5,
        reconnect_max_delay: float = 30.0,
        max_queue_size: int = 1024,
    ) -> None:
        self.connection_info: dict[str, Any] = dict(connection_info)
        self.ws_url = ws_url
        self._token = token
        self.kernel_id = kernel_id
        self.ping_interval = ping_interval
        self.ping_timeout = ping_timeout
        self.reconnect_base_delay = reconnect_base_delay
        self.reconnect_max_delay = reconnect_max_delay

        raw_key = self.connection_info.get("key", b"")
        if isinstance(raw_key, str):
            self._key = raw_key.encode("utf-8")
        else:
            self._key = bytes(raw_key)
        self._scheme = str(self.connection_info.get("signature_scheme", "hmac-sha256"))

        self._ctx: zmq.asyncio.Context | None = None
        self._sockets: dict[str, zmq.asyncio.Socket] = {}
        self._tasks: list[asyncio.Task[None]] = []
        self._outbound: asyncio.Queue[JupyterMessage] = asyncio.Queue(maxsize=max_queue_size)
        self._pending_resend: list[JupyterMessage] = []
        self._routing: OrderedDict[str, tuple[bytes, ...]] = OrderedDict()
        self._last_identities: dict[str, tuple[bytes, ...]] = {}

        self._stop_event = asyncio.Event()
        self._connected_event = asyncio.Event()
        self._stopped_event = asyncio.Event()
        self._stop_lock = asyncio.Lock()
        self._running = False
        self._active_ws: ClientConnection | None = None
        self.connect_count = 0
        self.negotiated_subprotocol: str | None = None
        self.fatal_error: BridgeConnectionError | None = None

    @property
    def is_running(self) -> bool:
        return self._running and not self._stop_event.is_set()

    @property
    def is_connected(self) -> bool:
        return self._connected_event.is_set()

    def _bind_sockets(self) -> None:
        ip = str(self.connection_info.get("ip", "127.0.0.1"))
        transport = str(self.connection_info.get("transport", "tcp"))
        if transport != "tcp":
            raise ValueError(f"ZmqWsBridge only supports tcp transport, got {transport!r}")

        self._ctx = zmq.asyncio.Context()
        specs = (
            ("shell", "shell_port", zmq.ROUTER),
            ("control", "control_port", zmq.ROUTER),
            ("stdin", "stdin_port", zmq.ROUTER),
            ("iopub", "iopub_port", zmq.PUB),
            ("hb", "hb_port", zmq.REP),
        )
        try:
            for name, port_key, sock_type in specs:
                sock = self._ctx.socket(sock_type)
                sock.setsockopt(zmq.LINGER, 0)
                self._sockets[name] = sock
                port = int(self.connection_info.get(port_key, 0))
                if port == 0:
                    bound_port = sock.bind_to_random_port(f"tcp://{ip}")
                    self.connection_info[port_key] = bound_port
                else:
                    sock.bind(f"tcp://{ip}:{port}")
        except Exception:
            self._close_sockets()
            raise

    def _close_sockets(self) -> None:
        for sock in self._sockets.values():
            with contextlib.suppress(Exception):
                sock.close(linger=0)
        self._sockets.clear()
        if self._ctx is not None:
            with contextlib.suppress(Exception):
                self._ctx.term()
            self._ctx = None

    async def start(self) -> dict[str, Any]:
        """Bind local ZMQ sockets and start background bridge & reconnect tasks."""
        if self._running:
            return dict(self.connection_info)

        self._stop_event.clear()
        self._stopped_event.clear()
        self._connected_event.clear()
        self.fatal_error = None
        self._bind_sockets()
        self._running = True

        self._tasks = [
            asyncio.create_task(self._hb_loop(), name="rsibox-zmq-hb"),
            asyncio.create_task(self._ws_loop(), name="rsibox-ws-loop"),
            *(
                asyncio.create_task(self._zmq_reader_loop(channel), name=f"rsibox-zmq-{channel}")
                for channel in _ROUTED_CHANNELS
            ),
        ]
        return dict(self.connection_info)

    async def wait_connected(self) -> None:
        """Wait until the remote WebSocket connection has been established.

        Raises :class:`BridgeConnectionError` if the bridge gives up (e.g. the remote
        rejected the token or the kernel no longer exists) or is stopped first, instead
        of blocking until the caller's timeout.
        """
        if self._connected_event.is_set():
            return
        connected = asyncio.ensure_future(self._connected_event.wait())
        stopped = asyncio.ensure_future(self._stop_event.wait())
        try:
            await asyncio.wait({connected, stopped}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in (connected, stopped):
                if not waiter.done():
                    waiter.cancel()
            await asyncio.gather(connected, stopped, return_exceptions=True)
        # Judge by which waiter fired, not by the event's current state: a connection
        # that was established and then dropped again still counts as connected.
        if connected.done() and not connected.cancelled():
            return
        if self.fatal_error is not None:
            raise self.fatal_error
        raise BridgeConnectionError("bridge stopped before the remote kernel connected")

    async def wait_stopped(self) -> None:
        """Wait until the bridge has fully stopped."""
        await self._stopped_event.wait()

    async def wait_finished(self) -> None:
        """Wait until the bridge is asked to stop or permanently loses the remote kernel."""
        await self._stop_event.wait()

    async def stop(self) -> None:
        """Gracefully shut down the WebSocket connection, tasks, and local ZMQ sockets."""
        async with self._stop_lock:
            if self._stopped_event.is_set() or (not self._running and not self._tasks):
                self._stopped_event.set()
                return

            self._stop_event.set()
            self._running = False
            self._connected_event.clear()

            ws = self._active_ws
            if ws is not None:
                with contextlib.suppress(WebSocketException, OSError):
                    await ws.close()

            for task in self._tasks:
                if not task.done():
                    task.cancel()
            if self._tasks:
                await asyncio.gather(*self._tasks, return_exceptions=True)
                self._tasks.clear()

            self._close_sockets()
            self._stopped_event.set()

    def _record_routing(self, msg: JupyterMessage) -> None:
        if msg.identities:
            self._last_identities[msg.channel] = msg.identities
            if msg.msg_id:
                self._routing[msg.msg_id] = msg.identities
                self._routing.move_to_end(msg.msg_id)
                while len(self._routing) > _MAX_ROUTING_ENTRIES:
                    self._routing.popitem(last=False)

    async def _hb_loop(self) -> None:
        """Respond to local ZMQ heartbeat pings directly to survive transient network drops."""
        hb_sock = self._sockets["hb"]
        while not self._stop_event.is_set():
            try:
                payload = await hb_sock.recv()
                await hb_sock.send(payload)
            except zmq.ZMQError:
                if self._stop_event.is_set():
                    break
                await asyncio.sleep(0.05)

    async def _zmq_reader_loop(self, channel: str) -> None:
        """Read multipart ZMQ messages from a local ROUTER socket and enqueue for WS send."""
        sock = self._sockets[channel]
        while not self._stop_event.is_set():
            try:
                frames = await sock.recv_multipart()
            except zmq.ZMQError:
                if self._stop_event.is_set():
                    break
                await asyncio.sleep(0.05)
                continue

            try:
                msg = zmq_frames_to_message(
                    frames,
                    channel=channel,
                    key=self._key,
                    scheme=self._scheme,
                )
            except WireProtocolError as exc:
                logger.warning("Dropping invalid local ZMQ message on %s: %s", channel, exc)
                continue

            self._record_routing(msg)
            await self._outbound.put(msg)

    async def _dispatch_to_zmq(self, msg: JupyterMessage) -> None:
        """Forward a decoded WebSocket message to the matching local ZMQ socket."""
        if msg.channel == "iopub":
            topic = (
                f"kernel.{self.kernel_id}.{msg.msg_type}".encode()
                if self.kernel_id
                else msg.msg_type.encode("utf-8")
            )
            frames = message_to_zmq_frames(
                msg,
                key=self._key,
                scheme=self._scheme,
                identities=(topic,),
            )
            await self._sockets["iopub"].send_multipart(frames)
            return

        if msg.channel in _ROUTED_CHANNELS:
            identities = self._routing.get(msg.parent_msg_id) or self._last_identities.get(
                msg.channel
            )
            if not identities:
                logger.debug(
                    "No ZMQ routing identity for %s message %s (parent=%s); dropping",
                    msg.channel,
                    msg.msg_type,
                    msg.parent_msg_id,
                )
                return
            frames = message_to_zmq_frames(
                msg,
                key=self._key,
                scheme=self._scheme,
                identities=identities,
            )
            await self._sockets[msg.channel].send_multipart(frames)

    async def _ws_sender(self, ws: ClientConnection, subprotocol: str | None) -> None:
        while not self._stop_event.is_set():
            if self._pending_resend:
                msg = self._pending_resend.pop(0)
            else:
                msg = await self._outbound.get()
            wire_frame = encode_ws_message(msg, subprotocol=subprotocol)
            try:
                await ws.send(wire_frame)
            except BaseException:
                # Preserve unsent message for automatic resend after reconnect, including
                # when `_serve_connection` cancels `_ws_sender` on a dropped WebSocket.
                if not self._stop_event.is_set():
                    self._pending_resend.insert(0, msg)
                raise

    async def _ws_receiver(self, ws: ClientConnection, subprotocol: str | None) -> None:
        async for raw_frame in ws:
            if self._stop_event.is_set():
                break
            try:
                msg = decode_ws_message(raw_frame, subprotocol=subprotocol)
            except WireProtocolError as exc:
                logger.warning("Dropping malformed remote WebSocket frame: %s", exc)
                continue
            await self._dispatch_to_zmq(msg)

    async def _serve_connection(self, ws: ClientConnection) -> None:
        """Pump messages over one established WebSocket until it closes or we stop."""
        sender = asyncio.create_task(
            self._ws_sender(ws, self.negotiated_subprotocol), name="rsibox-ws-send"
        )
        receiver = asyncio.create_task(
            self._ws_receiver(ws, self.negotiated_subprotocol), name="rsibox-ws-recv"
        )
        stop_waiter = asyncio.create_task(self._stop_event.wait(), name="rsibox-ws-stop")
        tasks: set[asyncio.Task[Any]] = {sender, receiver, stop_waiter}
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        for task in done:
            if task is not stop_waiter and not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    raise exc

    def _redact(self, text: str) -> str:
        return redact_secrets(text, (self._token,))

    async def _ws_loop(self) -> None:
        """Maintain the remote WebSocket with 30s PING keepalive and exponential-backoff reconnect."""
        loop = asyncio.get_running_loop()
        delay = self.reconnect_base_delay
        headers = {"Authorization": f"token {self._token}"}
        subprotocols = [Subprotocol(WS_V1_SUBPROTOCOL)]

        try:
            while not self._stop_event.is_set():
                reason = "connection closed by remote"
                connected_at: float | None = None
                try:
                    async with ws_connect(
                        self.ws_url,
                        additional_headers=headers,
                        subprotocols=subprotocols,
                        ping_interval=self.ping_interval,
                        ping_timeout=self.ping_timeout,
                        max_size=None,
                    ) as ws:
                        if ws.subprotocol != WS_V1_SUBPROTOCOL:
                            self._fail("remote Jupyter Server must support WebSocket v1")
                            return
                        connected_at = loop.time()
                        self._active_ws = ws
                        self.negotiated_subprotocol = ws.subprotocol
                        self.connect_count += 1
                        self._connected_event.set()
                        logger.info(
                            "Connected RSIBox WebSocket bridge (%s, subprotocol=%s)",
                            self._redact(self.ws_url),
                            self.negotiated_subprotocol,
                        )
                        try:
                            await self._serve_connection(ws)
                        finally:
                            self._active_ws = None
                            self._connected_event.clear()
                except InvalidStatus as exc:
                    status = exc.response.status_code
                    if status in _FATAL_HANDSHAKE_STATUSES:
                        self._fail(
                            f"remote Jupyter server rejected the kernel WebSocket with HTTP "
                            f"{status} ({self._redact(self.ws_url)})"
                        )
                        return
                    reason = self._redact(str(exc))
                except (
                    OSError,
                    TimeoutError,
                    WebSocketException,
                    WireProtocolError,
                    zmq.ZMQError,
                ) as exc:
                    reason = self._redact(str(exc) or type(exc).__name__)
                except Exception as exc:
                    reason = self._redact(str(exc) or type(exc).__name__)

                self._active_ws = None
                self._connected_event.clear()
                if self._stop_event.is_set():
                    break
                # A connection that stayed up for a while resets the backoff; one that drops
                # right after the handshake (or a clean remote close) must still back off,
                # otherwise the loop reconnects in a tight, CPU-burning cycle.
                if (
                    connected_at is not None
                    and loop.time() - connected_at >= self.reconnect_max_delay
                ):
                    delay = self.reconnect_base_delay
                logger.warning(
                    "RSIBox WebSocket disconnected (%s); reconnecting in %.2fs", reason, delay
                )
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                delay = min(delay * 2.0, self.reconnect_max_delay)
        finally:
            if self.fatal_error is not None and not self._stop_lock.locked():
                current = asyncio.current_task()
                siblings = [task for task in self._tasks if task is not current]
                for task in siblings:
                    if not task.done():
                        task.cancel()
                if siblings:
                    await asyncio.gather(*siblings, return_exceptions=True)
                self._tasks.clear()
                self._close_sockets()
                self._stopped_event.set()

    def _fail(self, message: str) -> None:
        """Permanently stop bridging; ``poll()`` will report the kernel as dead."""
        logger.error("RSIBox WebSocket bridge giving up: %s", message)
        self.fatal_error = BridgeConnectionError(message)
        self._running = False
        self._connected_event.clear()
        self._stop_event.set()
        current = asyncio.current_task()
        for task in self._tasks:
            if task is not current and not task.done():
                task.cancel()
