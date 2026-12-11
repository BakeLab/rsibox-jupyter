"""Pure, zero-network Jupyter Wire Protocol v5 <-> Jupyter Server WebSocket codec.

Supports:
- ZMQ multipart frames with ``<IDS|MSG>`` delimiter, HMAC-SHA256 signing/verification,
  and trailing binary buffer frames.
- Jupyter Server WebSocket v1 binary framing (``v1.kernel.websocket.jupyter.org``).
- Legacy Jupyter Server WebSocket JSON framing (text JSON + big-endian uint32 binary
  framing when binary buffers are present).
"""

from __future__ import annotations

import hashlib
import hmac
import itertools
import json
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

ZMQ_DELIMITER = b"<IDS|MSG>"
WS_V1_SUBPROTOCOL = "v1.kernel.websocket.jupyter.org"
VALID_CHANNELS = frozenset({"shell", "iopub", "stdin", "control"})

_DIGEST_ALGORITHMS = {
    "hmac-sha256": hashlib.sha256,
    "hmac-sha512": hashlib.sha512,
    "hmac-sha1": hashlib.sha1,
}


class WireProtocolError(ValueError):
    """Raised when a ZMQ or WebSocket Jupyter wire frame is malformed or fails HMAC verification."""


@dataclass(frozen=True, slots=True)
class JupyterMessage:
    """Decoded Jupyter Wire Protocol v5 message."""

    channel: str
    header: dict[str, Any]
    parent_header: dict[str, Any]
    metadata: dict[str, Any]
    content: dict[str, Any]
    buffers: tuple[bytes, ...] = ()
    identities: tuple[bytes, ...] = ()

    def __post_init__(self) -> None:
        if self.channel not in VALID_CHANNELS:
            raise WireProtocolError(f"Unsupported Jupyter channel: {self.channel!r}")

    @property
    def msg_id(self) -> str:
        val = self.header.get("msg_id")
        return str(val) if val is not None else ""

    @property
    def msg_type(self) -> str:
        val = self.header.get("msg_type")
        return str(val) if val is not None else ""

    @property
    def parent_msg_id(self) -> str:
        val = self.parent_header.get("msg_id")
        return str(val) if val is not None else ""


def _resolve_digest(scheme: str) -> Any:
    normalized = scheme.lower().strip()
    digest = _DIGEST_ALGORITHMS.get(normalized)
    if digest is None:
        raise WireProtocolError(f"Unsupported signature scheme: {scheme!r}")
    return digest


def _encode_json_dict(value: dict[str, Any], field_name: str) -> bytes:
    if not isinstance(value, dict):
        raise WireProtocolError(f"Jupyter message {field_name} must be a JSON object")
    try:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise WireProtocolError(f"Failed to serialize Jupyter {field_name}: {exc}") from exc


def _decode_json_dict(raw: bytes | str, field_name: str) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray, memoryview)) else raw
        parsed = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WireProtocolError(f"Invalid JSON in Jupyter {field_name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise WireProtocolError(f"Jupyter message {field_name} must decode to a JSON object")
    return parsed


def sign_zmq_parts(
    json_parts: Sequence[bytes],
    key: bytes,
    scheme: str = "hmac-sha256",
) -> bytes:
    """Compute the Jupyter Wire Protocol v5 HMAC hex digest for the 4 JSON sections."""
    if len(json_parts) != 4:
        raise WireProtocolError(f"Expected 4 JSON sections for signing, got {len(json_parts)}")
    if not key:
        return b""
    digest = _resolve_digest(scheme)
    mac = hmac.new(key, digestmod=digest)
    for part in json_parts:
        mac.update(part)
    return mac.hexdigest().encode("ascii")


def verify_zmq_signature(
    json_parts: Sequence[bytes],
    signature: bytes,
    key: bytes,
    scheme: str = "hmac-sha256",
) -> None:
    """Verify the HMAC signature on a ZMQ Jupyter wire frame."""
    if not key:
        return
    expected = sign_zmq_parts(json_parts, key, scheme=scheme)
    if not hmac.compare_digest(signature, expected):
        raise WireProtocolError("HMAC signature verification failed on ZMQ message")


def zmq_frames_to_message(
    frames: Sequence[bytes],
    *,
    channel: str,
    key: bytes,
    scheme: str = "hmac-sha256",
) -> JupyterMessage:
    """Decode and verify a ZMQ multipart frame list into a :class:`JupyterMessage`."""
    if channel not in VALID_CHANNELS:
        raise WireProtocolError(f"Unsupported Jupyter channel: {channel!r}")

    try:
        delim_idx = list(frames).index(ZMQ_DELIMITER)
    except ValueError as exc:
        raise WireProtocolError("Missing <IDS|MSG> delimiter in ZMQ frames") from exc

    identities = tuple(bytes(f) for f in frames[:delim_idx])
    rest = [bytes(f) for f in frames[delim_idx + 1 :]]
    if len(rest) < 5:
        raise WireProtocolError(
            f"Truncated ZMQ message: expected at least 5 frames after <IDS|MSG>, got {len(rest)}"
        )

    signature = rest[0]
    json_parts = rest[1:5]
    buffers = tuple(rest[5:])

    verify_zmq_signature(json_parts, signature, key, scheme=scheme)

    header = _decode_json_dict(json_parts[0], "header")
    parent_header = _decode_json_dict(json_parts[1], "parent_header")
    metadata = _decode_json_dict(json_parts[2], "metadata")
    content = _decode_json_dict(json_parts[3], "content")

    return JupyterMessage(
        channel=channel,
        header=header,
        parent_header=parent_header,
        metadata=metadata,
        content=content,
        buffers=buffers,
        identities=identities,
    )


def message_to_zmq_frames(
    msg: JupyterMessage,
    *,
    key: bytes,
    scheme: str = "hmac-sha256",
    identities: Sequence[bytes] | None = None,
) -> list[bytes]:
    """Encode and HMAC-sign a :class:`JupyterMessage` into ZMQ multipart frames."""
    json_parts = [
        _encode_json_dict(msg.header, "header"),
        _encode_json_dict(msg.parent_header, "parent_header"),
        _encode_json_dict(msg.metadata, "metadata"),
        _encode_json_dict(msg.content, "content"),
    ]
    signature = sign_zmq_parts(json_parts, key, scheme=scheme)
    idents = list(msg.identities if identities is None else identities)
    return [
        *idents,
        ZMQ_DELIMITER,
        signature,
        *json_parts,
        *(bytes(b) for b in msg.buffers),
    ]


def encode_ws_v1(msg: JupyterMessage) -> bytes:
    """Serialize a :class:`JupyterMessage` into Jupyter Server WebSocket v1 binary framing.

    Wire layout (``v1.kernel.websocket.jupyter.org``):
    - ``uint64 LE`` ``offset_number`` (= ``len(parts) + 1``, minimum 6)
    - ``offset_number`` ``uint64 LE`` byte offsets marking start of each part and end of final part
    - Concatenated parts: ``[channel, header, parent_header, metadata, content, *buffers]``
    """
    parts = [
        msg.channel.encode("utf-8"),
        _encode_json_dict(msg.header, "header"),
        _encode_json_dict(msg.parent_header, "parent_header"),
        _encode_json_dict(msg.metadata, "metadata"),
        _encode_json_dict(msg.content, "content"),
        *(bytes(b) for b in msg.buffers),
    ]
    offset_number = len(parts) + 1
    offset = 8 * (1 + offset_number)
    offsets = [offset]
    for part in parts:
        offset += len(part)
        offsets.append(offset)

    header_prefix = struct.pack(f"<{1 + offset_number}Q", offset_number, *offsets)
    return b"".join([header_prefix, *parts])


def decode_ws_v1(payload: bytes) -> JupyterMessage:
    """Deserialize a Jupyter Server WebSocket v1 binary frame into a :class:`JupyterMessage`."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise WireProtocolError("WebSocket v1 frame must be bytes")
    data = bytes(payload)
    if len(data) < 8:
        raise WireProtocolError("Truncated WebSocket v1 frame: missing offset count")

    (offset_number,) = struct.unpack_from("<Q", data, 0)
    if offset_number < 6:
        raise WireProtocolError(
            f"Malformed WebSocket v1 frame: expected at least 6 offsets, got {offset_number}"
        )

    header_end = 8 * (1 + offset_number)
    if len(data) < header_end:
        raise WireProtocolError("Truncated WebSocket v1 frame: offset table exceeds payload")

    offsets = struct.unpack_from(f"<{offset_number}Q", data, 8)
    if offsets[0] < header_end or offsets[-1] > len(data):
        raise WireProtocolError("Malformed WebSocket v1 frame: offsets out of bounds")
    for prev, curr in itertools.pairwise(offsets):
        if curr < prev:
            raise WireProtocolError("Malformed WebSocket v1 frame: offsets are not monotonic")

    slices = [data[start:end] for start, end in itertools.pairwise(offsets)]
    try:
        channel = slices[0].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WireProtocolError(f"Invalid UTF-8 channel in WebSocket v1 frame: {exc}") from exc

    header = _decode_json_dict(slices[1], "header")
    parent_header = _decode_json_dict(slices[2], "parent_header")
    metadata = _decode_json_dict(slices[3], "metadata")
    content = _decode_json_dict(slices[4], "content")
    buffers = tuple(slices[5:])

    return JupyterMessage(
        channel=channel,
        header=header,
        parent_header=parent_header,
        metadata=metadata,
        content=content,
        buffers=buffers,
    )


def encode_ws_json(msg: JupyterMessage) -> str | bytes:
    """Serialize a :class:`JupyterMessage` for the legacy default Jupyter WebSocket protocol.

    When ``msg.buffers`` is empty, returns a UTF-8 JSON string.
    When ``msg.buffers`` is non-empty, returns Jupyter's legacy big-endian ``uint32``
    binary framing (``nbufs = len(buffers) + 1`` followed by ``nbufs`` offsets).
    """
    envelope: dict[str, Any] = {
        "channel": msg.channel,
        "header": msg.header,
        "parent_header": msg.parent_header,
        "metadata": msg.metadata,
        "content": msg.content,
    }
    if not msg.buffers:
        envelope["buffers"] = []
        return json.dumps(envelope, separators=(",", ":"), ensure_ascii=False)

    json_bytes = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    parts = [json_bytes, *(bytes(b) for b in msg.buffers)]
    nbufs = len(parts)
    offset = 4 * (1 + nbufs)
    offsets: list[int] = []
    for part in parts:
        offsets.append(offset)
        offset += len(part)

    prefix = struct.pack(f"!{1 + nbufs}I", nbufs, *offsets)
    return b"".join([prefix, *parts])


def decode_ws_json(payload: str | bytes) -> JupyterMessage:
    """Deserialize a legacy Jupyter WebSocket text JSON or big-endian binary frame."""
    buffers: tuple[bytes, ...] = ()
    if isinstance(payload, (bytes, bytearray, memoryview)):
        data = bytes(payload)
        if len(data) < 8:
            raise WireProtocolError("Truncated legacy binary WebSocket frame")
        (nbufs,) = struct.unpack_from("!I", data, 0)
        if nbufs < 1:
            raise WireProtocolError(f"Invalid legacy binary WebSocket buffer count: {nbufs}")
        table_end = 4 * (1 + nbufs)
        if len(data) < table_end:
            raise WireProtocolError("Truncated legacy binary WebSocket offset table")
        offsets = list(struct.unpack_from(f"!{nbufs}I", data, 4))
        offsets.append(len(data))
        if offsets[0] < table_end or offsets[-1] > len(data):
            raise WireProtocolError("Legacy binary WebSocket offsets out of bounds")
        for prev, curr in itertools.pairwise(offsets):
            if curr < prev:
                raise WireProtocolError("Legacy binary WebSocket offsets are not monotonic")
        envelope = _decode_json_dict(data[offsets[0] : offsets[1]], "envelope")
        buffers = tuple(data[start:end] for start, end in itertools.pairwise(offsets[1:]))
    elif isinstance(payload, str):
        envelope = _decode_json_dict(payload, "envelope")
    else:
        raise WireProtocolError(f"Unsupported WebSocket payload type: {type(payload).__name__}")

    channel = envelope.get("channel")
    if not isinstance(channel, str):
        raise WireProtocolError("Missing or non-string 'channel' in WebSocket JSON message")

    for section in ("header", "parent_header", "metadata", "content"):
        val = envelope.get(section)
        if not isinstance(val, dict):
            raise WireProtocolError(f"Missing or non-object {section!r} in WebSocket JSON message")

    return JupyterMessage(
        channel=channel,
        header=envelope["header"],
        parent_header=envelope["parent_header"],
        metadata=envelope["metadata"],
        content=envelope["content"],
        buffers=buffers,
    )


def encode_ws_message(msg: JupyterMessage, *, subprotocol: str | None) -> str | bytes:
    """Encode a message using WebSocket v1 binary framing if negotiated, else legacy JSON."""
    if subprotocol == WS_V1_SUBPROTOCOL:
        return encode_ws_v1(msg)
    return encode_ws_json(msg)


def decode_ws_message(payload: str | bytes, *, subprotocol: str | None) -> JupyterMessage:
    """Decode a WebSocket frame according to the negotiated subprotocol."""
    if subprotocol == WS_V1_SUBPROTOCOL:
        if isinstance(payload, str):
            return decode_ws_json(payload)
        return decode_ws_v1(payload)
    return decode_ws_json(payload)
