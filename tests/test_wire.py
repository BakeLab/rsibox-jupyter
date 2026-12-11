"""Unit tests for the pure Jupyter Wire Protocol v5 <-> WebSocket codec."""

from __future__ import annotations

import struct

import pytest
from jupyter_server.services.kernels.connection.channels import (
    deserialize_msg_from_ws_v1,
    serialize_msg_to_ws_v1,
)

from rsibox_jupyter.wire import (
    WS_V1_SUBPROTOCOL,
    ZMQ_DELIMITER,
    JupyterMessage,
    WireProtocolError,
    decode_ws_json,
    decode_ws_message,
    decode_ws_v1,
    encode_ws_json,
    encode_ws_message,
    encode_ws_v1,
    message_to_zmq_frames,
    zmq_frames_to_message,
)


def _sample_message(*, buffers: tuple[bytes, ...] = ()) -> JupyterMessage:
    return JupyterMessage(
        channel="shell",
        header={
            "msg_id": "msg-001",
            "session": "sess-001",
            "username": "alice",
            "date": "2026-12-10T00:00:00Z",
            "msg_type": "execute_request",
            "version": "5.3",
        },
        parent_header={"msg_id": "parent-000"},
        metadata={"cellId": "c1"},
        content={"code": "print('hello')", "silent": False},
        buffers=buffers,
        identities=(b"client-ident-1",),
    )


def test_zmq_roundtrip_with_hmac_and_binary_buffers() -> None:
    key = b"super-secret-zmq-hmac-key"
    msg = _sample_message(buffers=(b"\x00\x01\x02tensor", b"\xff\xfe\xfdpayload"))

    frames = message_to_zmq_frames(msg, key=key)
    assert frames[0] == b"client-ident-1"
    assert frames[1] == ZMQ_DELIMITER
    assert len(frames[2]) == 64  # hex sha256 digest

    decoded = zmq_frames_to_message(frames, channel="shell", key=key)
    assert decoded == msg
    assert decoded.msg_id == "msg-001"
    assert decoded.msg_type == "execute_request"
    assert decoded.parent_msg_id == "parent-000"


def test_ws_v1_roundtrip_and_jupyter_server_interop() -> None:
    msg = _sample_message(buffers=(b"\x00\x11\x22\x33", b"second-buf"))
    encoded = encode_ws_v1(msg)

    # Interop check: official jupyter_server v1 deserializer must parse our frame cleanly.
    channel, parts = deserialize_msg_from_ws_v1(encoded)
    assert channel == "shell"
    assert len(parts) == 6  # 4 JSON dicts + 2 binary buffers
    assert parts[4] == b"\x00\x11\x22\x33"
    assert parts[5] == b"second-buf"

    # Interop check: our decoder must parse official jupyter_server v1 frames cleanly.
    re_encoded = serialize_msg_to_ws_v1(parts, channel)
    decoded = decode_ws_v1(re_encoded)
    assert decoded.channel == msg.channel
    assert decoded.header == msg.header
    assert decoded.parent_header == msg.parent_header
    assert decoded.metadata == msg.metadata
    assert decoded.content == msg.content
    assert decoded.buffers == msg.buffers


def test_ws_json_text_and_legacy_binary_buffers_roundtrip() -> None:
    text_msg = _sample_message()
    raw_text = encode_ws_json(text_msg)
    assert isinstance(raw_text, str)
    decoded_text = decode_ws_json(raw_text)
    assert decoded_text.header == text_msg.header
    assert decoded_text.buffers == ()

    bin_msg = _sample_message(buffers=(b"\xde\xad\xbe\xef", b"buf2"))
    raw_bin = encode_ws_json(bin_msg)
    assert isinstance(raw_bin, bytes)
    decoded_bin = decode_ws_json(raw_bin)
    assert decoded_bin.content == bin_msg.content
    assert decoded_bin.buffers == (b"\xde\xad\xbe\xef", b"buf2")


def test_subprotocol_dispatch() -> None:
    msg = _sample_message(buffers=(b"abc",))
    v1_payload = encode_ws_message(msg, subprotocol=WS_V1_SUBPROTOCOL)
    assert isinstance(v1_payload, bytes)
    assert decode_ws_message(v1_payload, subprotocol=WS_V1_SUBPROTOCOL).buffers == (b"abc",)

    legacy_payload = encode_ws_message(_sample_message(), subprotocol=None)
    assert isinstance(legacy_payload, str)
    assert decode_ws_message(legacy_payload, subprotocol=None).msg_id == "msg-001"


def test_malformed_frames_rejected() -> None:
    key = b"secret-key"
    frames = message_to_zmq_frames(_sample_message(), key=key)

    # Tampered signature
    bad_sig = list(frames)
    bad_sig[2] = b"0" * 64
    with pytest.raises(WireProtocolError, match="HMAC"):
        zmq_frames_to_message(bad_sig, channel="shell", key=key)

    # Tampered content
    bad_content = list(frames)
    bad_content[6] = b'{"code":"tampered"}'
    with pytest.raises(WireProtocolError, match="HMAC"):
        zmq_frames_to_message(bad_content, channel="shell", key=key)

    # Missing delimiter
    with pytest.raises(WireProtocolError, match="delimiter"):
        zmq_frames_to_message([b"a", b"b", b"c"], channel="shell", key=key)

    # Truncated after delimiter
    with pytest.raises(WireProtocolError, match="Truncated"):
        zmq_frames_to_message([ZMQ_DELIMITER, b"sig", b"{}"], channel="shell", key=key)

    # Invalid channel
    with pytest.raises(WireProtocolError, match="channel"):
        JupyterMessage(
            channel="invalid",
            header={},
            parent_header={},
            metadata={},
            content={},
        )

    # Malformed WS v1: too few offsets
    with pytest.raises(WireProtocolError, match="at least 6 offsets"):
        decode_ws_v1(struct.pack("<Q", 3))

    # Malformed WS v1: non-monotonic offsets
    bad_offsets = struct.pack("<7Q", 6, 56, 60, 58, 62, 64, 66) + b"0" * 20
    with pytest.raises(WireProtocolError, match="monotonic"):
        decode_ws_v1(bad_offsets)

    # Malformed legacy JSON: non-object header
    with pytest.raises(WireProtocolError, match="header"):
        decode_ws_json(
            '{"channel":"shell","header":[],"parent_header":{},"metadata":{},"content":{}}'
        )
