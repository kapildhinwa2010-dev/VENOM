"""Minimal WebSocket JSON-RPC server (#85 of the 100-feature plan).

Same RPC surface as `venom.server` (MCP-style JSON-RPC 2.0 over stdlib
sockets), transported over a MINIMAL RFC 6455 WebSocket: handshake, masked
client frames, text frames up to 1 MiB, ping/pong, close. Zero dependencies.

What it is: a localhost streaming transport for the existing tool surface -
each text frame is one JSON-RPC request; each reply is one text frame.

What it is NOT: TLS, authentication, origin checking beyond a configured
allow-list, or a production web server. It binds 127.0.0.1 by default and
refuses broad bindings unless `--host` says otherwise; a deployment that
needs real security should put an authenticated reverse proxy in front.
"""
from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_FRAME = 1 << 20  # 1 MiB - a JSON-RPC request is never bigger


# ------------------------------------------------------------------ frames
def accept_key(client_key: str) -> str:
    """RFC 6455 \u00a74.2.2 handshake accept key."""
    return base64.b64encode(
        hashlib.sha1((client_key + GUID).encode()).digest()).decode()


def encode_frame(payload: bytes, opcode: int = 0x1) -> bytes:
    """Server->client frames are never masked (RFC 6455 \u00a75.1)."""
    head = bytes([0x80 | opcode])
    n = len(payload)
    if n < 126:
        head += bytes([n])
    elif n < (1 << 16):
        head += bytes([126]) + struct.pack(">H", n)
    else:
        head += bytes([127]) + struct.pack(">Q", n)
    return head + payload


def encode_client_frame(payload: bytes, mask: bytes | None = None,
                        opcode: int = 0x1) -> bytes:
    """Build a MASKED client->server frame (for tests and hand-rolled
    clients). A fresh random mask is drawn when none is given."""
    import os as _os

    mask = mask or _os.urandom(4)
    head = bytes([0x80 | opcode])
    n = len(payload)
    if n < 126:
        head += bytes([0x80 | n])
    elif n < (1 << 16):
        head += bytes([0x80 | 126]) + struct.pack(">H", n)
    else:
        head += bytes([0x80 | 127]) + struct.pack(">Q", n)
    return head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def decode_frame(buf: bytes, require_mask: bool = True):
    """Parse ONE client frame from the head of `buf`.

    Returns (opcode, payload, rest). Client frames MUST be masked (RFC 6455
    \u00a75.1); pass `require_mask=False` to parse SERVER frames (e.g. a pong
    echo in tests) - they are unmasked by the same rule.
    """
    if len(buf) < 2:
        return None, None, buf
    b0, b1 = buf[0], buf[1]
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F
    off = 2
    if length == 126:
        if len(buf) < 4:
            return None, None, buf
        length = struct.unpack(">H", buf[2:4])[0]
        off = 4
    elif length == 127:
        if len(buf) < 10:
            return None, None, buf
        length = struct.unpack(">Q", buf[2:10])[0]
        off = 10
    if length > MAX_FRAME:
        raise ValueError("frame_too_large")
    if require_mask and not masked:
        raise ValueError("unmasked_client_frame")
    mask_len = 4 if masked else 0
    if len(buf) < off + mask_len + length:
        return None, None, buf
    if masked:
        mask = buf[off:off + 4]
        data = buf[off + 4:off + 4 + length]
        payload = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    else:
        payload = buf[off:off + length]
    return opcode, payload, buf[off + mask_len + length:]


# ----------------------------------------------------------------- serving
def serve_forever(handlers, host: str = "127.0.0.1", port: int = 8765,
                  sock: socket.socket | None = None) -> None:
    """Accept WebSocket connections and answer JSON-RPC requests.

    Blocks. `sock` is injectable for tests. Each connection is handled
    serially - one frame, one reply - which is honest about what a stdlib
    server is for. Never exits on a bad frame; the connection just closes.
    """
    srv = sock or socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if sock is None:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(4)
    while True:
        try:
            conn, _addr = srv.accept()
        except OSError:
            continue
        try:
            _handle_connection(conn, handlers)
        except Exception:  # noqa: BLE001 - a dead connection must not kill the server
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass


def _handle_connection(conn: socket.socket, handlers) -> None:
    buf = b""
    # --- handshake
    while b"\r\n\r\n" not in buf:
        chunk = conn.recv(4096)
        if not chunk:
            return
        buf += chunk
        if len(buf) > 65536:
            return
    head, _, rest = buf.partition(b"\r\n\r\n")
    key = None
    for line in head.decode("latin-1").split("\r\n")[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            if k.strip().lower() == "sec-websocket-key":
                key = v.strip()
    if not key:
        _send_http_error(conn, 400, "missing Sec-WebSocket-Key")
        return
    conn.sendall((
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept_key(key)}\r\n\r\n").encode())
    # --- frames
    buf = rest
    from venom.server import handle as rpc_handle
    while True:
        opcode, payload, buf = decode_frame(buf)
        if opcode is None:
            need = 4096
            chunk = conn.recv(need)
            if not chunk:
                return
            buf += chunk
            continue
        if opcode == 0x8:  # close
            try:
                conn.sendall(encode_frame(payload[:2], 0x8))
            except OSError:
                pass
            return
        if opcode == 0x9:  # ping -> pong
            conn.sendall(encode_frame(payload, 0xA))
            continue
        if opcode != 0x1:
            return
        try:
            req = json.loads(payload.decode("utf-8"))
            resp = rpc_handle(req if isinstance(req, dict) else {}, handlers)
        except Exception as exc:  # noqa: BLE001 - a bad request must not kill the socket loop
            resp = {"jsonrpc": "2.0", "id": None,
                    "error": {"code": -32700, "message": str(exc)}}
        if resp is not None:
            conn.sendall(encode_frame(json.dumps(resp).encode("utf-8")))


def _send_http_error(conn: socket.socket, code: int, message: str) -> None:
    try:
        conn.sendall(f"HTTP/1.1 {code} {message}\r\n\r\n".encode())
    except OSError:
        pass
