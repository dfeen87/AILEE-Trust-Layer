"""Independent ML-DSA IPC client for ephemeral qualification only."""
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA65PublicKey
DOMAIN = b"ailee-domain-c-ipc-request/v2\x00"
HELLO = b"ailee-domain-c-ipc-server/v2\x00"
RESPONSE = b"ailee-domain-c-ipc-response/v2\x00"


def exchange(exe, enrollment, state, anchor, key, operation, payload=None,
             *, signature_override=None, mutate=None, trailing=b"", body_override=None,
             abort_after_challenge=False, server_key_path=None, expected_server=None,
             capture_frame=None, response_mutator=None):
    assert server_key_path is not None
    pinned = expected_server or json.loads(enrollment.read_bytes())["ipc_server_key"]
    server_public = MLDSA65PublicKey.from_public_bytes(bytes.fromhex(pinned))
    # Unique private endpoint per one-shot supervisor invocation.
    with tempfile.TemporaryDirectory(prefix="aipc-") as tmp:
        path = Path(tmp) / "sock"
        process = subprocess.Popen(
            [exe, str(enrollment), str(state), "ipc-once", str(anchor), str(path), str(server_key_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        response = b""
        signed = None
        try:
            deadline = time.monotonic() + 5
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(12)
                while True:
                    try:
                        client.connect(str(path))
                        break
                    except (FileNotFoundError, ConnectionRefusedError):
                        if process.poll() is not None or time.monotonic() >= deadline:
                            raise RuntimeError("IPC endpoint did not start")
                        time.sleep(0.01)
                def exact(n):
                    result = b""
                    while len(result) < n:
                        part = client.recv(n - len(result))
                        if not part:
                            raise RuntimeError("short IPC challenge")
                        result += part
                    return result
                client_nonce = os.urandom(32)
                client.sendall(client_nonce)
                nonce = exact(32)
                proof = exact(3309)
                session = client_nonce + nonce + hashlib.sha256(enrollment.read_bytes()).digest()
                try:
                    server_public.verify(proof, HELLO + session)
                except Exception:
                    process.kill()
                    out, err = process.communicate(timeout=15)
                    assert not out
                    return subprocess.CompletedProcess([], 1, "", "server_authentication_failed"), None
                if abort_after_challenge:
                    process.kill()
                    out, err = process.communicate(timeout=15)
                    assert not out
                    return subprocess.CompletedProcess([], process.returncode, '', err), None
                body = body_override if body_override is not None else json.dumps({
                    "operation": operation,
                    "payload_json": "" if payload is None else json.dumps(payload),
                }, separators=(",", ":")).encode()
                length = struct.pack(">I", len(body))
                message = DOMAIN + session + length + body
                signed = key.sign(message)
                signature = signed if signature_override is None else signature_override
                if mutate is not None:
                    body = mutate(body)
                client.sendall(length + body + signature + trailing)
                client.shutdown(socket.SHUT_WR)
                while True:
                    part = client.recv(8192)
                    if not part:
                        break
                    response += part
                    assert len(response) <= 503_313
            out, err = process.communicate(timeout=15)
            assert not out, "server must not release results on stdout"
            if process.returncode == 0:
                # Capture or alter only at the receiving test endpoint. The
                # service itself does not contain an injection mechanism.
                if capture_frame is not None:
                    capture_frame.append(response)
                if response_mutator is not None:
                    response = response_mutator(response)
                try:
                    response = verify_response(server_public, session, message, response)
                except (ValueError, InvalidSignature):
                    return subprocess.CompletedProcess([], 1, "", "response_authentication_failed"), signed
            else:
                assert not response, "unexpected response bytes on rejected operation"
            return subprocess.CompletedProcess([], process.returncode, response.decode(), err), signed
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()


def verify_response(public, session, request_message, frame):
    if len(frame) < 4 + 3309:
        raise ValueError("short response")
    size = struct.unpack(">I", frame[:4])[0]
    if not 0 < size <= 500_000 or len(frame) != 4 + size + 3309:
        raise ValueError("response framing mismatch")
    body = frame[4:4 + size]
    public.verify(frame[-3309:], RESPONSE + session +
                  hashlib.sha256(request_message).digest() + frame[:4] + body)
    return body
