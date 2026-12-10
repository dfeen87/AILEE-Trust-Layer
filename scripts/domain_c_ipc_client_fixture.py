"""Independent ML-DSA IPC client for ephemeral qualification only."""
import hashlib
import json
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time

DOMAIN = b"ailee-domain-c-ipc-request/v1\x00"


def exchange(exe, enrollment, state, anchor, key, operation, payload=None,
             *, signature_override=None, mutate=None, trailing=b"", body_override=None,
             abort_after_challenge=False):
    # Unique private endpoint per one-shot supervisor invocation.
    with tempfile.TemporaryDirectory(prefix="aipc-") as tmp:
        path = Path(tmp) / "sock"
        process = subprocess.Popen(
            [exe, str(enrollment), str(state), "ipc-once", str(anchor), str(path)],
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
                nonce = exact(32)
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
                message = (DOMAIN + nonce + hashlib.sha256(enrollment.read_bytes()).digest()
                           + length + body)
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
                    assert len(response) <= 500_000
            out, err = process.communicate(timeout=15)
            assert not out, "server must not release results on stdout"
            return subprocess.CompletedProcess([], process.returncode, response.decode(), err), signed
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
