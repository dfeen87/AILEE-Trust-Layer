# Domain C authenticated IPC qualification (A-04.8)

Linux-only one-shot Unix-domain socket service. The trusted supervisor
invokes ipc-once with the fixed enrollment, state, continuity anchor and
socket paths. The endpoint lives in a private directory and is mode 0600.
Existing socket paths are never overwritten. One accepted connection,
one request, one response, then process exit. A fresh endpoint is required
for the next supervisor invocation. Accept and session deadlines use a
monotonic clock; partial reads/writes use the remaining deadline.

An enrolled distinct ML-DSA-65 client key (ipc_client_key) is disjoint from
reservation and evidence keys. The server sends 32 random bytes. The
client sends a u32 big-endian length, exact UTF-8 JSON command bytes and
3309-byte raw ML-DSA-65 signature, then half-closes its write side. The signed
message is ASCII ailee-domain-c-ipc-request/v1, NUL, server nonce, SHA-256
of exact enrollment bytes, length and command bytes. The command contains
operation and payload_json (a string containing exact request JSON or
empty for challenge). Maximum frame 500000 bytes; underlying operation
bounds remain. Trailing bytes, malformed fields, replayed signatures and
wrong pins fail. No generic signature or admin operation over IPC.

Provision and containment remain trusted local administrative operations.
IPC enrollment forbids direct CLI challenge, consume and fixture_cosign;
synthetic co-signing now requires an IPC client pin and continuity anchor.
Legacy unanchored public-only verification remains separately scoped.
The socket response is written and flushed inside the state operation,
while both continuity and state locks remain held. No successful response
on stdout; partial delivery does not refund a consumed nonce. Only synthetic
fixture signatures can leave the boundary; no new real signing capability.

The independent Python client signs the actual challenge and body. The
integrated fixture tests now route challenge/co-signature through IPC and
exercise wrong client key, replay, request mutation, trailing bytes, duplicate
fields, admin operations and direct CLI bypass, in addition to existing
cryptographic, continuity and concurrent-release tests.

Authentication is client-to-server. The client trusts the private socket
path and trusted supervisor; no cryptographic server authentication or
confidentiality is provided. Local files, parent directories and the same
UID/kernel remain trusted; this is not independent administrative isolation.
One-shot service can be denied by a client monopolizing its bounded session.
No daemon supervisor, separate UID deployment, external anchor transport,
remote TLS or real-funds signing is implemented. The transport signature
does not substitute for independent transaction authorization.
