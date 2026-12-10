# A-05: Bitcoin Core RPC boundary

The adapter's built-in transport and injected-callable guard allow exactly
eight methods and the argument shapes used by the regtest validator:
getblockchaininfo, getnetworkinfo, getconnectioncount, decodepsbt,
finalizepsbt, decoderawtransaction, gettxout and testmempoolaccept.
Finalization extracts transaction bytes; testmempoolaccept tests acceptance
without broadcasting. No signing, wallet mutation, network-control or
broadcast method is permitted. The former denylist remains a compatibility
constant only.

Configure a root loopback endpoint (for example http://127.0.0.1:18443).
localhost is mapped directly to IPv4; DNS names, non-loopback overrides,
URL credentials, wallet paths, query strings and fragments are rejected.
Direct HTTP connections do not follow redirects or use proxy environment
variables. HTTPS uses the standard certificate validation; plain HTTP on
loopback still assumes the local OS and RPC endpoint are trusted. Use a
dedicated regtest Bitcoin Core instance, scoped RPC credentials, and OS
access controls. An authenticated RPC connection does not prove the node
is uncompromised.

Use exactly one credential source: user/password or the local Core cookie.
Credential fields are excluded from configuration repr, cookie reads are
bounded, and remote response bodies/transport exceptions are not returned
as error details. Each request uses a fresh random ID, checked against the
JSON-RPC 1.0 response. Duplicate JSON keys, nonfinite constants, non-200
HTTP responses, missing envelope fields and oversized bodies fail closed.
The socket timeout bounds individual blocking operations, not total
transaction wall-clock time. No automatic retry is performed.

Injected RPC callables remain a trusted testing/integration boundary:
the adapter constrains method and arguments, but cannot enforce the
callable's implementation, network behavior, or truthfulness. Tests
simulate transport; live Bitcoin Core validation remains a separate gate.
