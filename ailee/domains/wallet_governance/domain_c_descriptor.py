"""Public-only reference construction for the fixed Domain C research profile.

Not a signer, generic Miniscript compiler, or proof of consensus acceptance.
The resulting scripts are network-independent; the API is scoped to regtest
research and must not be used to receive real funds.
"""
from dataclasses import dataclass
import hashlib
from typing import Tuple

NUMS_INTERNAL_KEY = "50929b74c1a04954b78b4b6035e97a5e078a5a0f28ec96d547bfee9ace803ac0"
TAPLEAF_VERSION = 0xC0
RECOVERY_DELAY_BLOCKS = 10


class DomainCDescriptorError(ValueError):
    """Invalid or unsupported public descriptor input."""


@dataclass(frozen=True)
class DomainCDescriptor:
    canonical_descriptor: str
    descriptor_sha256: str
    operational_script_hex: str
    recovery_script_hex: str
    operational_tapleaf_hash: str
    recovery_tapleaf_hash: str
    merkle_root: str
    tap_tweak: str
    output_key_hex: str
    output_key_parity: int
    script_pubkey_hex: str
    operational_control_block_hex: str
    recovery_control_block_hex: str


def _tagged_hash(tag: str, payload: bytes) -> bytes:
    tag_hash = hashlib.sha256(tag.encode("ascii")).digest()
    return hashlib.sha256(tag_hash + tag_hash + payload).digest()


def _tapleaf(script: bytes) -> bytes:
    # Both fixed-profile scripts are shorter than 253 bytes.
    if len(script) >= 253:
        raise DomainCDescriptorError("unsupported script length")
    return _tagged_hash("TapLeaf", bytes((TAPLEAF_VERSION, len(script))) + script)


def _decode_xonly(key: str) -> bytes:
    if (type(key) is not str or len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)):
        raise DomainCDescriptorError("expected canonical lowercase x-only public key")
    return bytes.fromhex(key)


def build_domain_c_descriptor(
    enforcer_key: str,
    operator_key: str,
    recovery_keys: Tuple[str, str, str],
    *,
    network: str = "regtest",
) -> DomainCDescriptor:
    """Derive the exact fixed two-leaf public descriptor and BIP-341 artifacts.

    Uses the optional existing wallet ecdsa dependency for public point
    validation and addition. No private key or signing method is accepted.
    Only the specified key roles, leaf order and ten-block recovery are allowed.
    """
    if network != "regtest":
        raise DomainCDescriptorError("only regtest research is supported")
    if type(recovery_keys) is not tuple or len(recovery_keys) != 3:
        raise DomainCDescriptorError("exactly three ordered recovery keys required")
    key_strings = (enforcer_key, operator_key, *recovery_keys)
    keys = tuple(_decode_xonly(key) for key in key_strings)
    nums = bytes.fromhex(NUMS_INTERNAL_KEY)
    if len(set(keys)) != 5 or nums in keys:
        raise DomainCDescriptorError("all five role keys must be distinct from each other and NUMS")

    try:
        from ecdsa import SECP256k1, VerifyingKey, MalformedPointError
        from ecdsa.ellipticcurve import INFINITY
    except ImportError as exc:
        raise DomainCDescriptorError("wallet ecdsa dependency is required") from exc

    def lift_even(key: bytes):
        # BIP-340 x-only public keys select the even-Y point.
        return VerifyingKey.from_string(
            b"\x02" + key, curve=SECP256k1, valid_encodings={"compressed"}
        ).pubkey.point

    try:
        for key in keys:
            lift_even(key)
        internal_point = lift_even(nums)
    except (MalformedPointError, ValueError) as exc:
        raise DomainCDescriptorError("invalid secp256k1 x-only public key") from exc

    kc, ko, r1, r2, r3 = keys
    # and_v(v:pk(K_C),pk(K_OP)): CHECKSIGVERIFY, CHECKSIG.
    operational = b"\x20" + kc + b"\xad\x20" + ko + b"\xac"
    # and_v(v:multi_a(2,R1,R2,R3),older(10)):
    # CHECKSIG, CHECKSIGADD, CHECKSIGADD, OP_2, NUMEQUALVERIFY, OP_10, CSV.
    recovery = (
        b"\x20" + r1 + b"\xac\x20" + r2 + b"\xba\x20" + r3
        + b"\xba\x52\x9d\x5a\xb2"
    )
    op_hash = _tapleaf(operational)
    rec_hash = _tapleaf(recovery)
    root = _tagged_hash("TapBranch", b"".join(sorted((op_hash, rec_hash))))
    tweak = _tagged_hash("TapTweak", nums + root)
    scalar = int.from_bytes(tweak, "big")
    if scalar >= SECP256k1.order:
        raise DomainCDescriptorError("invalid Taproot tweak")
    output_point = internal_point + SECP256k1.generator * scalar
    if output_point == INFINITY:
        raise DomainCDescriptorError("invalid Taproot output point")
    output_key = output_point.x().to_bytes(32, "big")
    parity = output_point.y() & 1
    control_prefix = bytes((TAPLEAF_VERSION | parity,)) + nums
    descriptor = (
        f"tr({NUMS_INTERNAL_KEY},{{and_v(v:pk({enforcer_key}),pk({operator_key})),"
        f"and_v(v:multi_a(2,{','.join(recovery_keys)}),older({RECOVERY_DELAY_BLOCKS}))}})"
    )
    return DomainCDescriptor(
        canonical_descriptor=descriptor,
        descriptor_sha256=hashlib.sha256(descriptor.encode("ascii")).hexdigest(),
        operational_script_hex=operational.hex(),
        recovery_script_hex=recovery.hex(),
        operational_tapleaf_hash=op_hash.hex(),
        recovery_tapleaf_hash=rec_hash.hex(),
        merkle_root=root.hex(),
        tap_tweak=tweak.hex(),
        output_key_hex=output_key.hex(),
        output_key_parity=parity,
        script_pubkey_hex=(b"\x51\x20" + output_key).hex(),
        operational_control_block_hex=(control_prefix + rec_hash).hex(),
        recovery_control_block_hex=(control_prefix + op_hash).hex(),
    )
