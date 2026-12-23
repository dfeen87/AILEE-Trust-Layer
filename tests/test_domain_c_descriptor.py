"""Public deterministic vectors for Domain C's fixed descriptor profile."""
import os
from dataclasses import FrozenInstanceError

import pytest

from ailee.domains.wallet_governance.domain_c_descriptor import (
    NUMS_INTERNAL_KEY,
    DomainCDescriptorError,
    build_domain_c_descriptor,
)

# Public x-coordinates of G through 5G. The corresponding private scalars
# are public knowledge. NEVER use these fixtures to receive real funds.
KEYS = (
    "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798",
    "c6047f9441ed7d6d3045406e95c07cd85c778e4b8cef3ca7abac09b95c709ee5",
    "f9308a019258c31049344f85f89d5229b531c845836f99b08601f113bce036f9",
    "e493dbf1c10d80f3581e4904930b1404cc6c13900ee0758474fa94abe8c4cd13",
    "2f8bde4d1a07209355b4a7250a5c5128e88b84bddc619ab7cba8d569b240efe4",
)


@pytest.fixture(autouse=True)
def require_crypto():
    try:
        import ecdsa  # noqa: F401
    except ImportError:
        if os.environ.get("AILEE_REQUIRE_PSBT_RUNTIMES") == "1":
            pytest.fail("Required wallet ecdsa backend missing")
        pytest.skip("Install the wallet extra for public point arithmetic")


def _build(keys=KEYS):
    return build_domain_c_descriptor(keys[0], keys[1], tuple(keys[2:]))


def test_fixed_descriptor_golden_vector():
    # Independently calculated with SHA-256 and public secp256k1 point
    # arithmetic using a separate OpenSSL-backed reference calculation.
    # These are reference vectors, not Bitcoin Core consensus results.
    d = _build()
    assert d.canonical_descriptor == (
        f"tr({NUMS_INTERNAL_KEY},{{and_v(v:pk({KEYS[0]}),pk({KEYS[1]})),"
        f"and_v(v:multi_a(2,{','.join(KEYS[2:])}),older(10))}})"
    )
    assert d.descriptor_sha256 == "1c20c3fba30ca8f0f1b5e50b9ae230b6855cfd40d7866e8f16693e3736e29d9c"
    assert d.operational_script_hex == "20" + KEYS[0] + "ad20" + KEYS[1] + "ac"
    assert d.recovery_script_hex == (
        "20" + KEYS[2] + "ac20" + KEYS[3] + "ba20" + KEYS[4] + "ba529d5ab2"
    )
    assert d.operational_tapleaf_hash == "df6587a7f3cf367a076047bc0e85893cabb6b1430f9e95ffc0003dad6593ba33"
    assert d.recovery_tapleaf_hash == "477786bd148f9b6dcc3667fda0659f3928e97114c26849ebfd3fc1ba3d5775f0"
    assert d.merkle_root == "ad47877e35f37026031c7274cbdd2a0528af4ececf4327b63cfa92201c9c1917"
    assert d.tap_tweak == "b46b7128e60957951915ab3bc13d20bb9d37c22ecb5b06d7f6ba9f9673b98eaa"
    assert d.output_key_hex == "1a9ddb7f6d28e0f413c9a7ed912cafee311b7d64977263eaf31c06527d9cc62e"
    assert d.output_key_parity == 1
    assert d.script_pubkey_hex == "5120" + d.output_key_hex
    assert d.operational_control_block_hex == "c1" + NUMS_INTERNAL_KEY + d.recovery_tapleaf_hash
    assert d.recovery_control_block_hex == "c1" + NUMS_INTERNAL_KEY + d.operational_tapleaf_hash
    assert _build() == d
    with pytest.raises(FrozenInstanceError):
        d.output_key_hex = "bad"


@pytest.mark.parametrize("first,second", [(0, 1), (2, 3), (1, 4)])
def test_role_or_recovery_order_substitution_changes_commitments(first, second):
    keys = list(KEYS)
    keys[first], keys[second] = keys[second], keys[first]
    original, changed = _build(), _build(keys)
    assert original.descriptor_sha256 != changed.descriptor_sha256
    assert original.merkle_root != changed.merkle_root
    assert original.script_pubkey_hex != changed.script_pubkey_hex


@pytest.mark.parametrize("key", [
    "", "00" * 31, "ff" * 32, "00" * 32, "gg" * 32, KEYS[0].upper(),
    "02" + KEYS[0], NUMS_INTERNAL_KEY, KEYS[1],
])
def test_invalid_or_conflicting_role_key(key):
    with pytest.raises(DomainCDescriptorError):
        build_domain_c_descriptor(key, KEYS[1], KEYS[2:])


@pytest.mark.parametrize("network", ["mainnet", "testnet", "signet", "REGTEST", ""])
def test_regtest_only_profile(network):
    with pytest.raises(DomainCDescriptorError):
        build_domain_c_descriptor(KEYS[0], KEYS[1], KEYS[2:], network=network)


def test_invalid_recovery_key_collection():
    with pytest.raises(DomainCDescriptorError):
        build_domain_c_descriptor(KEYS[0], KEYS[1], KEYS[2:4])
    with pytest.raises(DomainCDescriptorError):
        build_domain_c_descriptor(KEYS[0], KEYS[1], (KEYS[2], KEYS[2], KEYS[4]))
