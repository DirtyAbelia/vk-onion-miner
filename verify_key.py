#!/usr/bin/env python3
"""Independent zero-dependency verifier for Tor v3 Ed25519 hidden service keys."""

import base64
import hashlib
import pathlib
import sys

P = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493
ED_D = (-121665 * pow(121666, P - 2, P)) % P
BY = (4 * pow(5, P - 2, P)) % P
BX = pow((BY * BY - 1) * pow(ED_D * BY * BY + 1, P - 2, P), (P + 3) // 8, P)
if (BX * BX * (ED_D * BY * BY + 1) - (BY * BY - 1)) % P != 0:
    BX = (BX * pow(2, (P - 1) // 4, P)) % P
if BX & 1:
    BX = (-BX) % P


def ed_add(p1, p2):
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = (y1 - x1) * (y2 - x2) % P
    b = (y1 + x1) * (y2 + x2) % P
    c = 2 * ED_D * t1 * t2 % P
    d = 2 * z1 * z2 % P
    e, f, g, h = (b - a) % P, (d - c) % P, (d + c) % P, (b + a) % P
    return (e * f % P, g * h % P, f * g % P, e * h % P)


def ed_smul(k, pt=(BX, BY, 1, BX * BY % P)):
    r = (0, 1, 1, 0)
    while k > 0:
        if k & 1:
            r = ed_add(r, pt)
        pt = ed_add(pt, pt)
        k >>= 1
    return r


def ed_encode(pt):
    zi = pow(pt[2], P - 2, P)
    out = bytearray((pt[1] * zi % P).to_bytes(32, "little"))
    out[31] |= ((pt[0] * zi % P) & 1) << 7
    return bytes(out)


def verify_dir(path: pathlib.Path) -> str:
    sec = (path / "hs_ed25519_secret_key").read_bytes()
    pub = (path / "hs_ed25519_public_key").read_bytes()
    host = (path / "hostname").read_text(encoding="utf-8").strip()

    assert len(sec) == 96, f"Expected 96-byte secret key, got {len(sec)}"
    assert sec[:32] == b"== ed25519v1-secret: type0 ==\x00\x00\x00", "Invalid secret key header"
    assert len(pub) == 64, f"Expected 64-byte public key, got {len(pub)}"
    assert pub[:32] == b"== ed25519v1-public: type0 ==\x00\x00\x00", "Invalid public key header"

    a_bytes, rh, pk = sec[32:64], sec[64:96], pub[32:64]
    assert (a_bytes[0] & 7) == 0, "Scalar low 3 bits are not cleared"
    assert (a_bytes[31] & 0xC0) == 0x40, "Scalar high clamping bits invalid"

    a_int = int.from_bytes(a_bytes, "little")
    a_pt = ed_smul(a_int)
    assert ed_encode(a_pt) == pk, "Public key does not match secret scalar"

    chk = hashlib.sha3_256(b".onion checksum" + pk + b"\x03").digest()[:2]
    onion = base64.b32encode(pk + chk + b"\x03").decode("ascii").lower() + ".onion"
    assert onion == host, f"Hostname mismatch: expected {onion}, got {host}"

    # Full Ed25519 sign & verify round-trip using expanded key (a, rh)
    msg = b"vk-onion-miner-self-test"
    r = int.from_bytes(hashlib.sha512(rh + msg).digest(), "little") % L
    r_pt = ed_smul(r)
    k_h = int.from_bytes(hashlib.sha512(ed_encode(r_pt) + pk + msg).digest(), "little") % L
    s = (r + k_h * a_int) % L
    assert ed_encode(ed_smul(s)) == ed_encode(ed_add(r_pt, ed_smul(k_h, a_pt))), "Signature verification failed"

    return onion


def main() -> int:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <directory.onion> [...]", file=sys.stderr)
        return 1
    for arg in sys.argv[1:]:
        onion = verify_dir(pathlib.Path(arg))
        print(f"ALL CHECKS PASSED: {onion}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
