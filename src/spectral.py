"""Exact spectral implementation of protocol.py for d=2**r, 1<=r<=16.

Messages remain (a=A-1, t, j). report_fast preserves reference RNG calls.
pack is deterministic postprocessing; bitpack supplies a real bit stream.
FWHT uses natural binary order and is unnormalized.
Simulation PRNG only; no production randomness claim.
"""
import math
import operator
from collections import OrderedDict
from functools import lru_cache

import numpy as np


# Preserve every field representation supported by protocol.py.
POLY = {
    1: 0x3, 2: 0x7, 3: 0xb, 4: 0x13, 5: 0x25,
    6: 0x43, 7: 0x83, 8: 0x11b, 9: 0x211, 10: 0x409,
}
MAX_MAP_BYTES = 256 << 20
_PLANS = OrderedDict()


def _degree(d):
    d = operator.index(d)
    if d < 2 or d > 65536 or d & (d - 1):
        raise ValueError("d must be a power of two in [2,65536]")
    return d.bit_length() - 1


def _ints(x, name):
    a = np.asarray(x)
    if a.size and a.dtype.kind not in "iu":
        raise ValueError(name + " must contain integers")
    if a.size and a.dtype.kind == "u":
        if np.any(a > np.uint64((1 << 63) - 1)):
            raise ValueError(name + " exceeds int64")
    return a.astype(np.int64, copy=False)


def _vec(x, name):
    a = _ints(x, name)
    if a.ndim != 1:
        raise ValueError(name + " must be one-dimensional")
    return a


def _ks(p, d):
    _degree(d)
    k = _vec(p["k"], "k")
    if not len(k) or np.any(k <= 0) or np.any(k >= d):
        raise ValueError("every cardinality must satisfy 0<k<d")
    return k


def _pmod(a, b):
    while a and a.bit_length() >= b.bit_length():
        a ^= b << (a.bit_length() - b.bit_length())
    return a


def _pgcd(a, b):
    while b:
        a, b = b, _pmod(a, b)
    return a


def _square_mod(a, p):
    z = 0
    for b in range(a.bit_length()):
        if (a >> b) & 1:
            z ^= 1 << (2 * b)
    return _pmod(z, p)


def is_irreducible(p, r):
    """Exact GF(2) test; primitive-element assumptions are unnecessary."""
    p, r = operator.index(p), operator.index(r)
    if not 1 <= r <= 16 or p <= 0 or p.bit_length() != r + 1:
        return False
    if not (p & 1):
        return False
    x = _pmod(2, p)
    y = x
    for j in range(1, r + 1):
        y = _square_mod(y, p)
        if j <= r // 2 and _pgcd(y ^ x, p) != 1:
            return False
    return y == x


@lru_cache(maxsize=16)
def field_poly(d):
    """Fixed legacy polynomials; deterministic validated extension."""
    r = _degree(d)
    d = operator.index(d)
    if r in POLY:
        p = POLY[r]
        if not is_irreducible(p, r):
            raise ValueError("invalid legacy field polynomial")
        return p
    for p in range(d + 1, 2 * d, 2):
        if is_irreducible(p, r):
            return p
    raise RuntimeError("no irreducible polynomial found")


def gf_mul(a, b, d):
    """Broadcastable exact multiplication, O(r) passes and O(output size)."""
    r, poly = _degree(d), field_poly(d)
    a, b = np.broadcast_arrays(_ints(a, "a"), _ints(b, "b"))
    if np.any(a < 0) or np.any(a >= d):
        raise ValueError("a outside field")
    if np.any(b < 0) or np.any(b >= d):
        raise ValueError("b outside field")
    a = np.array(a, dtype=np.uint32, copy=True)
    b = b.astype(np.uint32, copy=False)
    out = np.zeros(a.shape, dtype=np.uint32)
    for bit in range(r):
        out ^= np.where((b >> bit) & 1, a, np.uint32(0))
        a <<= 1
        a ^= np.where(a & d, poly, 0).astype(np.uint32)
    return out.astype(np.int64)


def fwht(x):
    """Unnormalized natural-order FWHT; returns a new signed array."""
    x = np.asarray(x)
    if x.ndim != 1 or not len(x) or len(x) & (len(x) - 1):
        raise ValueError("FWHT requires a nonempty power-of-two vector")
    if x.dtype.kind not in "iufb":
        raise ValueError("unsupported FWHT dtype")
    out = np.array(x, dtype=np.float64 if x.dtype.kind == "f" else np.int64)
    h = 1
    while h < len(out):
        z = out.reshape(-1, 2 * h)
        left = z[:, :h].copy()
        z[:, :h] = left + z[:, h:]
        z[:, h:] = left - z[:, h:]
        h *= 2
    return out


def _layout(k, d):
    g = k & -k
    ell = np.array([int(v).bit_length() - 1 for v in g], dtype=np.int64)
    q = d // g
    M = sum(int(v) for v in q)
    if M > (1 << 32):
        raise ValueError("wire alphabet exceeds 32 bits")
    offsets = np.r_[np.int64(0), np.cumsum(q, dtype=np.int64)]
    return g, ell, q, offsets, M, (M - 1).bit_length()


def _key(p, d):
    k = _ks(p, d)
    amp = np.asarray(p["amp"], dtype=np.float64)
    if amp.shape != k.shape or not np.all(np.isfinite(amp)):
        raise ValueError("amp must be finite and match k")
    return operator.index(d), tuple(map(int, k)), tuple(map(float, amp))


def _build(d, ks, amps):
    r = _degree(d)
    k = np.array(ks, dtype=np.int64)
    g, ell, q, offsets, M, bits = _layout(k, d)
    qmax = int(q.max())
    Q = qmax - 1
    if d * Q * np.dtype(np.uint16).itemsize > MAX_MAP_BYTES:
        raise ValueError("dual maps exceed limit; restrict cardinalities/q")

    parity = np.zeros(d, dtype=np.uint8)
    h = 1
    while h < d:
        parity[h:2*h] = parity[:h] ^ np.uint8(1)
        h *= 2

    gmin = int(g.min())
    ws = np.arange(1, qmax, dtype=np.int64) * gmin
    maps = np.zeros((Q, d), dtype=np.uint16)
    basis_elements = 1 << np.arange(r, dtype=np.int64)
    products = gf_mul(basis_elements[:, None], basis_elements[None, :], d)
    for row, w in enumerate(ws):
        w = int(w)
        for b in range(r):
            bv = 0
            for l in range(r):
                bv |= int(parity[w & int(products[b, l])]) << l
            lo = 1 << b
            maps[row, lo:2*lo] = maps[row, :lo] ^ np.uint16(bv)

    alpha = np.asarray(amps, dtype=np.float64) / np.sqrt(k * (d-k) / d)
    spectra = []
    coef = np.zeros((len(k), Q), dtype=np.float64)
    for t, (kt, gt, qt) in enumerate(zip(k, g, q)):
        kt, gt, qt = int(kt), int(gt), int(qt)
        H = gt * fwht((np.arange(qt) < kt // gt).astype(np.int64))
        spectra.append(H)
        local_w = np.arange(1, qt, dtype=np.int64) * gt
        coef[t, local_w // gmin - 1] = alpha[t] * H[1:]
    if not np.all(np.isfinite(coef)):
        raise ValueError("nonfinite spectral coefficients")

    arrays = [k, g, ell, q, offsets, alpha, ws, maps, parity, coef, *spectra]
    for a in arrays:
        a.setflags(write=False)
    return dict(
        d=d, r=r, poly=field_poly(d), k=k, g=g, ell=ell, q=q,
        qmax=qmax, offsets=offsets, M=M, bits=bits, alpha=alpha,
        ws=ws, maps=maps, parity=parity, coef=coef,
        spectra=tuple(spectra), nbytes=sum(a.nbytes for a in arrays),
    )


def prepare(p, d):
    """Warm and return a read-only-buffer plan; callers must not edit its dict."""
    key = _key(p, d)
    if key in _PLANS:
        _PLANS.move_to_end(key)
        return _PLANS[key]
    plan = _build(*key)
    _PLANS[key] = plan
    if len(_PLANS) > 8:
        _PLANS.popitem(last=False)
    return plan


def cache_bytes(p, d):
    """Existing plan's NumPy-buffer bytes; does not create/warm a plan."""
    plan = _PLANS.get(_key(p, d))
    return 0 if plan is None else int(plan["nbytes"])


def clear_caches():
    _PLANS.clear()
    field_poly.cache_clear()


def _message(d, T, msg):
    if len(msg) != 3:
        raise ValueError("message must be (a,t,j)")
    a, t, j = (_vec(v, name) for v, name in zip(msg, ("a", "t", "j")))
    if not (len(a) == len(t) == len(j)):
        raise ValueError("message lengths differ")
    for v, upper in ((a, d-1), (t, T), (j, d)):
        if np.any(v < 0) or np.any(v >= upper):
            raise ValueError("message value outside alphabet")
    return a, t, j


def report_fast(p, x, i, d, rng):
    """Same valid-input RNG calls/order as protocol.report; a is A-1."""
    k = _ks(p, d)
    x, i = _vec(x, "x"), _vec(i, "i")
    v, w, lam = (np.asarray(p[z]) for z in ("v", "w", "lam"))
    if v.ndim != 2 or w.shape != v.shape or v.shape[0] != len(k):
        raise ValueError("invalid channel shape")
    if lam.shape != k.shape or x.shape != i.shape:
        raise ValueError("invalid mixture/input shape")
    if np.any(x < 0) or np.any(x >= d):
        raise ValueError("x outside domain")
    if np.any(i < 0) or np.any(i >= v.shape[1]):
        raise ValueError("tier outside channel")
    if not all(np.all(np.isfinite(z)) for z in (v, w, lam)):
        raise ValueError("nonfinite channel")
    if np.any(v <= 0) or np.any(w <= 0) or np.any(lam < 0) or not lam.sum() > 0:
        raise ValueError("invalid channel probabilities")
    mass = (v*k[:, None] + w*(d-k[:, None])) / d
    cumulative = np.cumsum(lam[:, None]*mass, axis=0)
    cumulative /= cumulative[-1, :]
    a = rng.integers(0, d-1, size=len(x))
    mode = (rng.random(len(x))[None, :] > cumulative[:, i]).sum(axis=0)
    h = k[mode]
    inside = rng.random(len(x)) < h*v[mode, i] / (d*mass[mode, i])
    z = rng.integers(np.where(inside, 0, h), np.where(inside, h, d))
    return a, mode, z ^ gf_mul(a+1, x, d)


def aggregate_fast(p, d, msg):
    plan = prepare(p, d)
    a, t, j = _message(d, len(plan["k"]), msg)
    n = len(j)
    if not n:
        raise ValueError("cannot aggregate an empty sample")
    A = a + 1
    C = np.zeros(d, dtype=np.float64)
    for row, w in enumerate(plan["ws"]):
        sign = 1.0 - 2.0*plan["parity"][j & w]
        weight = plan["coef"][t, row] * sign
        index = plan["maps"][row, A].astype(np.intp)
        C += np.bincount(index, weights=weight, minlength=d)
    if C[0] != 0:
        raise RuntimeError("nonzero DC coefficient")
    return 1/d + fwht(C)/(n*d)


def pack(p, d, msg):
    """Return (public a, canonical code), preserving t and decoder output."""
    k = _ks(p, d)
    _, ell, _, offsets, _, _ = _layout(k, d)
    a, t, j = _message(d, len(k), msg)
    code = offsets[t] + (j >> ell[t])
    return a.copy(), code.astype(np.uint32)


def unpack(p, d, packed):
    """Return (a,t,j_canonical); discarded low j bits are not reconstructed."""
    k = _ks(p, d)
    _, ell, _, offsets, M, _ = _layout(k, d)
    if len(packed) != 2:
        raise ValueError("packed message must be (a,code)")
    a, code = _vec(packed[0], "a"), _vec(packed[1], "code")
    if len(a) != len(code) or np.any(a < 0) or np.any(a >= d-1):
        raise ValueError("invalid public multiplier indices")
    if np.any(code < 0) or np.any(code >= M):
        raise ValueError("unused/invalid code")
    t = np.searchsorted(offsets, code, side="right") - 1
    j = (code - offsets[t]) << ell[t]
    return a.copy(), t.astype(np.int64), j.astype(np.int64)


def bitpack(p, d, code):
    """LSB-first codes, concatenated; unused high bits of last byte are zero."""
    _, _, _, _, M, bits = _layout(_ks(p, d), d)
    code = _vec(code, "code")
    if np.any(code < 0) or np.any(code >= M):
        raise ValueError("unused/invalid code")
    n = len(code)
    if n > ((1 << 63) - 8) // bits:
        raise ValueError("stream too long")
    base = np.arange(n, dtype=np.int64) * bits
    out = np.zeros((n*bits+7)//8, dtype=np.uint8)
    for b in range(bits):
        pos = base + b
        value = (((code >> b) & 1) << (pos & 7)).astype(np.uint8)
        np.bitwise_or.at(out, pos >> 3, value)
    return out.tobytes()


def bitunpack(p, d, wire, n):
    """Decode exactly n codes; reject wrong length, padding, or unused codes."""
    _, _, _, _, M, bits = _layout(_ks(p, d), d)
    n = operator.index(n)
    if n < 0 or n > ((1 << 63) - 8) // bits:
        raise ValueError("invalid sample count")
    if not isinstance(wire, (bytes, bytearray, memoryview)):
        raise TypeError("wire must be bytes-like")
    buf = np.frombuffer(wire, dtype=np.uint8)
    if len(buf) != (n*bits+7)//8:
        raise ValueError("incorrect wire length")
    used = (n*bits) & 7
    if used and (int(buf[-1]) >> used):
        raise ValueError("nonzero padding")
    base = np.arange(n, dtype=np.int64) * bits
    code = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        pos = base + b
        value = (buf[pos >> 3].astype(np.int64) >> (pos & 7)) & 1
        code |= value << b
    if np.any(code >= M):
        raise ValueError("unused/invalid code")
    return code.astype(np.uint32)


def common_restricted(d, e, bits, m=2):
    """Exact uniform-bound objective restricted to q=d/gcd(k,d)<=2**bits.

    lb is the optimum of this restricted common class, not a global bound.
    """
    _degree(d)
    bits, m = operator.index(bits), operator.index(m)
    e = float(e)
    if not 1 <= bits <= 32 or m < 1 or not math.isfinite(e) or e <= 0:
        raise ValueError("invalid common-channel parameters")
    ks = np.arange(1, d, dtype=np.int64)
    ks = ks[d // (ks & -ks) <= (1 << bits)]
    if not len(ks):
        raise ValueError("empty restricted cardinality set")
    # Algebraically identical to uniform_bound; avoids exp(+e) overflow.
    u, c = math.exp(-e), -math.expm1(-e)
    den = d*u + ks*c
    L = d*ks.astype(np.float64)*(d-ks)*(c/den)**2
    idx = int(np.argmax(L))
    k, ell = int(ks[idx]), math.sqrt(float(L[idx]))
    if not math.isfinite(ell) or ell <= 0:
        raise ValueError("unrepresentable common channel")
    v = d/(d*u+k*c)
    w = v*u
    if w <= 0:
        raise ValueError("epsilon exceeds floating-point channel range")
    risk = (d-1)**2/ell**2 - 1 + 1/d
    return dict(
        k=np.array([k]), v=np.full((1, m), v), w=np.full((1, m), w),
        lam=np.array([1.]), amp=np.array([(d-1)/ell]),
        risk=np.full(m, risk), lb=risk, orbits=1, gap=0.,
    )
