"""Deterministic correctness checks; no performance claims or file writes."""
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import channel
import protocol as old
import spectral as sp


def close(a, b, tol=2e-11):
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol)


def bad(call):
    try:
        call()
    except (ValueError, TypeError):
        return
    raise AssertionError("invalid input was accepted")


def mod_ref(a, b):
    # Independent polynomial long division.
    while a >= (1 << (b.bit_length()-1)):
        a ^= b << (a.bit_length()-b.bit_length())
    return a


def mul_ref(a, b, poly):
    raw = 0
    while b:
        if b & 1:
            raw ^= a
        a <<= 1
        b >>= 1
    return mod_ref(raw, poly)


def field_table(d):
    p = sp.field_poly(d)
    return np.array(
        [[mul_ref(a, x, p) for x in range(d)] for a in range(d)],
        dtype=np.int64,
    )


def mixed(d):
    """Calibrated positive/negative-amplitude mixture with q=(2,4,8,8)."""
    k = np.array([d//2, d//4, 3*d//8, d//8], dtype=np.int64)
    ratio = np.exp(np.array([.7, -.9, .8, -.6]))
    w = d/(k*ratio+d-k)
    v = ratio*w
    amp = (d-1)/((v-w)*np.sqrt(k*(d-k)/d))
    lam = np.full(4, .25)
    risk = float(lam @ (amp*amp) - (d-1)/d)
    return dict(
        k=k, v=np.repeat(v[:, None], 2, axis=1),
        w=np.repeat(w[:, None], 2, axis=1),
        lam=lam, amp=amp, risk=np.full(2, risk),
    )


def check_fields():
    rng = np.random.default_rng(1701)
    for r in range(1, 17):
        d = 1 << r
        poly = sp.field_poly(d)
        assert sp.is_irreducible(poly, r)
        if r <= 10:
            assert poly == old.POLY[r] == sp.POLY[r]
        # Independent trial factorization, including every possible factor
        # of degree <= r//2 with constant term one.
        for degree in range(1, r//2+1):
            for factor in range((1 << degree)+1, 1 << (degree+1), 2):
                assert mod_ref(poly, factor) != 0
        a = np.r_[0, 1, d-1, rng.integers(0, d, 100)]
        b = np.r_[d-1, 1, 0, rng.integers(0, d, 100)]
        want = [mul_ref(int(x), int(y), poly) for x, y in zip(a, b)]
        np.testing.assert_array_equal(sp.gf_mul(a, b, d), want)
    assert not sp.is_irreducible(0x15, 4)
    assert not sp.is_irreducible(0x13, 3)
    bad(lambda: sp.field_poly(12))
    bad(lambda: sp.gf_mul(65536, 1, 65536))


def check_small_integer():
    for d in (2, 4, 8, 16):
        P = field_table(d)
        x = np.arange(d)
        parity = np.array([int(z).bit_count() & 1 for z in x])
        W = 1 - 2*parity[x[:, None] & x[None, :]]
        np.testing.assert_array_equal(sp.fwht(x), W @ x)
        np.testing.assert_array_equal(sp.fwht(sp.fwht(x)), d*x)
        np.testing.assert_array_equal(old.mul(d), P[1:])
        for k in range(1, d):
            p = dict(k=np.array([k]), amp=np.array([1.]))
            plan = sp.prepare(p, d)
            H = W @ (x < k).astype(np.int64)
            lifted = np.zeros(d, dtype=np.int64)
            lifted[np.arange(int(plan["q"][0]))*int(plan["g"][0])] = (
                plan["spectra"][0]
            )
            np.testing.assert_array_equal(H, lifted)
            assert H[0] == k
            for row, w in enumerate(plan["ws"]):
                w = int(w)
                f = plan["maps"][row]
                np.testing.assert_array_equal(np.sort(f), x)
                for A in range(d):
                    v = sum(
                        ((w & int(P[A, 1 << l])).bit_count() & 1) << l
                        for l in range(plan["r"])
                    )
                    assert int(f[A]) == v
                    np.testing.assert_array_equal(W[v], W[w, P[A]])
            # Every k, every nonzero A, every j, and all output x.
            for A, j in itertools.product(range(1, d), range(d)):
                C = np.zeros(d, dtype=np.int64)
                for row, w in enumerate(plan["ws"]):
                    C[int(plan["maps"][row, A])] += (
                        H[w]*(1-2*parity[int(w) & j])
                    )
                assert C[0] == 0
                want = d*((P[A] ^ j) < k).astype(np.int64)-k
                np.testing.assert_array_equal(sp.fwht(C), want)
        sp.clear_caches()
        old.mul.cache_clear()
    p = dict(k=np.array([1]), amp=np.array([1.]))
    plan = sp.prepare(p, 8)
    row = list(map(int, plan["ws"])).index(1)
    assert plan["maps"][row, 2] == 4
    assert mul_ref(2, 1, sp.field_poly(8)) == 2


def exact_channel(p, d, eps, eta):
    """Enumerate actual normalized Q(A,t,j|x,tier), including public A."""
    k, v, w, lam, amp = (p[z] for z in ("k", "v", "w", "lam", "amp"))
    T, m = len(k), v.shape[1]
    a = np.repeat(np.arange(d-1), T*d)
    t = np.tile(np.repeat(np.arange(T), d), d-1)
    j = np.tile(np.arange(d), (d-1)*T)
    P = field_table(d)[1:]
    S = (P[a] ^ j[:, None]) < k[t, None]
    scale = np.sqrt(k*(d-k)/d)
    D = 1/d + amp[t, None]*(S-k[t, None]/d)/scale[t, None]
    mass = (v*k[:, None]+w*(d-k[:, None]))/d
    Z = lam @ mass
    Q = np.empty((m, d, len(a)))
    for i in range(m):
        Q[i] = lam[t]*np.where(S.T, v[t, i], w[t, i])/(d*(d-1)*Z[i])
    close(Q.sum(axis=2), 1, 3e-14)
    logQ = np.log(Q)
    for i in range(m):
        assert np.ptp(logQ[i], axis=0).max() <= eps[i]+8e-7
        mean = Q[i] @ D
        close(mean, np.eye(d), 8e-7)
        risk = Q[i] @ np.sum(D*D, axis=1)-2*np.diag(mean)+1
        close(risk, p["risk"][i], 3e-6)
    assert np.ptp(logQ, axis=0).max() <= eta+8e-7

    # Full probability pushforward, including non-equal g across labels.
    ap, code = sp.pack(p, d, (a, t, j))
    au, tu, ju = sp.unpack(p, d, (ap, code))
    np.testing.assert_array_equal(au, a)
    np.testing.assert_array_equal(tu, t)
    np.testing.assert_array_equal((P[au] ^ ju[:, None]) < k[tu, None], S)
    plan = sp.prepare(p, d)
    M = plan["M"]
    ac = np.repeat(np.arange(d-1), M)
    cc = np.tile(np.arange(M), d-1)
    _, tc, jc = sp.unpack(p, d, (ac, cc))
    Sc = (P[ac] ^ jc[:, None]) < k[tc, None]
    g = np.gcd(k, d)
    index = ap*M + code.astype(np.int64)
    for i in range(m):
        expected = (
            lam[tc]*g[tc]*np.where(Sc.T, v[tc, i], w[tc, i])
            /(d*(d-1)*Z[i])
        )
        for x in range(d):
            got = np.bincount(index, weights=Q[i, x], minlength=(d-1)*M)
            close(got, expected[x], 3e-14)


def check_channels():
    for d in (2, 4, 8, 16):
        r = d.bit_length()-1
        for bits in range(1, r+1):
            p = sp.common_restricted(d, .9, bits)
            ks = np.arange(1, d)
            allowed = ks[d//np.gcd(ks, d) <= (1 << bits)]
            delta = np.expm1(.9)
            L = d*allowed*(d-allowed)*delta**2/(d+allowed*delta)**2
            assert int(p["k"][0]) == int(allowed[np.argmax(L)])
            exact_channel(p, d, (.9, .9), 0.)
        p = channel.solve(
            d, (.8, 1.4), .45, (.4, .6), divisor=max(1, d//8)
        )
        exact_channel(p, d, (.8, 1.4), .45)
        if d >= 8:
            assert len(p["k"]) <= 4 and sp.prepare(p, d)["bits"] <= 5
            exact_channel(mixed(d), d, (.9, .9), 0.)
    for d in (16, 256, 1024):
        a = channel.common(d, .9)
        b = sp.common_restricted(d, .9, d.bit_length()-1)
        for key in ("k", "v", "w", "lam", "amp", "risk"):
            close(a[key], b[key])
    bad(lambda: sp.common_restricted(16, 0., 5))
    bad(lambda: sp.common_restricted(16, .9, 0))


def check_reference():
    for d in (2, 4, 8, 16, 64, 256, 1024):
        designs = [sp.common_restricted(d, .9, min(5, d.bit_length()-1))]
        if d >= 8:
            designs.append(mixed(d))
        for p in designs:
            data_rng = np.random.default_rng(2100+d)
            x = data_rng.integers(0, d, 192)
            tier = data_rng.integers(0, 2, len(x))
            r1 = np.random.default_rng(3100+d)
            r2 = np.random.default_rng(3100+d)
            ref = old.report(p, x, tier, d, r1)
            fast = sp.report_fast(p, x, tier, d, r2)
            for a, b in zip(ref, fast):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(r1.random(10), r2.random(10))
            # Force repeated scatter indices rather than relying on chance.
            msg = tuple(np.r_[a, np.tile(a[:16], 4)] for a in fast)
            want = old.aggregate(p, d, msg)
            got = sp.aggregate_fast(p, d, msg)
            close(got, want)
            if d <= 16:
                close(got, old.slow(p, d, msg))
            canonical = sp.unpack(p, d, sp.pack(p, d, msg))
            close(sp.aggregate_fast(p, d, canonical), want)
            assert abs(got.sum()-1) < 2e-10
        old.mul.cache_clear()
        sp.clear_caches()


def check_wire_and_cache():
    d, p = 8, mixed(8)
    sp.clear_caches()
    assert sp.cache_bytes(p, d) == 0
    plan = sp.prepare(p, d)
    assert sp.prepare(p, d) is plan
    assert plan["bits"] == 5 and plan["M"] == 22 and plan["qmax"] == 8
    assert sp.cache_bytes(p, d) == plan["nbytes"] > 0
    arrays = [
        value for value in plan.values() if isinstance(value, np.ndarray)
    ] + list(plan["spectra"])
    assert len({id(a) for a in arrays}) == len(arrays)
    assert sum(a.nbytes for a in arrays) == plan["nbytes"]
    assert all(not a.flags.writeable for a in arrays)

    for n in list(range(18)) + [31, 32, 33, 127]:
        code = np.arange(n, dtype=np.int64) % plan["M"]
        wire = sp.bitpack(p, d, code)
        assert len(wire) == (n*5+7)//8
        np.testing.assert_array_equal(sp.bitunpack(p, d, wire, n), code)
        msg = (
            np.arange(n) % (d-1), np.arange(n) % len(p["k"]),
            np.arange(n) % d,
        )
        public, packed = sp.pack(p, d, msg)
        payload = sp.bitpack(p, d, packed)
        back = sp.unpack(p, d, (public, sp.bitunpack(p, d, payload, n)))
        np.testing.assert_array_equal(back[0], msg[0])
        np.testing.assert_array_equal(back[1], msg[1])
        if n:
            close(sp.aggregate_fast(p, d, back), sp.aggregate_fast(p, d, msg))
    assert sp.bitpack(p, d, np.array([1, 2])) == bytes([65, 0])
    bad(lambda: sp.bitpack(p, d, np.array([22])))
    bad(lambda: sp.bitunpack(p, d, bytes([31]), 1))
    bad(lambda: sp.bitunpack(p, d, bytes([128]), 1))
    bad(lambda: sp.bitunpack(p, d, bytes([0, 0]), 1))
    bad(lambda: sp.unpack(p, d, (np.array([0]), np.array([22]))))
    bad(lambda: sp.aggregate_fast(p, d, ([], [], [])))
    bad(lambda: sp.aggregate_fast(p, d, ([-1], [0], [0])))
    sp.clear_caches()
    assert sp.cache_bytes(p, d) == 0


def check_large():
    d, p = 65536, mixed(65536)
    sp.clear_caches()
    # A broad odd-cardinality request must fail before allocating d*d maps.
    odd = dict(k=np.array([1]), amp=np.array([1.]))
    bad(lambda: sp.prepare(odd, d))
    assert sp.cache_bytes(odd, d) == 0
    plan = sp.prepare(p, d)
    assert plan["qmax"] == 8 and plan["maps"].shape == (7, d)
    assert plan["bits"] == 5 and plan["nbytes"] < (2 << 20)
    assert sp.cache_bytes(p, d) == plan["nbytes"]

    rng = np.random.default_rng(4501)
    n = 4096
    x, tier = rng.integers(0, d, n), rng.integers(0, 2, n)
    saved_mul = old.mul

    def forbidden(*args, **kwargs):
        raise AssertionError("large-domain code called quadratic old.mul")

    old.mul = forbidden
    try:
        msg = sp.report_fast(p, x, tier, d, rng)
        got = sp.aggregate_fast(p, d, msg)
        public, code = sp.pack(p, d, msg)
        wire = sp.bitpack(p, d, code)
        assert len(wire) == (5*n+7)//8
        back = sp.unpack(p, d, (public, sp.bitunpack(p, d, wire, n)))
        close(sp.aggregate_fast(p, d, back), got)
    finally:
        old.mul = saved_mul

    a, t, j = msg
    k = p["k"][t]
    alpha = p["amp"][t]/np.sqrt(k*(d-k)/d)
    poly = sp.field_poly(d)
    selected = [0, 1, 2, 31, d//2, d-2, d-1]
    selected += list(map(int, rng.integers(0, d, 5)))
    for z in selected:
        Ax = np.array([mul_ref(int(A)+1, z, poly) for A in a])
        hit = ((Ax ^ j) < k).astype(np.float64)
        literal = 1/d + np.mean(alpha*(hit-k/d))
        close(got[z], literal, 5e-11)
    assert np.all(np.isfinite(got))
    assert abs(got.sum()-1) < 2e-10
    sp.clear_caches()


def main():
    checks = [
        check_fields, check_small_integer, check_channels,
        check_reference, check_wire_and_cache, check_large,
    ]
    passed = []
    for check in checks:
        check()
        passed.append(check.__name__)
    print(json.dumps({"status": "PASS", "checks": passed}, sort_keys=True))


if __name__ == "__main__":
    main()
