#!/usr/bin/env python3
"""Multi-tier numerical designs for the labeled subset family.

No datasets are used: this is a finite-parameter analytic mechanism study.
All project writes stay under rerun/multitier.

Each ray-enumeration / candidate-pool / conic-solve stage runs in a fresh,
single-threaded subprocess. Complete means completed numerical enumeration,
not an exact-arithmetic certificate of polytope completeness.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import math
import platform
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
SELF = Path(__file__).resolve()
ROOT = SELF.parents[1]
BASE = ROOT / "rerun/multitier"
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import scipy
import clarabel
from scipy.optimize import linprog
import channel as ch

VERSION = "multitier-r2-frozen-v1"
EPS = {
    3: (.5, 1.25, 2.),
    5: (.5, .75, 1., 1.5, 2.),
}
LOCK_FD = None
MEM_WORDS = (
    "memoryerror", "cannot allocate memory", "bad_alloc",
    "insufficient memory", "out of memory", "memory allocation",
)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def jdefault(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def dumps(x):
    return json.dumps(x, sort_keys=True, default=jdefault,
                      ensure_ascii=False, allow_nan=False)


def digest(x):
    return hashlib.sha256(dumps(x).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jwrite(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    tmp.write_text(dumps(value) + "\n")
    os.replace(tmp, path)


def npwrite(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def sources():
    return {"design_multitier.py": sha(SELF),
            "channel.py": sha(ROOT / "src/channel.py")}


def environment():
    return {
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "clarabel": clarabel.__version__,
        "host": platform.node(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "blas_threads": 1,
        "peak_rss_unit": "KiB on Linux",
    }


def privacy_matrix(eps, eta):
    """Same normalized two-column cone as channel.rays(2, eps, eta)."""
    m = len(eps)
    n = 2 * m
    eye = np.eye(n)
    rows = []
    for a in range(n):
        i, x = divmod(a, 2)
        for b in range(n):
            if a == b:
                continue
            j, y = divmod(b, 2)
            if i == j or x == y:
                loss = eps[i] if i == j else eta
                rows.append(eye[a] - math.exp(loss) * eye[b])
    return np.asarray(rows)


def canonical(C):
    """Column exchange only; retain unrounded coordinates for optimization."""
    C = np.asarray(C, dtype=float).copy()
    C *= (2 * C.shape[0]) / C.sum()
    if tuple(C[:, 0].round(9)) > tuple(C[:, 1].round(9)):
        C = C[:, ::-1].copy()
    return C


def check_pool(C, eps, eta):
    C = np.asarray(C)
    m = len(eps)
    if C.ndim != 3 or C.shape[1:] != (m, 2) or len(C) == 0:
        raise ValueError("Invalid candidate array shape")
    if not np.isfinite(C).all() or C.min() <= 0:
        raise ValueError("Candidate columns must be finite and positive")
    norm = float(np.max(np.abs(C.sum(axis=(1, 2)) - 2 * m)))
    data = np.max(np.abs(np.log(C[:, :, 0] / C[:, :, 1])), axis=0)
    tier = float(np.max(np.ptp(np.log(C), axis=1)))
    data_excess = float(np.max(data - np.asarray(eps)))
    if norm > 1e-6 or data_excess > 1e-7 or tier > eta + 1e-7:
        raise ValueError(
            f"Candidate feasibility failure: norm={norm}, "
            f"data_excess={data_excess}, tier={tier}, eta={eta}"
        )
    return {"normalization_residual": norm,
            "max_data_loss_per_tier": data.tolist(),
            "max_data_excess": data_excess,
            "max_tier_loss": tier}


def candidate_pool(eps, eta, seed):
    """2048 LP objectives: 1024 Gaussian directions and their negatives."""
    m = len(eps)
    n = 2 * m
    M = privacy_matrix(eps, eta)
    pool = {}
    failures = []
    success = 0

    # Feasible strict-common generator, possibly not an extreme ray.
    h = math.exp(min(eps))
    common = canonical(np.tile([2 / (1 + h), 2 * h / (1 + h)], (m, 1)))
    pool[tuple(common.round(8).ravel())] = common

    rng = np.random.default_rng(seed)
    for direction in range(1024):
        c = rng.normal(size=n)
        c -= c.mean()
        c /= np.linalg.norm(c)
        for sign in (1, -1):
            sol = linprog(
                sign * c, A_ub=M, b_ub=np.zeros(len(M)),
                A_eq=np.ones((1, n)), b_eq=np.array([float(n)]),
                bounds=(0, None), method="highs",
                options={"primal_feasibility_tolerance": 1e-9,
                         "dual_feasibility_tolerance": 1e-9},
            )
            if not sol.success:
                failures.append({"direction": direction, "sign": sign,
                                 "status": int(sol.status),
                                 "message": str(sol.message)})
                continue
            C = canonical(sol.x.reshape(m, 2))
            try:
                check_pool(C[None, :, :], eps, eta)
            except Exception as exc:
                failures.append({"direction": direction, "sign": sign,
                                 "status": "feasibility_check",
                                 "message": str(exc)})
                continue
            success += 1
            pool.setdefault(tuple(C.round(8).ravel()), C)

    C = np.stack(list(pool.values()))
    info = {
        "gaussian_directions": 1024,
        "lp_objectives": 2048,
        "successful_lp_objectives": success,
        "failed_lp_objectives": len(failures),
        "included_strict_common_generator": True,
        "dedup_decimal_places": 8,
    }
    return C, info, failures


def check_policy(p, d, eps, eta):
    """Recompute privacy, normalization, calibration, and tier risks."""
    m = len(eps)
    k = np.asarray(p["k"])
    v = np.asarray(p["v"], float)
    w = np.asarray(p["w"], float)
    lam = np.asarray(p["lam"], float)
    amp = np.asarray(p["amp"], float)
    T = len(k)
    if (v.shape != (T, m) or w.shape != (T, m)
            or lam.shape != (T,) or amp.shape != (T,)):
        raise ValueError("Policy shape mismatch")
    if not all(np.isfinite(z).all() for z in (k, v, w, lam, amp)):
        raise ValueError("Nonfinite policy")
    if (np.any(k != k.astype(int)) or np.any(k <= 0)
            or np.any(k >= d) or min(v.min(), w.min(), lam.min()) <= 0):
        raise ValueError("Invalid policy cardinality or positivity")
    s = np.sqrt(k * (d - k) / d)
    a = w + (v - w) * k[:, None] / d
    normalization = float(np.max(np.abs(a.T @ lam - 1)))
    calibration = float(np.max(np.abs(
        (v - w).T @ (lam * amp * s) / (d - 1) - 1)))
    data = np.max(np.abs(np.log(v / w)), axis=0)
    tier = float(max(np.ptp(np.log(v), axis=1).max(),
                     np.ptp(np.log(w), axis=1).max()))
    risk = a.T @ (lam * amp**2) - (d - 1) / d
    risk_residual = float(np.max(np.abs(risk - np.asarray(p["risk"]))))
    risk_scale = max(1., float(np.max(np.abs(risk))))
    if (normalization > 2e-7 or calibration > 2e-7
            or np.max(data - np.asarray(eps)) > 1e-7
            or tier > eta + 1e-7
            or risk_residual > 2e-7 * risk_scale):
        raise ValueError("Independent policy check failed: " + dumps({
            "normalization": normalization, "calibration": calibration,
            "data": data, "tier": tier, "risk_residual": risk_residual}))
    if T > 2 * m:
        raise ValueError(f"Label contract exceeded: {T} > {2*m}")
    return risk, {
        "normalization_residual": normalization,
        "calibration_residual": calibration,
        "max_data_loss_per_tier": data.tolist(),
        "max_tier_loss": tier,
        "risk_formula_residual": risk_residual,
        "labels": T,
        "sparsity_bound_ok": T <= 2 * m,
    }


def priors(m):
    high = np.arange(1, m + 1, dtype=float)
    high /= high.sum()
    return {"uniform": np.full(m, 1 / m),
            "high": high, "low": high[::-1].copy()}


def worker(cfg):
    """Executed only in a fresh resource-bounded subprocess."""
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = {"fingerprint": cfg["fingerprint"], "started_utc": utc()}
    try:
        if sources() != cfg["sources"]:
            raise RuntimeError("Source hashes changed after task was frozen")
        eps = tuple(cfg["eps"])
        eta = float(cfg["eta"])
        if cfg["kind"] == "rays":
            details = {}
            if cfg["mode"] == "exact":
                C = ch.rays(2, eps, eta)
                complete = True
            else:
                C, details, failures = candidate_pool(eps, eta, cfg["seed"])
                jwrite(out / "lp_failures.json", failures)
                complete = False
            checks = check_pool(C, eps, eta)
            npwrite(out / "rays.npz", C=C)
            result.update({
                "status": "complete", "complete": complete,
                "completeness_meaning":
                    "Numerical all-vertex enumeration finished"
                    if complete else "Finite feasible candidate pool",
                "candidate_rays": len(C), "checks": checks,
                "details": details, "seed": cfg["seed"],
                "artifacts": {"rays.npz": sha(out / "rays.npz")},
            })
        else:
            d = int(cfg["d"])
            m = len(eps)
            ray_path = Path(cfg["rays_path"])
            if sha(ray_path) != cfg["rays_sha256"]:
                raise RuntimeError("Ray cache hash mismatch")
            with np.load(ray_path, allow_pickle=False) as z:
                C = z["C"].copy()
            check_pool(C, eps, eta)
            rho = np.asarray(cfg["design_weights"], float)

            old_rays = ch.rays
            def cached_rays(d0, eps0, eta0):
                if d0 != 2 or tuple(eps0) != eps or float(eta0) != eta:
                    raise ValueError("Unexpected rays-provider request")
                return C
            ch.rays = cached_rays
            try:
                solve_start = time.perf_counter()
                p = ch.solve(d, eps, eta, rho)
                solve_seconds = time.perf_counter() - solve_start
            finally:
                ch.rays = old_rays

            # Preserve output even if a subsequent independent check fails.
            jwrite(out / "returned_policy.json", p)
            risk, checks = check_policy(p, d, eps, eta)

            # Independently evaluate the exact strict-common reference.
            ks = np.arange(1, d, dtype=float)
            h = math.exp(eps[0])
            L = d * ks * (d - ks) * (h - 1)**2 / (d + ks * (h - 1))**2
            common_risk = float(np.min((d - 1)**2 / L - (d - 1) / d))
            baseline = ch.common(d, eps[0], m)
            if not np.allclose(baseline["risk"], common_risk,
                               rtol=1e-10, atol=1e-10):
                raise ValueError("Strict-common reference mismatch")

            scope = ("numerically enumerated labeled-subset family"
                     if cfg["complete"] else "finite feasible candidate pool")
            evaluations = []
            for name, actual in priors(m).items():
                value = float(actual @ risk)
                evaluations.append({
                    "evaluation_prior": name,
                    "evaluation_weights": actual.tolist(),
                    "mixed_risk": value, "common_risk": common_risk,
                    "gain_pct": 100 * (1 - value / common_risk),
                })
            policy = {
                "configuration": cfg, "policy": p,
                "recomputed_per_tier_risk": risk.tolist(),
                "checks": checks, "common_risk": common_risk,
                "evaluations": evaluations,
                "optimality_scope": scope,
            }
            jwrite(out / "policy.json", policy)
            result.update({
                "status": "complete", "checks": checks,
                "solve_seconds": solve_seconds,
                "candidate_rays": len(C), "conic_generators": int(p["orbits"]),
                "within_pool_lower_bound": float(p["lb"]),
                "within_pool_relative_gap": float(p["gap"]),
                "optimality_scope": scope,
                "artifacts": {"policy.json": sha(out / "policy.json")},
            })
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)
        result.update({
            "status": "failed", "error": error,
            "resource_failure": any(w in error.lower() for w in MEM_WORDS),
            "traceback": traceback.format_exc(),
        })
    result["worker_seconds"] = time.perf_counter() - start
    result["peak_rss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result["finished_utc"] = utc()
    jwrite(out / "result.json", result)
    return 0 if result["status"] == "complete" else 2


def cached_stage(directory, fingerprint):
    marker = directory / "stage.json"
    if not marker.exists():
        return None
    result = json.loads(marker.read_text())
    if result["fingerprint"] != fingerprint:
        raise RuntimeError("Stage identity mismatch")
    if result.get("status") == "budget_timeout":
        return None
    if result.get("status") == "complete":
        for name, expected in result["artifacts"].items():
            path = Path(result["attempt_dir"]) / name
            if not path.is_file() or sha(path) != expected:
                raise RuntimeError("Cached stage artifact mismatch: " + str(path))
    return result


def invoke(cfg, directory, deadline, limit, gib):
    """Retain every attempt; resume successes and terminal resource failures."""
    directory.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(cfg)
    previous = cached_stage(directory, fingerprint)
    if previous is not None:
        return previous
    remaining = deadline - time.monotonic()
    if remaining <= 1:
        return {"status": "budget_timeout", "error": "No execution budget left"}
    timeout = min(limit, remaining)
    attempt_index = 1
    while (directory / f"attempt-{attempt_index:04d}").exists():
        attempt_index += 1
    attempt = directory / f"attempt-{attempt_index:04d}"
    attempt.mkdir()
    child_cfg = dict(cfg, fingerprint=fingerprint, output_dir=str(attempt))
    jwrite(attempt / "config.json", child_cfg)

    def limits():
        cap = int(gib * (1 << 30))
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    begin = time.perf_counter()
    timed_out = False
    rc = None
    with (attempt / "stdout.log").open("w") as stdout, \
            (attempt / "stderr.log").open("w") as stderr:
        try:
            proc = subprocess.run(
                [sys.executable, str(SELF), "--worker",
                 "--config", str(attempt / "config.json")],
                cwd=ROOT, env=os.environ.copy(), stdout=stdout, stderr=stderr,
                timeout=timeout, preexec_fn=limits,
                pass_fds=(() if LOCK_FD is None else (LOCK_FD,)),
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            # subprocess.run kills and reaps its own child on timeout.
            timed_out = True
    total_seconds = time.perf_counter() - begin
    result_path = attempt / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    err_tail = (attempt / "stderr.log").read_text(errors="replace")[-12000:]
    if timed_out:
        status = "budget_timeout" if timeout < limit else "failed"
        result.update(status=status, error="Subprocess timeout",
                      timeout=True, timeout_seconds=timeout,
                      resource_failure=(status == "failed"))
    elif rc != 0 or result.get("status") != "complete":
        result["status"] = "failed"
        result.setdefault("error", f"Worker exited {rc} without complete result")
        result["resource_failure"] = bool(
            result.get("resource_failure")
            or any(w in err_tail.lower() for w in MEM_WORDS))
    result.update({
        "fingerprint": fingerprint, "attempt_dir": str(attempt),
        "returncode": rc, "total_seconds": total_seconds,
        "memory_limit_gib": gib, "configured_stage_timeout": limit,
        "stderr_tail": err_tail, "finished_utc": utc(),
    })
    jwrite(attempt / "receipt.json", result)
    jwrite(directory / "stage.json", result)
    return result


def get_pool(out, source_hashes, m, eta, deadline):
    common = {
        "version": VERSION, "sources": source_hashes,
        "kind": "rays", "eps": list(EPS[m]), "eta": eta,
        "seed": 20261214 + 1000 * m + int(round(1000 * eta)),
    }
    key = digest(common)[:16]
    directory = out / "rays" / key
    exact = invoke(dict(common, mode="exact"), directory / "exact",
                   deadline, 240, 4)
    if exact["status"] == "complete":
        result = dict(exact)
        result["exact_attempt"] = exact
        result["candidate_attempt"] = None
    elif exact.get("resource_failure") and exact["status"] == "failed":
        candidate = invoke(dict(common, mode="candidate"),
                           directory / "candidate", deadline, 240, 4)
        if candidate["status"] != "complete":
            return {"status": candidate["status"], "exact_attempt": exact,
                    "candidate_attempt": candidate,
                    "error": "Candidate-pool stage did not complete"}
        result = dict(candidate)
        result["exact_attempt"] = exact
        result["candidate_attempt"] = candidate
    else:
        return {"status": exact["status"], "exact_attempt": exact,
                "candidate_attempt": None,
                "error": "Exact enumeration failed without an authorized fallback"}

    result["rays_path"] = str(Path(result["attempt_dir"]) / "rays.npz")
    result["rays_sha256"] = result["artifacts"]["rays.npz"]
    result["ray_total_seconds"] = (
        exact["total_seconds"]
        + (result["candidate_attempt"]["total_seconds"]
           if result["candidate_attempt"] else 0.)
    )
    jwrite(directory / "pool.json", result)
    return result


def write_csv(path, rows):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with tmp.open("w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    os.replace(tmp, path)


def main(args):
    global LOCK_FD
    out = Path(args.out).resolve()
    if not out.is_relative_to(BASE.resolve()):
        raise ValueError("--out must remain under " + str(BASE))
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "running.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    LOCK_FD = lock.fileno()
    lock.seek(0)
    lock.truncate()
    lock.write(dumps({"pid": os.getpid(), "started_utc": utc(),
                      "script": str(SELF)}) + "\n")
    lock.flush()

    source_hashes = sources()
    order = [(3, .75)] if args.smoke else [
        (3, .75), (5, .75), (3, .25), (5, .25), (3, .5), (5, .5)]
    ds = [4] if args.smoke else [4, 32, 128]
    design_names = ["uniform"] if args.smoke else ["uniform", "high"]
    design = {
        "version": VERSION, "sources": source_hashes,
        "pools": order, "domains": ds, "design_priors": design_names,
        "evaluation_priors": ["uniform", "high", "low"],
        "datasets": None,
        "data_hashes": {},
        "data_note": "Analytic mechanism study; no external dataset",
        "candidate_lp_objectives": 2048,
        "numeric_enumeration_is_exact_arithmetic_certificate": False,
    }
    run = out / (("smoke-" if args.smoke else "full-") + digest(design)[:16])
    run.mkdir(parents=True, exist_ok=True)
    jwrite(run / "configuration.json", design)
    jwrite(run / "environment.json", environment())
    deadline = time.monotonic() + args.budget_seconds
    pools, failures, completed, rows, tier_rows, policies = {}, [], [], [], [], []

    # Obtain both representative tier-count canaries before the full solve grid.
    for m, eta in order[:min(2, len(order))]:
        pools[(m, eta)] = get_pool(out, source_hashes, m, eta, deadline)

    for m, eta in order:
        if (m, eta) not in pools:
            pools[(m, eta)] = get_pool(out, source_hashes, m, eta, deadline)
        pool = pools[(m, eta)]
        for d in ds:
            for prior_name in design_names:
                case = f"m{m}_eta{int(round(eta*1000)):04d}_d{d}_{prior_name}"
                if pool["status"] != "complete":
                    failures.append({"case": case, "status": pool["status"],
                                     "error": pool.get("error", "Pool unavailable")})
                    continue
                cfg = {
                    "version": VERSION, "sources": source_hashes,
                    "kind": "solve", "m": m, "d": d, "eps": list(EPS[m]),
                    "eta": eta, "design_prior": prior_name,
                    "design_weights": priors(m)[prior_name].tolist(),
                    "rays_path": pool["rays_path"],
                    "rays_sha256": pool["rays_sha256"],
                    "complete": pool["complete"],
                }
                result = invoke(cfg, run / "cases" / case,
                                deadline, 180, 8)
                if result["status"] != "complete":
                    failures.append({"case": case, "status": result["status"],
                                     "error": result.get("error"),
                                     "receipt": str(run / "cases" / case / "stage.json")})
                    continue
                policy_path = Path(result["attempt_dir"]) / "policy.json"
                policy = json.loads(policy_path.read_text())
                checks = policy["checks"]
                per_tier = policy["recomputed_per_tier_risk"]
                policies.append(dict(case=case, **policy))
                completed.append(case)
                for evaluation in policy["evaluations"]:
                    rows.append({
                        "case": case, "m": m, "d": d, "eta": eta,
                        "design_prior": prior_name,
                        "evaluation_prior": evaluation["evaluation_prior"],
                        "design_weights": dumps(cfg["design_weights"]),
                        "evaluation_weights": dumps(evaluation["evaluation_weights"]),
                        "complete_numeric_enumeration": pool["complete"],
                        "optimality_scope": result["optimality_scope"],
                        "candidate_rays": result["candidate_rays"],
                        "conic_generators": result["conic_generators"],
                        "labels": checks["labels"],
                        "common_risk": evaluation["common_risk"],
                        "mixed_risk": evaluation["mixed_risk"],
                        "gain_pct": evaluation["gain_pct"],
                        "per_tier_risk": dumps(per_tier),
                        "within_pool_lower_bound": result["within_pool_lower_bound"],
                        "within_pool_relative_gap": result["within_pool_relative_gap"],
                        "normalization_residual": checks["normalization_residual"],
                        "calibration_residual": checks["calibration_residual"],
                        "max_data_loss_per_tier": dumps(checks["max_data_loss_per_tier"]),
                        "max_tier_loss": checks["max_tier_loss"],
                        "risk_formula_residual": checks["risk_formula_residual"],
                        "ray_total_seconds": pool["ray_total_seconds"],
                        "exact_ray_seconds": pool["exact_attempt"]["total_seconds"],
                        "candidate_ray_seconds":
                            (pool["candidate_attempt"]["total_seconds"]
                             if pool["candidate_attempt"] else 0.),
                        "ray_peak_rss_kib": pool.get("peak_rss_kib"),
                        "cached_solve_seconds": result["solve_seconds"],
                        "solve_process_seconds": result["total_seconds"],
                        "solve_peak_rss_kib": result["peak_rss_kib"],
                        "policy_file": str(policy_path.relative_to(out)),
                    })
                for tier, risk in enumerate(per_tier):
                    common_risk = policy["common_risk"]
                    tier_rows.append({
                        "case": case, "m": m, "d": d, "eta": eta,
                        "design_prior": prior_name, "tier": tier + 1,
                        "epsilon": EPS[m][tier], "risk": risk,
                        "common_strict_risk": common_risk,
                        "gain_pct": 100 * (1 - risk / common_risk),
                    })
                print(dumps({"case": case, "status": "complete",
                             "labels": checks["labels"],
                             "solve_seconds": result["solve_seconds"]}), flush=True)

    write_csv(run / "summary.csv", rows)
    write_csv(run / "per_tier.csv", tier_rows)
    tmp = run / ("policies.jsonl.tmp." + str(os.getpid()))
    tmp.write_text("".join(dumps(p) + "\n" for p in policies))
    os.replace(tmp, run / "policies.jsonl")
    jwrite(run / "pools.json", {
        f"m{m}_eta{eta}": p for (m, eta), p in pools.items()})
    expected = len(order) * len(ds) * len(design_names)
    status = "complete" if len(completed) == expected else "incomplete"
    manifest = {
        "status": status, "run_directory": str(run),
        "expected_designs": expected, "completed_designs": len(completed),
        "evaluation_rows": len(rows), "completed_cases": completed,
        "failed_or_pending_cases": failures, "finished_utc": utc(),
        "sources": source_hashes,
        "summary_sha256": sha(run / "summary.csv"),
        "policies_sha256": sha(run / "policies.jsonl"),
    }
    jwrite(run / "manifest.json", manifest)
    jwrite(out / "last_run.json", manifest)
    (run / "README.md").write_text(
        "# Multi-tier finite-parameter study\n\n"
        "Run from the native project root with:\n\n"
        "    python3 src/design_multitier.py\n\n"
        "Smoke run:\n\n"
        "    python3 src/design_multitier.py --smoke\n\n"
        "Re-running resumes stages whose source/configuration identities and "
        "artifact hashes match. Every attempt, including timeouts and failures, "
        "is retained. A second writer is blocked by an advisory lock, inherited "
        "by the active child process.\n\n"
        "`summary.csv` has one row per design and actual mixture. "
        "`per_tier.csv` preserves conditional risks. `policies.jsonl` preserves "
        "all mechanism parameters. `pools.json` links ray caches and failures.\n\n"
        "Complete numerical enumeration is not an exact-arithmetic certificate. "
        "Candidate-pool lower bounds apply only to that finite pool. Neither "
        "column is a claimed bound for the unrestricted full-channel class.\n\n"
        "Cached solve time includes conic construction, Clarabel, LP sparsification "
        "and recalibration; ray enumeration is excluded. Each solve is a fresh "
        "process, so its peak RSS is not inherited from earlier solves. "
        "The ray peak belongs to the successful ray/candidate process; a killed "
        "exact process can have no usable peak RSS, and its failure is retained.\n\n"
        "No empirical dataset is used. No incomplete run is reported complete.\n"
    )
    print(dumps(manifest), flush=True)
    lock.close()
    return 0 if status == "complete" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--out", default=str(BASE))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--budget-seconds", type=float, default=1200.)
    args = parser.parse_args()
    if args.worker:
        if not args.config:
            parser.error("--worker requires --config")
        raise SystemExit(worker(json.loads(Path(args.config).read_text())))
    raise SystemExit(main(args))
