"""Statistical check of a particle-diffusion run (CPU or CUDA output).

usage: python scripts/check_msd.py <xps_...csv> --box W L H --dt-save T --Dt D [--nodes coordsNodes.csv --contact R]

Rows of xps/yps/zps are saved frames (row 0 = initial), columns are particles; the three files
share the same name apart from the xps_/yps_/zps_ prefix. Run with epsilon = 0 to test free diffusion.
Checks: MSD slope ~ 6*Dt, per-axis step variance ~ 2*Dt*dt_save, excess kurtosis ~ 0 (Gaussian),
and (optional) no particle closer than `contact` to a fiber node under periodic boundaries.
"""
import argparse, os, sys
import numpy as np


def load(xpath):
    d, f = os.path.split(xpath)
    return np.stack([np.loadtxt(os.path.join(d, p + f[3:]), delimiter=",", ndmin=2) for p in ("xps", "yps", "zps")], axis=-1)  # (frames, particles, 3)


def unwrap(pos, box):
    step = np.diff(pos, axis=0)
    step -= box * np.round(step / box)          # shortest periodic step; assumes |true step| < box/2
    return np.concatenate([pos[:1], pos[:1] + np.cumsum(step, axis=0)])


def analyse(pos, box, dt_save, Dt):
    box = np.asarray(box, float)
    u = unwrap(pos, box)
    steps = np.diff(u, axis=0).reshape(-1, 3)
    var = steps.var(axis=0)
    kurt = ((steps - steps.mean(0)) ** 4).mean(0) / var ** 2 - 3
    lags = np.arange(1, min(50, len(u) - 1) + 1)
    msd = np.array([((u[l:] - u[:-l]) ** 2).sum(-1).mean() for l in lags])
    slope = np.polyfit(lags * dt_save, msd, 1)[0]
    return dict(Dt_from_msd=slope / 6, Dt_expected=Dt, step_var=var, step_var_expected=2 * Dt * dt_save, excess_kurtosis=kurt)


def min_dist(pos, nodes, box):
    box = np.asarray(box, float)
    best = np.inf
    for frame in pos:
        for p in frame:
            d = nodes - p
            d -= box * np.round(d / box)
            best = min(best, np.sqrt((d ** 2).sum(1).min()))
    return best


def self_test():
    rng = np.random.default_rng(0)
    box, Dt, dts, n = [10.0] * 3, 0.5, 0.01, 4000
    pos = np.cumsum(rng.normal(0, np.sqrt(2 * Dt * dts), (n, 200, 3)), axis=0) % box
    r = analyse(pos, box, dts, Dt)
    assert abs(r["Dt_from_msd"] / Dt - 1) < 0.05, r
    assert np.all(abs(r["excess_kurtosis"]) < 0.2), r
    # unit-vector (old CUDA) noise must be flagged as non-Gaussian
    v = rng.normal(size=(n, 200, 3)); v /= np.linalg.norm(v, axis=-1, keepdims=True)
    bad = analyse(np.cumsum(v * 0.1, axis=0) % box, box, dts, Dt)
    assert np.all(bad["excess_kurtosis"] < -0.5), bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("xps", nargs="?")
    ap.add_argument("--box", type=float, nargs=3)
    ap.add_argument("--dt-save", type=float)
    ap.add_argument("--Dt", type=float)
    ap.add_argument("--nodes")
    ap.add_argument("--contact", type=float)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test or not a.xps:
        self_test(); print("self-test OK"); sys.exit(0)
    if not (a.box and a.dt_save and a.Dt):
        ap.error("--box, --dt-save and --Dt are required")
    pos = load(a.xps)
    for k, v in analyse(pos, a.box, a.dt_save, a.Dt).items():
        print(f"{k}: {v}")
    if a.nodes and a.contact:
        m = min_dist(pos, np.loadtxt(a.nodes, delimiter=",")[:, :3], a.box)
        print(f"min particle-fiber distance: {m:.6g} (contact {a.contact})", "OK" if m >= a.contact else "OVERLAP")
