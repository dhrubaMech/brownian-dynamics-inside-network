"""MSD and scaling-exponent plots for rigid-network runs written by bin/mainDiff_cpu / mainDiff_cuda.

usage (run from the project root, where Data/ lives):
  python scripts/calcMSD.py Drift=0.05,0.5,5 Dr=10 Nparticles=1000 TotIters=2e6 --out msd_drift.png
  python scripts/calcMSD.py alpha=0.002,0.87,1.75 sigma=100 Drift=5

Arguments are key=value (no leading dashes) with the C++ option names; keys you leave out take the defaults of
src/common/moduleDefaults.h. At most ONE key may be a comma list: that is the swept variable, one plot column per value.
Every sample folder under  Data/simResults/Rigid Network/phi<phi>_lc<lc>_alpha<alpha>_sigma<sigma>/  that holds the run is
used, so you do not list samples. Extra keys: W L H (box, default 1; radpart defaults to W/50 like main.cpp),
activeparticle=false for passive runs.

Exponents: active runs get two fits, ballistic (2*t_b .. tau_r/3) and tail (10*tau_r .. end of plot), with t_b = 6*Dt/Drift^2
and tau_r = 1/(2*Dr) taken from the run's own variables; each is shaded and labelled on the MSD plot and has its own
histogram. Passive runs get one fit (--fit). Override with --ballistic / --tail.

Free-diffusion reference: for every column the script looks in Data/simResults/No Network/ (--free-root) for the free run
with the same variables (Nparticles, PartPos, radpart, Dt, Dr, Drift, TotIters, deltaT, savefreq). If it exists, its mean MSD is
drawn in red and its slopes are marked in the same windows (dotted guide line, alpha^free labels); otherwise it is skipped
with a message. Free-run names record active (_v<Drift>.._DR<Dr>) or _passive, so the matching mode is looked up.
"""
import argparse, glob, os, sys
import numpy as np
import matplotlib.pyplot as plt
from check_msd import load, unwrap          # shared with scripts/check_msd.py

from matplotlib import rc
plt.rcParams["font.family"] = "serif"   
plt.rcParams["mathtext.fontset"] = "stix"
rc('text', usetex=True)
tickFontSize=16*0.9
labelFontSize=20
figPanelFontSize=24


#plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix"})

# mirrors src/common/moduleDefaults.h (keep in sync); None = derived like main.cpp
DEFAULTS = dict(phi="0.08", lc="1.5", alpha="0.002", sigma="100", Nparticles=1000, PartPos="random",
                TotIters=2e6, deltaT=1e-6, savefreq=500, activeparticle=True,
                radpart=None, KbT=1e-3, epsilon=None, Dt=5e-3, Dr=10.0, Drift=5.0, W=1.0, L=1.0, H=1.0)
STR_KEYS = ("phi", "lc", "alpha", "sigma", "PartPos")


def g(x):
    return format(x, "g")                   # same text as C++ `ostream << double`


def convert(k, v):
    if k in STR_KEYS: return v
    if k == "activeparticle": return v in ("true", "1")
    return float(v)


def run_name(p):
    """File-name stem main.cpp gives a rigid-network run (keep in sync with the saveName line there)."""
    rp = p["radpart"] or p["W"] / 50
    eps = p["epsilon"] if p["epsilon"] is not None else 1e-2 * p["KbT"]
    mode = f"_v{g(p['Drift'])}_DR{g(p['Dr'])}" if p["activeparticle"] else "_passive"
    return (f"{int(p['Nparticles'])}Particle_{p['PartPos']}_rp{g(rp)}_D{g(p['Dt'])}_eps{g(eps)}{mode}"
            f"_T{int(p['TotIters'])}_dt{g(p['deltaT'])}_saveFreq{g(p['savefreq'])}")


def free_name(p):
    """File-name stem main.cpp gives a free-diffusion (no network) run: no eps, T printed like 2e+06, passive runs say _passive."""
    rp = p["radpart"] or p["W"] / 50
    mode = (f"_v{g(p['Drift'])}_{p['PartPos']}_rp{g(rp)}_DT{g(p['Dt'])}_DR{g(p['Dr'])}" if p["activeparticle"]
            else f"_passive_{p['PartPos']}_rp{g(rp)}_DT{g(p['Dt'])}")
    return f"{int(p['Nparticles'])}Particle{mode}_T{g(int(p['TotIters']))}_dt{g(p['deltaT'])}_saveFreq{g(p['savefreq'])}"


def pattern(root, p):
    uid = f"phi{p['phi']}_lc{p['lc']}_alpha{p['alpha']}_sigma{p['sigma']}"
    return os.path.join(root, uid, "*", f"xps_{run_name(p)}.csv")


def autocorrFFT_n(x):
    N = len(x)
    F = np.fft.fft(x, n=2 * N, axis=0)      # 2*N because of zero-padding
    res = np.fft.ifft(F * F.conjugate(), axis=0)[:N].real
    return res / (N - np.arange(N))[:, None]


def msd_fft(r):
    """Time-averaged MSD per particle for every lag; r is (frames, particles, 3), result (frames, particles)."""
    N = len(r)
    D = np.append(np.square(r).sum(axis=2), np.zeros(r.shape[:2]), axis=0)
    S2 = np.sum([autocorrFFT_n(r[:, :, i]) for i in range(r.shape[2])], axis=0)
    Q = 2 * D.sum(axis=0)
    S1 = np.zeros(r.shape[:2])
    for m in range(N):
        Q = Q - D[m - 1, :] - D[N - m, :]
        S1[m] = Q / (N - m)
    return S1 - 2 * S2


def sample_msd(path, box, skip, jump):
    """MSD (frames, kept particles) of one sample, and how many particles were dropped for jumping."""
    pos = unwrap(load(path), box)[skip:]
    xy = np.diff(pos[:, :, :2], axis=0)
    keep = (np.linalg.norm(xy, axis=-1) <= jump * box[0]).all(axis=0)     # drop particles that teleport between frames
    r = pos[:, keep]
    msd = np.concatenate([msd_fft(r[:, i:i + 200]) for i in range(0, r.shape[1], 200)], axis=1) if keep.any() else np.empty((len(pos), 0))
    return msd, int((~keep).sum())


def exponents(tau, msd, t0, t1):
    """Log-log slope of each particle's MSD inside the lag window [t0, t1]; None if the window holds fewer than 2 lags."""
    i = (tau >= t0) & (tau <= t1) & (tau > 0)
    if i.sum() < 2: return None
    return np.polyfit(np.log10(tau[i]), np.log10(np.maximum(msd[i], 1e-30)), 1)[0]


def windows(p, fit, ballistic, tail, t_end):
    """Lag windows to fit, chosen from the run's variables. Active runs: ballistic (t_b << t << tau_r) and tail (t >> tau_r);
    passive (or Drift=0) runs: one window. t_b = 6*Dt/v0^2 ends the passive start, tau_r = 1/(2*Dr) is the orientation memory.
    shortcut: the factors 2, 1/3 and 10 are rules of thumb; override with --ballistic / --tail."""
    if not (p["activeparticle"] and p["Drift"] > 0): return {"fit": tuple(fit)}
    t_b = 6 * p["Dt"] / p["Drift"] ** 2
    tau_r = 1 / (2 * p["Dr"]) if p["Dr"] > 0 else np.inf
    return {"ballistic": tuple(ballistic or (2 * t_b, min(tau_r / 3, t_end))),
            "tail": tuple(tail or (10 * tau_r, t_end))}


COLORS = {"fit": "tab:purple", "ballistic": "tab:orange", "tail": "tab:green"}


def self_test():
    p = dict(DEFAULTS, Nparticles=100, TotIters=10e6, radpart=0.02)       # explicit, so editing DEFAULTS cannot break the test
    assert run_name(p) == "100Particle_random_rp0.02_D0.005_eps1e-05_v5_DR10_T10000000_dt1e-06_saveFreq500", run_name(p)
    assert free_name(p) == "100Particle_v5_random_rp0.02_DT0.005_DR10_T1e+07_dt1e-06_saveFreq500", free_name(p)
    assert free_name(dict(p, activeparticle=False)) == "100Particle_passive_random_rp0.02_DT0.005_T1e+07_dt1e-06_saveFreq500"
    assert run_name(dict(p, activeparticle=False)).endswith("_eps1e-05_passive_T10000000_dt1e-06_saveFreq500")
    r = np.cumsum(np.random.default_rng(0).normal(size=(40, 3, 3)), axis=0)
    brute = np.array([[((r[l:, i] - r[:len(r) - l, i]) ** 2).sum(-1).mean() for i in range(3)] for l in range(len(r))])
    assert np.allclose(msd_fft(r), brute), "msd_fft differs from the direct lag average"
    w = windows(dict(DEFAULTS), (2e-3, 2e-1), None, None, 5.0)      # t_b = 1.2e-3, tau_r = 0.05
    assert np.allclose(w["ballistic"], (2.4e-3, 0.05 / 3)) and np.allclose(w["tail"], (0.5, 5.0)), w
    assert windows(dict(DEFAULTS, activeparticle=False), (2e-3, 2e-1), None, None, 5.0) == {"fit": (2e-3, 2e-1)}
    print("self-test OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("params", nargs="*", metavar="key=value")
    ap.add_argument("--root", default="Data/simResults/Rigid Network", help="folder that holds the phi..._lc... run folders")
    ap.add_argument("--out", help="figure file (default MSD_<swept key>.png)")
    ap.add_argument("--skip", type=int, default=3, help="saved frames dropped at the start (transient)")
    ap.add_argument("--fit", type=float, nargs=2, default=(2e-3, 2e-1), metavar=("TMIN", "TMAX"), help="lag-time window for the exponent fit of passive runs")
    ap.add_argument("--ballistic", type=float, nargs=2, metavar=("TMIN", "TMAX"), help="active runs: ballistic window (default from Dt, Drift, Dr)")
    ap.add_argument("--tail", type=float, nargs=2, metavar=("TMIN", "TMAX"), help="active runs: long-time window (default 10/(2*Dr) up to the end of the plot)")
    ap.add_argument("--max-lag", type=float, default=0.5, help="plot lags up to this fraction of the run (the tail is noisy)")
    ap.add_argument("--thin", type=int, default=10, help="draw every Nth particle's MSD")
    ap.add_argument("--jump", type=float, default=0.1, help="drop particles with an xy step between saved frames above this fraction of W")
    ap.add_argument("--free-root", default="Data/simResults/No Network", help="folder of free-diffusion runs, looked up per column with the same variables")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test: return self_test()

    given = {}
    for s in a.params:
        k, _, v = s.partition("=")
        if k not in DEFAULTS or not v: sys.exit(f"bad argument '{s}' (keys: {', '.join(DEFAULTS)})")
        try: given[k] = [convert(k, x) for x in v.split(",")]
        except ValueError: sys.exit(f"'{k}' needs a number, got '{v}'")
    swept = [k for k, v in given.items() if len(v) > 1]
    if len(swept) > 1: sys.exit(f"only one key may be a comma list, got {swept}")
    var = swept[0] if swept else None
    values = given[var] if var else [None]
    fixed = {**DEFAULTS, **{k: v[0] for k, v in given.items()}}
    box = np.array([fixed["W"], fixed["L"], fixed["H"]])
    dt_save = fixed["deltaT"] * fixed["savefreq"]

    fig, ax = plt.subplots(2, len(values), figsize=(4 * len(values), 8), squeeze=False)
    for c, val in enumerate(values):
        p = dict(fixed)
        if var: p[var] = val
        label = f"{var} = {g(val) if isinstance(val, float) else val}" if var else "run"
        files = sorted(glob.glob(pattern(a.root, p)))
        if not files:
            print(f"[{label}] no files match {pattern(a.root, p)}"); continue
        res = [sample_msd(f, box, a.skip, a.jump) for f in files]
        msd = np.concatenate([m for m, _ in res], axis=1)
        if msd.shape[1] == 0:
            print(f"[{label}] every particle was dropped by --jump"); continue
        tau = np.arange(len(msd)) * dt_save             # lag 0 is msd[0]
        s = slice(1, max(2, int(a.max_lag * len(tau))))
        mean = msd.mean(axis=1)
        top, bot = ax[0, c], ax[1, c]

        # free-diffusion run with the same variables, if it exists (its name has no eps and no sample folder)
        free = None
        fpath = os.path.join(a.free_root, f"xps_{free_name(p)}.csv")
        if os.path.exists(fpath):
            free, _ = sample_msd(fpath, box, a.skip, a.jump)
            if free.shape[1] == 0 or len(free) != len(msd): print(f"[{label}] free run {fpath} unusable (all particles dropped or different length), skipped"); free = None
        else:
            print(f"[{label}] no free-diffusion run at {fpath}, reference skipped")
        fmean = free.mean(axis=1) if free is not None else None

        top.loglog(tau[s], msd[s, ::a.thin], c="k", lw=0.5, alpha=0.2)
        top.loglog(tau[s], mean[s], c="b", lw=2, ls="--", zorder=5, label="network")
        if fmean is not None: top.loglog(tau[s], fmean[s], c="r", lw=2, ls="--", zorder=5, label="free")

        found, row = [], 0
        for name, (t0, t1) in windows(p, a.fit, a.ballistic, a.tail, tau[s][-1]).items():
            slopes = exponents(tau, msd, t0, t1)
            if slopes is None:
                print(f"[{label}] {name}: window [{t0:.3g}, {t1:.3g}] holds fewer than 2 lag times (saved every {dt_save:g}), skipped"); continue
            col, m = COLORS[name], slopes.mean()
            i = (tau >= t0) & (tau <= t1) & (tau > 0)
            tc, mc = np.exp(np.log(tau[i]).mean()), np.exp(np.log(mean[i]).mean())    # guide line through the window's centre
            top.axvspan(t0, t1, color=col, alpha=0.1)
            top.loglog(tau[i], mc * (tau[i] / tc) ** m, c=col, lw=2)
            top.text(0.05, 0.9 - 0.1 * row, f"$\\alpha_{{\\mathrm{{{name}}}}} = {m:.2f}$", c=col, fontsize=14, transform=top.transAxes); row += 1
            bot.hist(slopes, bins=np.linspace(0, 2, 50), fc=col, alpha=0.6, ec="white", label=name)
            found.append(f"{name} [{t0:.3g}, {t1:.3g}] alpha = {m:.3f}")
            fs = exponents(tau, free, t0, t1) if free is not None else None          # same window on the free run, dotted
            if fs is not None:
                fa, fc = fs.mean(), np.exp(np.log(fmean[i]).mean())
                top.loglog(tau[i], fc * (tau[i] / tc) ** fa, c=col, lw=2, ls=":")
                top.text(0.05, 0.9 - 0.1 * row, f"$\\alpha^{{\\mathrm{{free}}}}_{{\\mathrm{{{name}}}}} = {fa:.2f}$", c=col, fontsize=14, transform=top.transAxes); row += 1
                found.append(f"free {name} alpha = {fa:.3f}")
        print(f"[{label}] {len(files)} samples, {msd.shape[1]} particles kept, {sum(d for _, d in res)} dropped | " + "; ".join(found))
        top.set_title(label); top.set_xlabel("$\\Delta t$"); top.legend(loc="lower right", fontsize=10)
        bot.set_xlabel("$\\alpha$")
        if found: bot.legend()
    ax[0, 0].set_ylabel("$\\langle \\Delta r^2 \\rangle$"); ax[1, 0].set_ylabel("$N_p$")
    plt.tight_layout()
    out = a.out or f"MSD_{var or 'run'}.png"
    plt.savefig(out, dpi=300); print("saved", out)


if __name__ == "__main__":
    main()
