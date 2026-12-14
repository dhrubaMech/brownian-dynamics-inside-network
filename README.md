# Brownian dynamics inside a fiber network

Brownian dynamics of spherical particles (passive or active) in a periodic box, optionally inside a rigid fiber network (steric repulsion from fiber nodes). Runs on CPU (OpenMP) or, for the rigid network, on a GPU (CUDA).

## Contents

- [Quick start](#quick-start)
- [Layout](#layout)
- [Build](#build)
- [Running and options](#running-and-options)
- [Active vs passive](#active-vs-passive)
- [Modes: which solver runs](#modes-which-solver-runs)
- [Performance: how the rigid-network solver was made faster](#performance-how-the-rigid-network-solver-was-made-faster)
- [Output files](#output-files)
- [Checking results](#checking-results)
- [MSD and scaling exponents](#msd-and-scaling-exponents)
- [Known limits](#known-limits)

## Quick start

Needs `g++` with OpenMP (and `nvcc` for the GPU build). Linux/WSL; the Makefile uses `rm` and `-march=skylake`.

```bash
make                                   # CPU/OpenMP  -> bin/mainDiff_cpu
make BACKEND=cuda ARCH=sm_75           # CPU + CUDA  -> bin/mainDiff_cuda  (set ARCH for your GPU)

# run from the project root
bin/mainDiff_cpu networkPresent=true activeparticle=false Nparticles=200 TotIters=1e6
bin/mainDiff_cuda networkPresent=true activeparticle=true Drift=5 Dr=10 samp=1
bin/mainDiff_cpu --help
```

With no arguments the program runs with the defaults in the table below (active particles, **no network**).

## Layout

```
Makefile                 one build file, BACKEND=cpu|cuda
src/main.cpp             option parsing, network loading, picks the solver
src/common/              structs, CSV/IO and RNG helpers
src/cpu/                 OpenMP solvers (free diffusion, rigid network, deformable network)
src/cuda/                CUDA rigid-network solver
scripts/check_msd.py     statistical checks on the output
docs/simulation-review.md  issue log and CUDA/CPU parity notes
build/, bin/             generated (git-ignored)
```

## Build

| Command | Result |
|---|---|
| `make` | `bin/mainDiff_cpu` |
| `make BACKEND=cuda` | `bin/mainDiff_cuda` (adds `-DUSE_CUDA`, links `cudart`) |
| `make BACKEND=cuda ARCH=sm_86 CUDA_HOME=/opt/cuda` | override GPU architecture / CUDA location (defaults `sm_61`, `/usr/local/cuda`) |
| `make clean` | remove `build/` and `bin/` |

Header changes trigger rebuilds. Objects are kept per backend in `build/<backend>/`.

## Running and options

Run from the **project root**; paths are relative to it. The network is read from
`../Network Generation/Data/Geometry/csv/phi<phi>_lc<lc>_alpha<alpha>_sigma<sigma>/<sample>/`.

Options are `key=value` (a leading `--` is allowed). Anything not given keeps its default. Unknown keys, bad numbers and invalid values abort with a message before any file is read. Numbers accept scientific notation (`TotIters=1e6`); booleans are `true|false|1|0`.

**Network selection**

| Option | Default | Meaning |
|---|---|---|
| `phi` | `0.08` | text, part of the network folder name (must match the folder exactly) |
| `lc` | `1.5` | same |
| `alpha` | `0.002` | same |
| `sigma` | `100` | same |
| `samp` | `0` | sample index, `0`-`4`, picked from `ListOfSamples.csv` |

**Run control**

| Option | Default | Meaning |
|---|---|---|
| `TotIters` | `10e6` (1e7) | number of time steps |
| `deltaT` | `1e-6` | time step |
| `savefreq` | `500` | save a frame every this many steps |
| `printfreq` | `savefreq*500` | print progress every this many steps |
| `Nparticles` | `100` | number of particles |
| `PartPos` | `random` | `random` start positions (outside fibers when a network is used) or `middle` (box centre) |

**Mode switches**

| Option | Default | Meaning |
|---|---|---|
| `networkPresent` | `false` | `true` = particles move through the fiber network |
| `NetworkDeformable` | `false` | deformable network; **not available**, the program exits if set (with `networkPresent=true`) |
| `activeparticle` | `true` | active (self-propelled) vs passive, see below |
| `smoothcut` | `false` | rigid network, **CPU only**: repulsion `eps*(r^-5 - rc^-5)` that reaches 0 at the cutoff `rc = 1.1*(radpart+fibrad)`. Default is `eps*r^-5` cut off abruptly at `rc`, where it is still `1.1^-5 ≈ 62%` of its contact value, so particles behave slightly larger than `radpart`. Adds `_smooth` to the file names; the CUDA build exits if it is set |

**Physics**

| Option | Default | Meaning |
|---|---|---|
| `radpart` | `sampW/50` | particle radius (default depends on the loaded box width) |
| `eta` | `1.0` | viscosity; sets `mobility = 1/(6*pi*eta*radpart)` |
| `KbT` | `1e-3` | thermal energy; used for the default `epsilon` only |
| `epsilon` | `1e-2*KbT` | fiber-particle repulsion strength (`0` = free diffusion) |
| `Dt` | `5e-3` | translational diffusion coefficient |
| `Dr` | `10` | rotational diffusion coefficient. A comma list, `Dr=0.1,1,10`, runs one simulation per value |
| `Drift` | `5` | active speed `v0` |
| `omega` | `0,0,0` | imposed angular velocity, `omega=wx,wy,wz` |

`Dt` and `Dr` are independent inputs; they are not derived from `KbT` and `radpart`.

## Active vs passive

| | Passive (`activeparticle=false`) | Active (`activeparticle=true`) |
|---|---|---|
| Motion | Brownian + repulsion from fibers | same, plus self-propulsion `Drift * u` along an orientation `u` |
| Orientation `u` | not used | unit vector, rotates with rotational noise `Dr`, optional `omega`, renormalized every step |
| Options that matter | `Dt`, `epsilon`, `radpart`, `eta` | all of the above plus `Drift`, `Dr`, `omega` |
| Ignored options | `Drift`, `Dr`, `omega` | none |
| Orientation files | none (GPU) / written (CPU rigid) | written |

Per step (both solvers): `x += mobility*dt*F_rep + sqrt(2*Dt*dt)*N(0,1) [+ Drift*u*dt]`, then periodic wrap. Both CPU and GPU support active and passive in the rigid network. Free diffusion (no network) is CPU only.

## Modes: which solver runs

| `networkPresent` | `NetworkDeformable` | Solver |
|---|---|---|
| `false` | any | free diffusion in a periodic box, CPU only |
| `true` | `false` | rigid network: CPU (`bin/mainDiff_cpu`) or GPU (`bin/mainDiff_cuda`) |
| `true` | `true` | not available |

## Performance: how the rigid-network solver was made faster

> **Status:** implemented on the branches `perf/cell-grid-cpu` and `perf/cell-grid-cuda`; not on `main` until they are merged (delete this note then). `main` still scans every node.

**The bottleneck.** Each step, every particle was tested against every fiber node (`Nparticles x TotNodes` distance checks per step), although only the few nodes within the cutoff `1.1*(radpart+fibrad)` contribute. For a network with ~125,000 nodes almost all of that work was wasted. Both the CPU and the GPU solver did it, so the GPU (double precision, which is slow on consumer cards) did not beat a multi-core CPU.

**Cell grid (both solvers).** The rigid network never moves, so the nodes are binned once, before the time loop, into a uniform grid over the periodic box (`src/common/moduleCellGrid.h`):

- cell size is at least the cutoff, so every node inside the cutoff of a particle is in the particle's own cell or one of the 26 around it;
- the 27 cells are wrapped periodically, and the distance is still the minimum-image distance as before, so nodes beyond the box edge and tiny boxes (fewer than 3 cells per axis, where neighbours would repeat) are handled;
- node coordinates are stored sorted by cell, so each cell is one contiguous block of memory;
- the force formula and cutoff are unchanged; only the order of the sum differs, so results differ from the old code by floating-point rounding, not physics;
- at most 128 cells per axis (caps memory for a very small cutoff; cells just get larger).

For the ~125,000-node network with the default radius the cutoff is about 0.027 in a box of 1, i.e. about 37 cells per axis and roughly 70 nodes checked per particle instead of 125,786.

**CPU.** `calcRigidFiberParticleRep` now takes the grid; the OpenMP loop over particles is unchanged.

**CUDA.** The kernel changed shape because there is now very little work per particle:

- one thread per particle replaces one block per particle with a shared-memory tree reduction (and the occupancy / power-of-two block-size code that went with it);
- the grid (offsets and sorted coordinates) is uploaded to the device once; positions, orientations and random-number states stay on the device;
- data is copied back to the host only on save frames, and nothing is synchronised in between except launch-error checks.

**Measured (one network, phi 0.08, 125,786 nodes, 1000 particles, 10,000 iterations, on the development machine):**

| | before | after |
|---|---|---|
| CPU (OpenMP) | 11.4 min | 0.026 min |
| CUDA | 28.4 min | 0.089 min |

At this size the GPU run is still slower than the CPU run: about 5 s in total, of which context start-up, 10,000 small kernel launches and file writing are a large part. Compare again with many more particles or iterations before judging the GPU.

**How to check it is still correct**

```bash
g++ -std=c++11 -O2 -Isrc/common scripts/test_cellgrid.cpp -o test_cellgrid && ./test_cellgrid   # grid force == brute-force force
python scripts/check_msd.py "Data/.../xps_<name>.csv" --box W L H --dt-save <savefreq*deltaT> --Dt <Dt> --nodes coordsNodes.csv --contact <radpart+fibrad>
```

The first compares the grid with the brute-force sum on random data (including tiny boxes and nodes outside the box) and prints `OK`. The second must not report `OVERLAP`. A run with `epsilon=0` does **not** test the grid, since the force is then zero; compare a run with the default `epsilon` against one from `main` instead (the mean MSD curves should agree within noise).

**Limits.** The grid is built once, so it only suits the rigid network; a deformable network (moving nodes) would have to rebuild it. The cutoff must stay below half the box (same assumption as the minimum-image distance).

## Output files

Written to `Data/simResults/Rigid Network/<phi..._lc..._alpha..._sigma...>/<sample>/` for network runs and flat into `Data/simResults/No Network/` for free diffusion. For each run:

- `xps_<name>.csv`, `yps_...`, `zps_...`: one row per saved frame, one column per particle. Row 0 is the initial position; row *i* is time `i*savefreq*deltaT`.
- `nx_*`, `ny_*`, `nz_*`: orientations, same layout, written for active runs (and by the CPU rigid solver in passive runs too).
- The name encodes the settings (particle count, radius, `Dt`, epsilon, active `_v<Drift>_DR<Dr>` or `_passive`, iterations, `deltaT`, `savefreq`). Re-running with identical settings overwrites the files.
- Free-diffusion names have no epsilon and write the iteration count like `2e+06`: active `<N>Particle_v<Drift>_<PartPos>_rp.._DT.._DR.._T.._dt.._saveFreq..`, passive `<N>Particle_passive_<PartPos>_rp.._DT.._T.._dt.._saveFreq..`.

## Checking results

```bash
python scripts/check_msd.py --self-test     # self-test of the checker (needs numpy)
python scripts/check_msd.py "Data/.../xps_<name>.csv" --box W L H --dt-save <savefreq*deltaT> --Dt <Dt>
# add  --nodes coordsNodes.csv --contact <radpart+fibrad>  to test for particle-fiber overlap
```

For a free-diffusion test run with `epsilon=0 activeparticle=false`: the diffusion coefficient from the mean squared displacement should match `Dt`, and the per-step noise should look Gaussian (excess kurtosis near 0). CPU and GPU use different random generators, so compare statistics, not trajectories.

## MSD and scaling exponents

`scripts/calcMSD.py` (needs numpy and matplotlib) plots the mean squared displacement (MSD) of rigid-network runs and fits its power-law exponent. Run it from the project root; arguments are `key=value` with the C++ option names, and one key may be a comma list (the swept variable, one plot column per value):

```bash
python scripts/calcMSD.py --self-test
python scripts/calcMSD.py Drift=0.05,0.5,5 Dr=10 Nparticles=1000 TotIters=2e6 --out msd_drift.png
```

It rebuilds the output file name from those variables and uses every sample folder that holds the run (samples are pooled).

**How the MSD is computed**

1. Load `xps/yps/zps` and unwrap the periodic boundaries (assumes a particle moves less than half a box between saved frames).
2. Drop the first `--skip` saved frames (default 3). This only moves the first time origin; a lag of `k` frames is always `k*savefreq*deltaT`, so the time axis and the windows below are not shifted. Three frames is a tiny time, so it is not an equilibration cut.
3. Drop particles whose xy step between two saved frames exceeds `--jump` x `W` (default 0.1), as teleports.
4. For each particle, the MSD at lag `k` is the average of `|r(t+k) - r(t)|^2` over all time origins `t` (done by FFT). Lag 0 is not plotted (log axis). Plots stop at `--max-lag` of the run (default 0.5) because long lags have few averages.
5. The thin grey lines are single particles (every `--thin`-th), the blue dashed line is the mean over all particles and samples.

**Exponent fits.** For each particle the exponent is the least-squares slope of `log10(MSD)` against `log10(lag)` inside a lag-time window. The value in the label is the mean over particles; each window has its own histogram.

| Run | Windows (lag time) |
|---|---|
| Passive, or `Drift=0` | one window, `--fit` (default `2e-3` to `2e-1`) |
| Active | **ballistic** `2*t_b` to `tau_r/3`, **tail** `10*tau_r` to the end of the plot |

with `t_b = 6*Dt/Drift^2` (where the active term overtakes passive diffusion) and `tau_r = 1/(2*Dr)` (orientation memory time). They are computed from each column's own `Dt`, `Drift`, `Dr`, so a sweep gets a window per column. For the defaults (`Dt=5e-3`, `Drift=5`, `Dr=10`): `t_b = 1.2e-3`, `tau_r = 0.05`, ballistic window `2.4e-3` to `1.7e-2`, tail starts at `0.5`. Override with `--ballistic TMIN TMAX` and `--tail TMIN TMAX`. A window with fewer than 2 saved lags is skipped with a message, so keep `savefreq*deltaT` well below `t_b`.

Expected values for a **free** active particle: `MSD = 6*Dt*t + 2*Drift^2*[t/(2*Dr) - (1 - exp(-2*Dr*t))/(2*Dr)^2]`. Slope 1 for `t < t_b`, approaching 2 for `t_b << t << tau_r` (about 1.8 inside the default ballistic window, because the passive term is still present), and 1 for `t >> tau_r` with `D_eff = Dt + Drift^2/(6*Dr)`. Inside a network the ballistic slope is lower and the tail can stay below 1 (cages) until the run is long enough to escape them.

**Free-diffusion reference.** For each column the script looks in `Data/simResults/No Network/` (`--free-root`) for the free run with the same `Nparticles`, `PartPos`, `radpart`, `Dt`, `Dr`, `Drift`, active or passive, `TotIters`, `deltaT`, `savefreq`. If it exists, its mean MSD is drawn in red and its exponents are fitted in the same windows (dotted guide lines, `alpha^free` labels); if not, the reference is skipped with a message. Create it with, for example, `./bin/mainDiff_cpu networkPresent=false Nparticles=1000 TotIters=2e6`.

The window factors (2, 1/3, 10) are rules of thumb, not exact crossovers.

## Known limits

- The CUDA code has not been compiled or run in the development environment; test on your GPU before relying on it.
- Repulsion acts between particle centres and fiber **nodes** (not segments), with a hard cutoff at `1.1*(radpart+fibrad)`; keep node spacing small compared to `radpart`.
- Periodic images are used for the repulsion, which assumes the network is periodic too and the cutoff is under half the box.
- Open issues and the CUDA parity notes are in `docs/simulation-review.md`.

