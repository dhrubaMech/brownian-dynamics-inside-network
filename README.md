# Brownian dynamics inside a fiber network

Brownian dynamics of spherical particles (passive or active) in a periodic box, optionally inside a rigid fiber network (steric repulsion from fiber nodes). Runs on CPU (OpenMP) or, for the rigid network, on a GPU (CUDA).

## Contents

- [Quick start](#quick-start)
- [Layout](#layout)
- [Build](#build)
- [Running and options](#running-and-options)
- [Active vs passive](#active-vs-passive)
- [Modes: which solver runs](#modes-which-solver-runs)
- [Output files](#output-files)
- [Checking results](#checking-results)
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

## Output files

Written to `Data/simResults/<No Network|Rigid Network>/...`. For each run:

- `xps_<name>.csv`, `yps_...`, `zps_...`: one row per saved frame, one column per particle. Row 0 is the initial position; row *i* is time `i*savefreq*deltaT`.
- `nx_*`, `ny_*`, `nz_*`: orientations, same layout, written for active runs (and by the CPU rigid solver in passive runs too).
- The name encodes the settings (particle count, radius, `Dt`, epsilon, active `_v<Drift>_DR<Dr>` or `_passive`, iterations, `deltaT`, `savefreq`). Re-running with identical settings overwrites the files.

## Checking results

```bash
python scripts/check_msd.py --self-test     # self-test of the checker (needs numpy)
python scripts/check_msd.py "Data/.../xps_<name>.csv" --box W L H --dt-save <savefreq*deltaT> --Dt <Dt>
# add  --nodes coordsNodes.csv --contact <radpart+fibrad>  to test for particle-fiber overlap
```

For a free-diffusion test run with `epsilon=0 activeparticle=false`: the diffusion coefficient from the mean squared displacement should match `Dt`, and the per-step noise should look Gaussian (excess kurtosis near 0). CPU and GPU use different random generators, so compare statistics, not trajectories.

## Known limits

- The CUDA code has not been compiled or run in the development environment; test on your GPU before relying on it.
- Repulsion acts between particle centres and fiber **nodes** (not segments), with a hard cutoff at `1.1*(radpart+fibrad)`; keep node spacing small compared to `radpart`.
- Periodic images are used for the repulsion, which assumes the network is periodic too and the cutoff is under half the box.
- Open issues and the CUDA parity notes are in `docs/simulation-review.md`.
