# Deviations, bugs and limitations

Back to the [README](../README.md).

## Deviations from the authors' setup

| # | Deviation | Why | Expected impact |
|---|---|---|---|
| D1 | Python 3.10 with dependency versions resolved in Oct 2026 (SB3 2.2.1, gymnasium 0.29.1, minigrid 2.2.1) | The repository pins ranges, not versions | Small; our reruns match the paper |
| D2 | Atari ROMs copied from the `ale-py` 0.10.1 wheel | ROM download blocked in our workspace | None (same files; Atari not used for training) |
| D3 | Added `setuptools<70` | `sacred` needs `pkg_resources` | None |
| D4 | Julia 1.9.4 from conda-forge, packages straight from GitHub | Julia package servers blocked | None: outputs identical to the authors' |
| D5 | `OMP_NUM_THREADS=1` per training run | Thread contention made runs about 10× slower | Speed only |
| D6 | First code check: 500k / 1M step budget instead of 5M | Compute | Only affects runs that had not converged |
| D7 | First code check on KeyCorridor: 3 seeds, one setting per algorithm | Kept the first check small | Weaker estimate; reported as such |
| D8 | Behaviour-cloning test fails (PyTorch ≥ 2.6 `weights_only`) | Library change | Affects only the exploration-policy claim, which we do not test |
| D9 | Our logging trainer: no early stopping, greedy evaluation every 1k steps (authors: 10k), all rules scored from one run, stop when all rules have fired + 200k steps or at 2M steps (paper: 5M) | Needed to compare "solved" rules; compute | None on the released code's rule (R3/R8); the 2M cap changes no aggregated value of the 240 reruns. In Claims 3–4, "not solved" means not within 2M |
| D10 | Training on a Windows laptop | Compute | A test run gave identical results on Linux |
| D11 | Bonus strengths c ≠ 1: reward = base + c × (authors' bonus) | Claim 3 dose-response (our extension) | c = 0 and c = 1 equal the authors' MDPs exactly |
| D12 | Four new bonus kinds (ideal potential-based, straight-line, noisy at 4 noise sizes, step penalty), applied by a wrapper that looks up a table | Claim 3 extension | Not a paper number; checked against the tables in every reachable state |
| D13 | Our own corridor tasks: the authors' MiniGrid wrappers plus an outer wrapper for coin and decoy rewards | Claim 4 | Not a paper number; tables built with the authors' `construct_mdp.jl` and checked against 2,000 random games per task |
| D14 | Figure 2 toys trained with PPO/DQN on a one-hot state; rebuilt with shuffled action labels | The paper only computes their theory; the original toys let a network learn "always press 0" | Theory unchanged (checked); original-toy runs kept as evidence |
| D15 | DQN diagnostic variants (Double DQN, time-out as episode end) and tabular Q-learning | Claim 3 "why" tests | Diagnostics only |
| D16 | State lookup by a platform-independent key (`scripts/state_keys.py`) | Pickled states differ between Windows and Linux (int32 vs int64) | None after the fix; 118 affected runs were redone |
| D17 | `train_logged.py --device`, default `cpu` (recorded in `meta.json`) | Keeps all MiniGrid runs on the CPU | None: all runs used the CPU |

## Bugs we found and fixed in our own code

- **Platform-dependent state hash and truncated keys** broke the bonus lookup on Windows. Fixed by D16; 118 runs redone; an exhaustive check was added.
- **Toy shortcut:** the correct action was always action 0. Fixed by D14; 180 runs redone.
- **Crashed runs were counted as finished** (unsolved). The trainer now records the error, and the runner and scorer skip such runs (`scripts/mark_crashed_runs.py` marks older ones).
- **A Julia batch script reported success** for a job killed for lack of memory. Fixed; the job was rerun.

## Known limitations

- **Only MiniGrid was retrained.** Atari and Procgen need image-based networks and GPUs, which were out of reach for this project.
- **Rebuilding the corridor tables from scratch** with `construct_mdp.jl` gave 12 states instead of the 36 in our checked tables in a later test. The cause is probably how our environments were registered at build time. Use the checked tables in `data/custom_tables/`; all Claim 4 theory outputs reproduce exactly from them.
