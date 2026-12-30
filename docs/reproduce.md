# Reproducing every result

One row per result: the command, where its output is saved, and the note that explains it. Back to the [README](../README.md).

## Setup

1. **Authors' code, Python 3.10 and Julia 1.9.4:** follow [`setup/SETUP.md`](../setup/SETUP.md). It includes the three fixes we needed (missing `setuptools`, Atari ROMs, Julia packages). Exact versions: `setup/requirements-frozen.txt`.
2. **Analysis only (no training):** `pip install -r setup/requirements-analysis.txt`. Most tables in `results/` regenerate from the scored runs in this repository alone. The exceptions need theory values of MDPs built from the BRIDGE subset (steps 4–5, then the Julia step in the Claim 3 table): `shaping_runs.py`, `shaping_kinds_runs.py` and the scripts that build or check those MDPs.
3. **Training:** install the authors' package, then `pip install -r setup/requirements-train.txt`. We trained on a Windows laptop (Anaconda) and checked a run against a Linux machine: identical results. The runner sets `OMP_NUM_THREADS=1` per run.
4. **BRIDGE subset** (only for the Claim 3 and 4 theory and our own H). From the BRIDGE archive, copy these 23 MiniGrid folders (about 85 MB) to `~/data/bridge/`:
   - `mdps/`: DoorKey-5x5, DoorKey-6x6, DoorKey-8x8, Empty-5x5, Empty-8x8, Empty-16x16, FourRooms, KeyCorridorS3R1, LavaCrossingS9N1, LavaGapS6, MultiRoom-N2-S4, ObstructedMaze-1Dl, SimpleCrossingS9N1, Unlock (all `MiniGrid-…-v0`);
   - `mdps_with_reward_shaping/`: the 8 DoorKey-6x6/8x8 shaped versions and LavaCrossingS9N1-DistanceShaped.
5. **Tables of our own tasks** (Claim 4): `cp -r data/custom_tables/* ~/data/`.

Run every command below **from the repository root**. Analysis scripts print their result; redirect it to the output file named in the tables (for example `python analysis/table2_reruns.py > results/table2_reruns/output.txt`).

## How to reproduce each result

**Cost guide.** Most analysis scripts take seconds to a few minutes. The authors' Julia bound computation takes up to about 1.7 hours per MDP. Training sets take hours to days on a laptop (the 240 reruns took about 19 hours with 10 parallel jobs; set A several days).

### Claim 1: Tables 1 and 2

| Result | Command | Output | Details |
|---|---|---|---|
| Tables 1–2 from the paper's and the dataset's numbers | `python analysis/compare_paper_dataset.py` | `results/dataset_comparison/output.txt` | [`dataset_comparison.md`](dataset_comparison.md) |
| Check of the authors' code (Julia analysis, GORP, PPO/DQN) | see the note | `results/analysis_check/`, `gorp_check/`, `rl_check/` | [`code_check.md`](code_check.md) |
| 240 reruns (12 MiniGrid tasks × PPO/DQN × 2 settings × 5 seeds) | `python scripts/run_rerun_set.py --jobs 8` | `results/reruns/` | [`claim1_2_reruns.md`](claim1_2_reruns.md) |
| Table 2 on our reruns, rules R1–R8 | `python analysis/table2_reruns.py` | `results/table2_reruns/output.txt` | same |

### Claim 2: robustness of "H beats earlier bounds"

| Result | Command | Output | Details |
|---|---|---|---|
| Game-clustered bootstrap, per benchmark, simple baselines | `python analysis/zero_compute_checks.py` | `results/zero_compute_checks/output.txt` | [`zero_compute_checks.md`](zero_compute_checks.md) |
| The comparison under rules R1–R8 on our reruns | `python analysis/table2_reruns.py` | `results/table2_reruns/output.txt` | [`claim1_2_reruns.md`](claim1_2_reruns.md) |
| Power: how many tasks are needed to see H beat EPW | `python analysis/power_claim2.py` | `results/power_claim2/output.txt` | [`uncertainty.md`](uncertainty.md) |
| Why the random-play baseline does so well | `python analysis/why_random_baseline.py` | `results/why_random_baseline/output.txt` | [`why_findings.md`](why_findings.md) |
| H vs 1/P and EPW per benchmark (paper's and dataset's numbers), game-clustered intervals | `python analysis/benchmark_h_vs_random.py` | `results/zero_compute_checks/benchmark_h_vs_random.txt` | [`poster_check.md`](poster_check.md) |

### Claim 3: reward shaping

| Result | Command | Output | Details |
|---|---|---|---|
| Bonus-strength MDPs (c = −1 … 2) | `python analysis/build_scaled_shaping.py` | `~/data/scaled/` | [`claim3_shaping_strength_and_kinds.md`](claim3_shaping_strength_and_kinds.md) |
| Their H, EPW, k_min (authors' Julia code) | `EH_CODE=~/effective-horizon JULIA=~/jl/bin/julia analysis/run_scaled_shaping_julia.sh ~/data/scaled`, then `python analysis/scaled_shaping_summary.py` | `results/scaled_shaping/output.txt` | same |
| Strength runs (180) and results | `python scripts/run_rerun_set.py --shaping`, then `python analysis/shaping_runs.py` | `results/shaping/`, `results/shaping_runs/output.txt` | same |
| Four other bonus kinds; check of the training-time bonus against the tables | `python analysis/build_shaping_kinds.py`; `python analysis/check_shaping_kinds_wrapper.py` | `~/data/kinds/`, `data/shaping_potentials/`, `results/shaping_kinds/wrapper_check.txt` | same |
| Their theory values; why LavaCrossing gives H = ∞ | `analysis/run_scaled_shaping_julia.sh ~/data/kinds`; `python analysis/shaping_kinds_theory.py`; `python analysis/shaping_kinds_why.py` | `results/shaping_kinds/theory.txt`, `why.txt` | same |
| Bonus-kind runs (160) and results | `python scripts/run_rerun_set.py --kinds`, then `python analysis/shaping_kinds_runs.py` | `results/shaping_kinds/runs.txt` | same |
| The authors' bonuses on 14 games (set A, 600 runs): pre-flight check, runs, analysis | `python scripts/check_set_a.py`; `python scripts/run_rerun_set.py --bridge-shaped --jobs 10`; `python analysis/table3a_reruns.py` | `results/shaping_bridge/`, `results/table3a_reruns/output.txt` | [`claim3_authors_bonuses.md`](claim3_authors_bonuses.md) |
| Set A: is H's lead on direction more than chance? (game-level tests, constant-guess baselines) | `python analysis/claim3_direction_test.py` | `results/table3a_reruns/direction_test.txt` | [`poster_check.md`](poster_check.md) |
| Why DQN gets stuck (traces, Double DQN, time-out variants, tabular Q-learning, value gaps) | `dqn_shaping_trace.py`, `dqn_shaping_mechanism.py`, `shaping_dqn_behaviour.py`, `tabular_q_shaping.py`, `shaping_gap_profile.py`, `shaping_optimal_policy_check.py` (in `analysis/`; usage at the top of each) | `results/shaping_why/` | [`why_findings.md`](why_findings.md) |
| Seed intervals for Claims 3 and 4 | `python analysis/seed_bootstrap.py` | `results/uncertainty/output.txt` | [`uncertainty.md`](uncertainty.md) |

### Claim 4: our own tasks

| Result | Command | Output | Details |
|---|---|---|---|
| Figure 2 toy tables (ours vs the authors' code); shuffled-label versions | `python analysis/figure2_synthetic.py`, `analysis/run_figure2_julia.sh`; `python analysis/build_toy_shuffled.py` | `results/figure2_synthetic/output.txt`, `results/custom_envs/toy_shuffled_build.txt` | [`claim4_custom_tasks.md`](claim4_custom_tasks.md) |
| Corridor tables match the live games | `python analysis/check_custom_envs.py` | `results/custom_envs/check.txt` | same |
| Theory values and predictions (written before training) | `python analysis/custom_theory.py` | `results/custom_envs/theory.txt`, `data/custom_mdps/summary.csv` | same |
| Training runs (540 main + 110 optional) | `python scripts/run_rerun_set.py --custom`; `python scripts/run_rerun_set.py --extra` | `results/custom/` | same |
| Results; optional tests (bump size, decoy distance) | `python analysis/custom_runs.py`; `python analysis/trap_distance_random.py`; `python analysis/optional_tests.py` | `results/custom_envs/runs.txt`, `trap_distance_random.txt`, `results/optional_tests/output.txt` | same |
| Exact chance that random play reaches the goal or the decoy, all corridors | `python analysis/decoy_exact.py` | `results/custom_envs/decoy_exact.txt` | [`poster_check.md`](poster_check.md) |
| Our independent H implementation, vs the authors' bound and GORP runs | `python analysis/own_effective_horizon.py`; `python analysis/own_eh_vs_gorp_runs.py`; `python analysis/own_eh_table2.py` | `results/own_effective_horizon/` | [`own_effective_horizon.md`](own_effective_horizon.md) |

### Training tools

- `scripts/train_logged.py`: one training run with the authors' environment wrappers and hyperparameters. It logs every training episode, every iteration and a greedy evaluation every 1,000 steps, and does not stop at the first success.
- `scripts/run_rerun_set.py`: runs a whole set in parallel on any OS (`--dry-run` lists the runs, `--jobs N` sets parallelism). It is restartable: stop it and start it again, and finished runs are skipped while crashed runs are redone. When a set finishes, it scores it.
- `scripts/score_runs.py`: turns logged runs into sample complexities under rules R1–R8 (defined in [`claims_and_controls.md`](claims_and_controls.md)). Aggregation as in the paper: median over 5 seeds, then the best of 2 settings.

## Raw data

- **In this repository:** for every training run, the scored result (`runs_scored.csv`, `aggregated.csv`) and its settings (`meta.json`), plus all analysis outputs.
- **Raw per-episode logs** (about 240 MB) are attached to the [v1.0 release of the group's original repository](https://github.com/vunderscore/effective-horizon-reproduction/releases/tag/v1.0), one archive per run set:

| Archive | Run set | Extract from |
|---|---|---|
| `reruns_raw_logs.tar.gz` | 240 reruns (Claims 1–2) | `results/` |
| `shaping_strength_raw_logs.tar.gz` | 180 bonus-strength runs (Claim 3) | `results/` |
| `shaping_kinds_raw_logs.tar.gz` | 160 bonus-kind runs (Claim 3) | `results/shaping/` |
| `set_a_authors_bonuses_raw_logs.tar.gz` | 600 runs on the authors' shaped tasks (Claim 3) | repository root |
| `claim4_custom_raw_logs.tar.gz` | 360 corridor and original-toy runs (Claim 4) | `results/` |
| `claim4_toys_shuffled_raw_logs.tar.gz` | 180 shuffled-toy runs (Claim 4) | `results/` |
| `optional_tests_raw_logs.tar.gz` | 110 optional runs (bump size, decoy distance) | `results/` |

Some archives also contain an older copy of the scored files (`runs_scored.csv`, `aggregated.csv`, `scores.txt`). **Extract without overwriting** the files already in the repository, for example `cd results && tar --skip-old-files -xzf ../reruns_raw_logs.tar.gz` (GNU tar; on Windows `tar -xkzf`). Scripts that need raw logs (for example `seed_bootstrap.py`, the DQN "why" scripts and re-scoring with `scripts/score_runs.py`) then find them in place.

## README figures and animations

| Asset | Command | Needs |
|---|---|---|
| `assets/learning_curves.png`, `assets/learning_curves_all_tasks.png` | `python analysis/learning_curves.py` | the raw logs of the reruns, set A and the corridor tasks (previous section) |
| `assets/gifs/*.gif` | `python scripts/train_demo_policy.py …` once per task, then `python scripts/render_policy_gifs.py` | the training setup (step 3) |
| `assets/fig_*.png` | taken from the report PDF | – |

The study's own runs logged episodes but not network weights, so the animations come from **separate demo runs** with the same wrappers, networks and hyperparameters (seed 0, one setting). No number in the report comes from them. The exact commands:

```bash
python scripts/train_demo_policy.py --algo PPO --env MiniGrid-LavaGapS6-v0 --cap 800000 --snapshots 500000 600000 700000 800000
python scripts/train_demo_policy.py --algo PPO --env MiniGrid-DoorKey-5x5-v0 --cap 250000 --snapshots 150000 200000 250000
python scripts/train_demo_policy.py --algo PPO --env MiniGrid-MultiRoom-N2-S4-v0 --cap 450000 --snapshots 150000 250000 350000 450000
python scripts/train_demo_policy.py --algo PPO --env MiniGrid-EHRCorridorM-Trap-v0 --cap 400000 --snapshots 20000 200000 300000 400000
python scripts/train_demo_policy.py --algo PPO --env MiniGrid-EHRCorridorL-Coins-v0 --cap 450000 --snapshots 250000 350000 450000
python scripts/train_demo_policy.py --algo DQN --env MiniGrid-DoorKey-6x6-v0 --cap 600000 --snapshots 600000
python scripts/train_demo_policy.py --algo DQN --env MiniGrid-DoorKey-6x6-PickupShaped-v0 --cap 600000 --snapshots 600000
python scripts/render_policy_gifs.py
```

Each run takes about 3 to 20 minutes on one CPU core. For the greedy animations we show the first saved snapshot whose greedy play solves the task; the DQN bonus run is shown at its last step. `assets/gifs/rollouts.json` records every rollout shown. An eighth demo run (PPO on SimpleCrossingS9N1, 600k steps) was dropped: it solved its last 100 training episodes, but its greedy play still timed out.
