# Does the Effective Horizon predict when deep RL works?

**A reproducibility study of [*Bridging RL Theory and Practice with the Effective Horizon*](https://arxiv.org/abs/2304.09853) (Laidlaw, Russell & Dragan, NeurIPS 2023): about 1,830 PPO and DQN training runs, four claims tested, 18 new tasks built to break the theory.**

[Report (PDF)](report/report.pdf) · [Poster (PDF)](poster/poster_A0.pdf) · [Reproduce every result](docs/reproduce.md) · [Overview and glossary](docs/overview.md)

![Three trained PPO agents solving MiniGrid tasks](assets/gifs/gallery.gif)

*PPO agents on three of the 12 MiniGrid tasks we retrained, always playing their preferred action. The animations come from separate demo runs with the study's settings ([details](docs/reproduce.md#readme-figures-and-animations)).*

## The question

Deep RL often solves tasks that worst-case theory calls hopeless. The paper explains this with one number per task, the **effective horizon H**. Picture a very simple planner that tries every sequence of the next *k* actions and scores each by playing *m* random games to the end. Then

> **H = k + log_A(m)** for the cheapest *k* and *m* that work, with *A* the number of actions.

A low H means random play already points the right way, so the task should be easy. The predicted training cost is *T² · A^H* steps, where *T* is the episode length. We checked whether that holds up.

## What we found

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | The paper's Tables 1 and 2 reproduce | ✅ **Reproduced** | Our metric code recomputes both tables exactly. 240 reruns match the paper's step counts: median ratio **1.00× (PPO), 1.03× (DQN)** |
| 2 | H beats earlier bounds, however "solved" is defined | 🟡 **Right direction, not significant** | H is the best of the paper's five bounds under all 7 rules (+0.10 to +0.15 Spearman over the runner-up), but with 12 tasks every 95% interval includes 0 |
| 3 | H predicts whether a reward bonus helps | 🟡 **Partly** | H calls the direction right for **18 of 32** pairs with PPO (other predictors: 12 and 11). It does not predict the size of the effect |
| 4 | H predicts difficulty on tasks we built | 🟡 **Partly** | Right on delayed and on frequent rewards. Wrong when random play is misleading: it calls our three decoy corridors impossible, and PPO solves two of them |

**In one sentence:** the numbers reproduce, but the idea holds only in a weaker form. On MiniGrid, H ranks tasks almost exactly like a much simpler number we added, *how often a random player wins* (Spearman 0.99).

## Watching it happen

### A decoy that H calls impossible

![PPO in the decoy corridor, early and late in training](assets/gifs/corridor_trap.gif)

We built a corridor with the goal (green, +1) far ahead and a decoy (purple, +0.5) two cells behind the start. A random player ends at the decoy in 46% of games and reaches the goal in 0.05%. Judged by random play, the decoy looks like the better choice, and H comes out **infinite**. PPO is fooled at first (left: after 20k steps, 134 of 200 test games end at the decoy), then finds the goal (right: after 300k steps, 199 of 200 reach the goal). In the study it solved this task in 53k steps, about the same as without the decoy (62k). On the longest corridor, PPO did not solve the decoy version within 2M steps.

### A bonus that stops DQN

![DQN on DoorKey-6x6 without and with a key-pickup bonus](assets/gifs/key_bonus.gif)

Both agents had 600k training steps. Without a bonus (left), DQN fetches the key, opens the door and reaches the goal in 14 moves. With +0.2 for picking up the key (right), it collects the bonus, then drops and picks up the same key until time runs out. The door never opens. In the study, DQN failed on **11 of the 12** task pairs whose bonus pays for picking up the key. H and the other predictors describe only the task, so they cannot see a failure that belongs to one learner. [What we found about the cause](docs/why_findings.md).

### Frequent rewards make a long corridor easy

<img src="assets/gifs/corridor_coins.gif" width="440" alt="PPO walking a long corridor and collecting coins">

Adding small coins (yellow, +0.1) along the longest corridor cut PPO's cost from 1.08M to 98k steps. Here H is right and the random-win baseline is wrong: the chance of a random win is the same with and without coins.

## Learning curves

![Learning curves for three cases](assets/learning_curves.png)

*Share of the last 100 training episodes that reach the goal. Thin lines are 5 seeds, bold is their median. "Solved" means the median return of the last 100 episodes is optimal, which here means at least half of them reach the goal (dotted line). A finished run holds its last value.*

<details>
<summary><b>All 12 retrained tasks</b> (240 runs; the better of two settings is shown)</summary>

![Learning curves for all 12 tasks](assets/learning_curves_all_tasks.png)

*Numbers in the legends are the median steps to solve. Tasks are ordered roughly from easy to hard.*

</details>

## Results in figures

**Claim 1. Our reruns land on the paper's numbers; the published dataset does not.** The dataset's DQN column is several times higher than both the paper and our reruns. We could not find out why.

![Reruns against the paper](assets/fig_reruns_vs_paper.png)

**Claim 2. H stays ahead under every definition of "solved", by a margin that 12 tasks cannot confirm.** Points right of zero favour H; bars are 95% intervals.

![Lead of H under seven success rules](assets/fig_success_rules.png)

**A simpler baseline explains much of it.** Ranking tasks by how rarely a random player wins does about as well as H on Procgen and MiniGrid. H is clearly ahead only on Atari.

![H against the random-win baseline](assets/fig_h_vs_random.png)

**Claim 3. H gets the direction of a bonus right more often than the other predictors, but not its size.** For DQN, always guessing "it gets worse" beats every predictor (21 of 32).

![Predicted against measured effect of bonuses](assets/fig_shaping.png)

**Claim 4. On our own tasks, H predicts effects many orders of magnitude larger than PPO shows.** Stars are measurements.

![Predicted against measured effect on our own tasks](assets/fig_own_tasks.png)

## Quick start

Most result tables regenerate in seconds to a few minutes from the scored runs in this repository, with no training and no GPU:

```bash
pip install -r setup/requirements-analysis.txt
python analysis/compare_paper_dataset.py     # Claim 1: the paper's Tables 1 and 2
python analysis/table2_reruns.py             # Claims 1-2: our 240 reruns, seven success rules
python analysis/table3a_reruns.py            # Claim 3: the authors' bonuses on 14 games
python analysis/custom_runs.py               # Claim 4: our 18 tasks
```

To train an agent, install the authors' package ([setup guide](setup/SETUP.md)), then:

```bash
python scripts/train_logged.py --help
```

[`docs/reproduce.md`](docs/reproduce.md) has one row per result: command, output file and explanation.

## Repository layout

```
report/     final report (PDF) and the interim report
poster/     A0 poster (PDF)
assets/     figures, learning curves and animations used on this page
docs/       reproduce.md, deviations.md, overview.md, one note per experiment, the dated lab notebook
analysis/   one script per result; each prints the table saved in results/
scripts/    training, batch runner, scorer, our environments, animation scripts
data/       BRIDGE summary table, the paper's Table G.4, exact tables of our own tasks
results/    script outputs, scored runs and per-run settings
setup/      installation guide and pinned versions
```

## How far to trust this

- **Only MiniGrid was retrained.** The Atari and Procgen comparisons use the paper's and the dataset's numbers.
- **Twelve tasks is a small sample.** Our power analysis shows a non-significant result was likely even if the paper is right.
- **"Not solved" means not within 2M steps.** The paper used 5M.
- All 17 deviations from the authors' setup, and four bugs we found in our own code, are listed in [`docs/deviations.md`](docs/deviations.md).

## Team and credits

Group project for the Reinforcement Learning course, University of Zurich, Fall 2026. The group's original repository, with the raw logs, is [vunderscore/effective-horizon-reproduction](https://github.com/vunderscore/effective-horizon-reproduction).

- **Vishaak Prabakar** led the implementation, experiments, analysis and the report.
- **Harjot Singh** led the project proposal and the choice of claims and scope, studied the theory, set up the public repository, reran a subset of the experiments and helped build the poster.
- **Andrea Fraschetti** led the poster, checked results and reran a subset of the experiments.
- **Arjun Roy** led the paper selection, worked through the derivations and reran a subset of the experiments.

The full statement is in the [report](report/report.pdf). The method, the original code and the BRIDGE dataset are by Cassidy Laidlaw, Stuart Russell and Anca Dragan ([code](https://github.com/cassidylaidlaw/effective-horizon), [data](https://zenodo.org/records/10966777)). We call their code and do not copy it.

**Use of AI tools.** AI assistance is disclosed in the [report](report/report.pdf).

**Licence.** Our code is MIT ([`LICENSE`](LICENSE)). `data/summary.csv` and `data/summary_sticky.csv` belong to the BRIDGE authors (CC-BY-4.0).

```bibtex
@inproceedings{laidlaw2023effectivehorizon,
  title     = {Bridging {RL} Theory and Practice with the Effective Horizon},
  author    = {Laidlaw, Cassidy and Russell, Stuart and Dragan, Anca},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2023}
}
```
