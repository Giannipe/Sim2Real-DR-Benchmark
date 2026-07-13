# 🤖 Sim2Real-DR Benchmark

A controlled benchmark of domain-randomization strategies for zero-shot robustness in MuJoCo locomotion.

[Course report](docs/course-report.pdf) · [Pipeline guide](docs/PIPELINE.md) · [Curated results](results/hopper/README.md) · [Post-submission audit](docs/AUDIT.md)

> 🎓 Developed by **Giovanni Pepe** and **Daniele Panzarella** as the **VANDAL group project** for the Robot Learning course in the MSc in Mechatronic Engineering at Politecnico di Torino (2025/26).

![Median return across increasingly difficult target domains](results/hopper/figures/median_return_vs_gap_5m.png)

## Overview

This project studies how the choice of training distribution affects the robustness of a reinforcement-learning policy under dynamics mismatch. A PPO policy is trained in a nominal **source** simulator, with domain randomization applied only during training, and then evaluated without further adaptation on five deterministic target domains (`T1`–`T5`).

The targets progressively perturb body masses, joint damping, and contact friction. For Hopper, the hardest target reaches multipliers of `0.75` and `1.25` relative to the nominal model. The evaluation is therefore a reproducible **sim-to-sim proxy for sim-to-real transfer**; no policy was deployed on physical hardware.

The code contains both Hopper and Humanoid environments. The experiments, report, and results published in this repository concern **Hopper**; Humanoid support should be considered experimental.

## Compared strategies

| Method | Training distribution |
| --- | --- |
| `no_dr` | Nominal source dynamics only |
| `udr` | Fixed independent uniform ranges |
| `cdr` | Uniform ranges widened according to a training-time curriculum |
| `adr_simple` | Ranges expanded or contracted from an episode-level performance signal |
| `adr_paper` | Boundary-based Automatic Domain Randomization with performance buffers |
| `doraemon` | Factorized Beta distributions updated by constrained entropy maximization |

All methods share the same policy architecture, PPO hyperparameters, seeds, evaluation targets, and success threshold.

## 📊 Main results

The table below summarizes the submitted 5-million-step Hopper experiment. Values are means over five deterministic seeds (`1000`–`1004`); each policy was evaluated for 50 episodes on the source and on every target. Success means an episodic return of at least `1300`.

| Method | Source return | Target average return | Worst-target return | Target success rate |
| --- | ---: | ---: | ---: | ---: |
| No DR | 1536.5 | 913.7 | 437.4 | 41.3% |
| UDR | 1506.5 | 1224.5 | 946.3 | 54.8% |
| CDR | 1453.8 | 1445.2 | 1199.9 | 75.3% |
| ADR (simple) | 1216.7 | 1283.8 | 1101.2 | 71.9% |
| ADR (boundary-based) | 1520.3 | 1530.0 | 1315.7 | 86.0% |
| **DORAEMON** | **1578.4** | **1626.3** | **1550.2** | **98.2%** |

At the largest budget, DORAEMON provides the best average and worst-case target performance with the lowest variability. The full study also shows a budget-dependent trade-off: the aggressive ADR variant is strongest at 1M steps, whereas conservative ADR and entropy-constrained randomization benefit more from longer training.

Standard deviations, the 1M and 3M comparisons, and the complete discussion are available in the [curated results](results/hopper/README.md) and the [course report](docs/course-report.pdf).

> **Reproducibility note:** the report and curated figures are archived from the original course submission. During this cleanup, an episode-feedback ordering issue affecting the adaptive methods was corrected. The expensive benchmark has not been rerun after that correction, so the published numbers describe the submitted experiment rather than a validation of the corrected code. See the [post-submission audit](docs/AUDIT.md) for the exact impact and fix.

![Success rate across increasingly difficult target domains](results/hopper/figures/success_rate_vs_gap_5m.png)

## Experimental protocol

- Environment: custom MuJoCo Hopper, with a nominal source and five fixed target domains.
- Algorithm: Proximal Policy Optimization (PPO).
- Training budgets: 1M, 3M, and 5M environment steps.
- Random seeds: `1000`, `1001`, `1002`, `1003`, and `1004`.
- Evaluation: zero-shot, deterministic policy, no target-domain randomization.
- Metrics: source return, average target return, worst-target return, median return, and success rate.

## Installation

Python 3.10 is recommended; the code uses Python 3.10 type syntax.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Linux or macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the regression tests:

```bash
python -m unittest discover -s tests
```

The saved training artifacts record the reference stack as Python 3.10.12, Stable-Baselines3 2.7.0, PyTorch 2.8.0 (CPU), NumPy 2.2.6, and Gymnasium 1.2.3. The current `requirements.txt` keeps the scientific and plotting dependencies explicit while allowing platform-appropriate installations.

## 🚀 Running the benchmark

Run a short smoke experiment first:

```bash
python src/sim2real_dr/scripts/run_benchmark.py \
  --task hopper \
  --method no_dr \
  --algo ppo \
  --timesteps 5000 \
  --seeds 1 \
  --eval_episodes 1 \
  --tag smoke
```

Run one domain-randomization method:

```bash
python src/sim2real_dr/scripts/run_benchmark.py \
  --task hopper \
  --method doraemon \
  --algo ppo \
  --timesteps 1000000 \
  --seeds 5 \
  --eval_episodes 50
```

Run the full six-method pipeline:

```bash
python src/sim2real_dr/scripts/run_pipeline.py \
  --task hopper \
  --algo ppo \
  --timesteps 5000000 \
  --seeds 5 \
  --eval_episodes 50 \
  --run_id reproduction
```

The full experiment is computationally expensive: it trains 30 policies for a single budget. Use a fixed `--run_id` together with `--skip_existing` to resume an interrupted run. See [docs/PIPELINE.md](docs/PIPELINE.md) for configuration overrides, output paths, and plot regeneration.

## Repository layout

```text
configs/                    Domain-randomization configurations
docs/
  AUDIT.md                  Post-submission correctness and provenance audit
  PIPELINE.md               Reproduction and output guide
  course-report.pdf         Submitted paper-style report
results/hopper/             Curated aggregate CSVs and figures
src/sim2real_dr/
  dr/                       DORAEMON optimization
  env/                      Custom Hopper/Humanoid environments and targets
  scripts/                  Training, evaluation, pipeline, and plotting tools
```

Generated models, raw monitor logs, and intermediate plots are written below `runs/` and are intentionally ignored by Git. The public repository retains the aggregate data needed to inspect the reported results without shipping every generated artifact.

## Limitations

- The study evaluates sim-to-sim robustness, not transfer to a physical robot.
- Reported experiments cover one locomotion morphology (Hopper).
- The ADR and DORAEMON implementations are practical course-project adaptations rather than exact reproductions of every detail in the original systems.
- Archived results predate the episode-feedback ordering fix described in `docs/AUDIT.md` and require a full rerun for revalidation.
- The target suite changes selected dynamics parameters but does not model sensor noise, latency, actuator uncertainty, or visual shift.

## 👥 Authors and provenance

- Giovanni Pepe — Politecnico di Torino
- Daniele Panzarella — Politecnico di Torino

This work was originally carried out by the **VANDAL group** as a project for the Robot Learning course at Politecnico di Torino. This repository is the cleaned publication version of the jointly developed [course repository](https://github.com/VandalRobotLearning/project-extension-panzarella_pepe). If you use the project academically, cite the included report or the metadata in [`CITATION.cff`](CITATION.cff).
