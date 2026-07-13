# Hopper results

This directory contains the compact, publication-facing subset of the course results. Raw monitor logs, saved policies, per-seed learning curves, and intermediate diagnostics are reproducible outputs and are not stored in the cleaned repository.

> These files archive the original course submission. They predate the adaptive episode-feedback ordering fix documented in [`docs/AUDIT.md`](../../docs/AUDIT.md) and have not yet been regenerated with the corrected code.

## Protocol

- PPO with identical hyperparameters across all methods.
- Five seeds: `1000`–`1004`.
- One nominal source environment and five deterministic target domains.
- Target gaps increase monotonically from `T1` to `T5`.
- Success threshold: episodic return `>= 1300`.
- Evaluation episodes: 50 at 1M and 5M steps; 40 at 3M steps.

## Files

| File | Contents |
| --- | --- |
| [`ppo_1m_summary.csv`](ppo_1m_summary.csv) | Aggregate metrics after 1M training steps |
| [`ppo_3m_summary.csv`](ppo_3m_summary.csv) | Aggregate metrics after 3M training steps |
| [`ppo_5m_summary.csv`](ppo_5m_summary.csv) | Aggregate metrics after 5M training steps |
| [`figures/median_return_vs_gap_5m.png`](figures/median_return_vs_gap_5m.png) | Median return over increasing dynamics mismatch |
| [`figures/success_rate_vs_gap_5m.png`](figures/success_rate_vs_gap_5m.png) | Success rate over increasing dynamics mismatch |
| [`figures/entropy_vs_timesteps_5m.png`](figures/entropy_vs_timesteps_5m.png) | Evolution of the training-distribution entropy/proxy |

## Budget-dependent behavior

| Budget | Strongest observed behavior |
| --- | --- |
| 1M steps | ADR (simple) adapts quickly and reaches a 99.1% average target success rate, but later experiments expose high variance. |
| 3M steps | ADR (simple), ADR (boundary-based), and DORAEMON are all competitive; their average target success rates are 93.8%, 87.2%, and 91.2%, respectively. |
| 5M steps | DORAEMON is strongest and most stable, reaching a 98.2% average target success rate and a mean worst-target return of 1550.2. |

The CSVs contain means and standard deviations across seeds. The interpretation, equations, target multipliers, and limitations are documented in the [course report](../../docs/course-report.pdf).
