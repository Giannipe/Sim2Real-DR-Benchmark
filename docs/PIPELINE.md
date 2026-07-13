# Experiment pipeline

The pipeline trains and evaluates the six methods in a fixed order:

```text
no_dr -> udr -> cdr -> adr_simple -> adr_paper -> doraemon
```

Each method uses the same algorithm settings, training budget, seed set, source environment, target suite, and success threshold.

## Setup

Run all commands from the repository root after activating the virtual environment and installing `requirements.txt`.

## Full experiment

Hopper:

```bash
python src/sim2real_dr/scripts/run_pipeline.py \
  --task hopper \
  --algo ppo \
  --timesteps 5000000 \
  --seeds 5 \
  --eval_episodes 50 \
  --run_id reproduction
```

Humanoid is implemented but was not part of the reported benchmark:

```bash
python src/sim2real_dr/scripts/run_pipeline.py \
  --task humanoid \
  --algo ppo \
  --timesteps 500000 \
  --seeds 1 \
  --eval_episodes 5 \
  --run_id humanoid_smoke
```

## Smoke run

Use a small budget to verify MuJoCo, environment registration, training, evaluation, and plotting before starting a full run:

```bash
python src/sim2real_dr/scripts/run_pipeline.py \
  --task hopper \
  --timesteps 5000 \
  --seeds 1 \
  --eval_episodes 1 \
  --run_id smoke
```

## Resume or overwrite

Run identifiers are part of every output folder name. Reuse the same identifier when resuming:

```bash
python src/sim2real_dr/scripts/run_pipeline.py \
  --task hopper \
  --timesteps 5000000 \
  --seeds 5 \
  --eval_episodes 50 \
  --run_id reproduction \
  --skip_existing
```

Use `--overwrite` only when intentionally reusing existing folders. It may replace aggregate CSVs for methods that run again.

## Single-method benchmark

```bash
python src/sim2real_dr/scripts/run_benchmark.py \
  --task hopper \
  --method cdr \
  --algo ppo \
  --timesteps 1000000 \
  --seeds 5 \
  --eval_episodes 50 \
  --run_id cdr_reproduction
```

Valid methods are `no_dr`, `udr`, `cdr`, `adr_simple`, `adr_paper`, and `doraemon`.

## Configuration overrides

Default configurations live in `configs/<task>/`.

Override one method in the full pipeline:

```bash
python src/sim2real_dr/scripts/run_pipeline.py \
  --task hopper \
  --timesteps 1000000 \
  --seeds 5 \
  --run_id custom \
  --method_dr_config doraemon=./configs/hopper/doraemon.json
```

Repeat `--method_dr_config` to override multiple methods. A global `--dr_config` is also available, but per-method overrides are safer because the methods expect different schemas.

## Output layout

```text
runs/
  bench/
    <method>/<run_name>/
      meta.json
      results.csv
      seed_<seed>/learning_curve.png
      report/
    pipeline_<run_name>/
      pipeline_summary.csv
      meta_check.json
      plots/
      tables/
  models/<method>/<task>/<run_name>/seed_<seed>/
  tmp/<task>/<method>/<run_name>/seed_<seed>/
```

- `runs/bench/` contains aggregate evaluation data and generated reports.
- `runs/models/` contains serialized Stable-Baselines3 policies.
- `runs/tmp/` contains monitor logs and method-specific diagnostics.

The entire `runs/` tree is ignored by Git. Copy only deliberately curated aggregate files into `results/` when preparing a release.

## Regenerate a per-method report

```bash
python src/sim2real_dr/scripts/plotting/make_plots.py \
  --results runs/bench/cdr/<RUN_NAME>/results.csv \
  --outdir runs/bench/cdr/<RUN_NAME>/report
```

Add `--full` for range-evolution and method-specific diagnostics.

## Regenerate an aggregate report

```bash
python src/sim2real_dr/scripts/plotting/pipeline_report.py \
  --bench_root runs/bench \
  --run_name <RUN_NAME> \
  --outdir runs/bench/pipeline_<RUN_NAME>
```

The aggregate report checks shared PPO parameters and the success threshold before combining methods. Its primary table is `pipeline_summary.csv`.
