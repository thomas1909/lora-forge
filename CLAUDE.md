# CLAUDE.md — LoRA Forge (BASWE Project 10)

## Goal
Reproducible LoRA fine-tuning pipeline for French legal-clause classification:
dataset curation (leak-free grouped splits), YAML run configs + sweep, file-based
experiment tracking, base-vs-tuned eval harness with catastrophic-forgetting
check. Training itself is GPU-only behind the `train` extra; everything else
runs offline with deterministic model stubs.

## Stack
Python 3.11 · `uv` · Pydantic v2 · PyYAML · pytest · ruff. GPU extra: torch,
transformers, peft, trl, datasets.

## Modules (`src/lora_forge/`)
- **data.py** — Example(instruction,input,output,source_id), LABELS (4 clause
  types), clean (exact dedup + invalid labels + empty inputs), near_duplicates
  (jaccard), split GROUPED by source_id (deterministic via seeded hash),
  assert_no_leakage, to_chat_format, Benchmark loader.
- **config.py** — LoraParams (rank/alpha=2x/dropout/target_modules), TrainParams
  (QLoRA flag, early stopping), RunConfig, load_config, sweep_grid.
- **tracker.py** — Tracker: start_run/log_metric/finish -> runs/*.json;
  comparison_table sorted by final metric.
- **models.py** — ModelClient protocol; BaseModelStub (weak domain) vs
  FineTunedStub (strong domain, forgets arithmetic on purpose); parse_label.
- **evalharness.py** — evaluate_domain (accuracy + per-label + outcomes),
  evaluate_general, compare (helped/hurt lists, forgetting flag >10pts drop),
  headline() portfolio sentence.
- **train.py** — lazy heavy imports (clean RuntimeError telling to
  `uv sync --extra train`); SFTTrainer + LoraConfig; saves ADAPTER ONLY;
  logs to Tracker.

## Commands
```bash
uv sync --extra dev --link-mode=copy
uv run --no-sync pytest -v
uv run --no-sync ruff check .
# GPU machine only:
uv sync --extra train && uv run python -m lora_forge.train configs/lora_r16.yaml
```

## Hard rules
- Splits are grouped by source_id — never random per-example.
- Test split is never used for hyperparameter choices.
- train.py must fail with the actionable RuntimeError when torch is absent.
- ruff + pytest green before stopping.
