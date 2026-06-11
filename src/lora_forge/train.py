"""LoRA training entrypoint (requires the `train` extra on a GPU machine).

`python -m lora_forge.train configs/lora_r16.yaml`

Everything heavy is imported lazily so the rest of the package (data curation,
tracking, evaluation) works without torch installed. The script is the
reproducibility contract: one config file -> one tracked run.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .config import RunConfig, load_config
from .data import assert_no_leakage, clean, load_examples, split, to_chat_format
from .tracker import Tracker


def train(config: RunConfig, tracker: Tracker | None = None) -> str:
    try:
        import torch  # noqa: F401
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:  # pragma: no cover - GPU-only path
        raise RuntimeError(
            "Stack d'entraînement absente. Installer sur une machine GPU :\n"
            "  uv sync --extra train\n"
            f"(import manquant : {exc.name})") from exc

    tracker = tracker or Tracker()
    examples = clean(load_examples(Path(config.dataset_path)))
    dataset = split(examples)
    assert_no_leakage(dataset)
    run = tracker.start_run(config.name, config.model_dump())

    tokenizer = AutoTokenizer.from_pretrained(config.train.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        config.train.base_model,
        load_in_4bit=config.train.use_qlora,
        device_map="auto")
    lora = LoraConfig(
        r=config.lora.rank, lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=config.lora.target_modules, task_type="CAUSAL_LM")
    train_ds = Dataset.from_list([to_chat_format(ex) for ex in dataset.train])
    eval_ds = Dataset.from_list([to_chat_format(ex) for ex in dataset.validation])

    args = SFTConfig(
        output_dir=f"checkpoints/{config.name}",
        num_train_epochs=config.train.epochs,
        per_device_train_batch_size=config.train.batch_size,
        gradient_accumulation_steps=config.train.gradient_accumulation,
        learning_rate=config.train.learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        seed=config.train.seed,
        logging_steps=10,
    )
    trainer = SFTTrainer(model=model, args=args, peft_config=lora,
                         train_dataset=train_ds, eval_dataset=eval_ds,
                         processing_class=tokenizer)
    result = trainer.train()
    tracker.log_metric(run, "train_loss", int(result.global_step),
                       float(result.training_loss))
    for log in trainer.state.log_history:
        if "eval_loss" in log:
            tracker.log_metric(run, "val_loss", int(log.get("step", 0)),
                               float(log["eval_loss"]))
    adapter_dir = f"checkpoints/{config.name}/adapter"
    trainer.model.save_pretrained(adapter_dir)  # adapter only (<100MB), not the base
    tracker.finish(run, best_checkpoint=adapter_dir)
    return adapter_dir


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python -m lora_forge.train <config.yaml>")
        return 2
    adapter = train(load_config(Path(sys.argv[1])))
    print(f"Adapter sauvegardé : {adapter}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
