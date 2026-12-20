import argparse
import json
from collections import Counter
from pathlib import Path

from collect import subset
from predict import LIMIT, prompt
from runtime import DEVICE, SEED, base_model, read_rows, save_rows, tokenizer
from score import is_correct
from training import Resources, lora, save_adapter

from datasets import Dataset
from transformers import set_seed
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer


def settings(name, micro_batch, batch):
    if micro_batch < 1 or batch % micro_batch:
        raise ValueError(f"Микробатч должен делить {batch}")
    return dict(
        output_dir=f"runs/{name}",
        seed=SEED,
        data_seed=SEED,
        per_device_train_batch_size=micro_batch,
        gradient_accumulation_steps=batch // micro_batch,
        activation_checkpointing=False,
        fp16=DEVICE == "cuda",
        bf16=False,
        optim="adamw_torch",
        warmup_steps=1,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        logging_steps=1,
        report_to="none",
        dataloader_pin_memory=DEVICE == "cuda",
        save_strategy="no",
        disable_tqdm=True,
    )


def dpo(model, tok, args, pairs, beta):
    config = DPOConfig(
        **settings(args.run, args.micro_batch or 1, 4),
        learning_rate=1e-5,
        beta=beta,
        max_length=None,
        num_train_epochs=1,
        loss_type=["sigmoid"],
    )
    data = Dataset.from_list(
        [{key: pair[key] for key in ("prompt", "chosen", "rejected")} for pair in pairs]
    )
    return DPOTrainer(
        model=model,
        args=config,
        processing_class=tok,
        train_dataset=data,
        peft_config=lora(),
    )


def grpo(model, tok, args, rows, group, rollouts):
    def reward(completions, answer, task_id, trainer_state, **kwargs):
        rewards = []
        for key, text, gold in zip(task_id, completions, answer, strict=True):
            value = float(is_correct(text, gold))
            rewards.append(value)
            rollouts.append(
                {
                    "step": trainer_state.global_step + 1,
                    "id": key,
                    "text": text,
                    "reward": value,
                }
            )
        save_rows("runs/grpo/rollouts.jsonl", rollouts)
        return rewards

    batch = 2 * group
    config = GRPOConfig(
        **settings(args.run, args.micro_batch or 2, batch),
        learning_rate=5e-6,
        num_generations=group,
        max_steps=len(rows) // 2,
        generation_batch_size=batch,
        max_completion_length=LIMIT,
        top_k=0,
        top_p=0.95,
        temperature=0.85,
        beta=0.0,
        loss_type="grpo",
        scale_rewards="group",
        num_iterations=1,
        use_vllm=False,
        generation_kwargs={"eos_token_id": tok.eos_token_id},
    )
    data = Dataset.from_list(
        [
            {"task_id": r["id"], "prompt": prompt(tok, r), "answer": r["answer"]}
            for r in rows
        ]
    )
    return GRPOTrainer(
        model=model,
        args=config,
        processing_class=tok,
        train_dataset=data,
        peft_config=lora(),
        reward_funcs=reward,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["dpo", "dpo_beta", "grpo"])
    parser.add_argument("--micro-batch", type=int)
    args = parser.parse_args()
    budget = json.loads(Path("results/collection.json").read_text())
    rows = subset(budget["tasks"])
    group = budget["group"]
    expected = Counter({r["id"]: group for r in rows})
    sampled = Counter()
    for sample in read_rows("runs/samples.jsonl"):
        sampled[sample["id"]] += len(sample["outputs"])
    if sampled != expected or sum(sampled.values()) != budget["generations"]:
        raise ValueError("Состав задач или бюджет изменился, повторите сбор пар")
    pairs = read_rows("runs/pairs.jsonl")
    rollouts = []
    set_seed(SEED)
    tok = tokenizer()
    model = base_model(training=True)
    name = args.run
    if name == "grpo":
        trainer = grpo(model, tok, args, rows, group, rollouts)
    else:
        beta = 0.30 if name == "dpo_beta" else 0.10
        trainer = dpo(model, tok, args, pairs, beta)
    with Resources() as usage:
        trainer.train()
    if name == "grpo" and Counter(r["id"] for r in rollouts) != expected:
        raise RuntimeError("Число решений по задачам отличается от DPO")
    if name == "grpo":
        save_rows(
            "results/grpo/rewards.jsonl",
            ({"step": r["step"], "reward": r["reward"]} for r in rollouts),
        )
    save_adapter(trainer.model, name)
    save_rows(f"results/{name}/history.jsonl", trainer.state.log_history)
    usage.record(
        name,
        trainer.model,
        generations=len(rollouts) or sum(sampled.values()),
        steps=trainer.state.global_step,
        beta=trainer.args.beta,
        lr=trainer.args.learning_rate,
        group=group,
        tasks=len(rows),
    )


if __name__ == "__main__":
    main()
