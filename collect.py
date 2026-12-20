import argparse
import random
import time
from pathlib import Path

from predict import LIMIT, prompt
from runtime import (
    SEED,
    generate,
    inference,
    read_rows,
    save_json,
    save_rows,
    tokenizer,
)
from score import is_correct
from transformers import set_seed


def subset(count):
    if not 2 <= count <= 1000 or count % 2:
        raise ValueError("Нужно чётное число задач от 2 до 1000")
    rows = read_rows("data/train.jsonl")
    pool = [row for row in rows if row["id"] != "tr_0164"]
    return random.Random(SEED).sample(pool, count)


def make_pairs(samples):
    pairs = []
    for sample in samples:
        chosen = []
        rejected = []
        for output in sample["outputs"]:
            text = output["text"]
            if is_correct(text, sample["answer"]):
                if text.partition("####")[0].strip():
                    chosen.append(text)
            elif text.strip():
                rejected.append(text)
        if chosen and rejected:
            pairs.append(
                {
                    "id": sample["id"],
                    "prompt": sample["prompt"],
                    "chosen": chosen[0],
                    "rejected": rejected[0],
                }
            )
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--group", type=int, choices=[2, 4], default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--engine", choices=["torch", "mlx"], default="torch")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Размер батча должен быть положительным")
    rows = subset(args.count)
    tok = tokenizer()
    model = inference("none")
    if args.engine == "mlx":
        from apple import convert, generate_apple

        model = convert(model)
    path = Path("runs/samples.jsonl")
    samples = read_rows(path) if args.resume and path.exists() else []
    for row, sample in zip(rows, samples):
        if (
            sample["id"] != row["id"]
            or len(sample["outputs"]) != args.group
            or sample["prompt"] != prompt(tok, row)
        ):
            raise ValueError("Параметры сбора изменились")
    if len(samples) > len(rows):
        raise ValueError("Сохранено больше вопросов, чем запрошено")
    for start in range(len(samples), len(rows), args.batch_size):
        set_seed(SEED + start)
        batch = rows[start : start + args.batch_size]
        prompts = [prompt(tok, r) for r in batch]
        t0 = time.perf_counter()
        if args.engine == "mlx":
            answers = generate_apple(
                model, tok, prompts, LIMIT, samples=args.group, seed=SEED + start
            )
        else:
            answers = generate(model, tok, prompts, LIMIT, samples=args.group)
        elapsed = time.perf_counter() - t0
        for i, row in enumerate(batch):
            outputs = answers[i * args.group : (i + 1) * args.group]
            samples.append(
                {
                    "id": row["id"],
                    "prompt": prompts[i],
                    "answer": row["answer"],
                    "seconds": elapsed / len(batch),
                    "outputs": [{"text": t, "tokens": n} for t, n in outputs],
                }
            )
        save_rows(path.with_suffix(".part"), samples)
        path.with_suffix(".part").replace(path)
        print(
            f"{len(samples)}/{len(rows)}, pairs={len(make_pairs(samples))}", flush=True
        )
    pairs = make_pairs(samples)
    if not pairs:
        raise ValueError("В выборке нет пригодных пар")
    save_rows("runs/pairs.jsonl", pairs)
    save_json(
        "results/collection.json",
        {
            "tasks": len(samples),
            "engine": args.engine,
            "batch_size": args.batch_size,
            "group": args.group,
            "pairs": len(pairs),
            "generations": sum(len(r["outputs"]) for r in samples),
            "minutes": sum(r["seconds"] for r in samples) / 60,
        },
    )


if __name__ == "__main__":
    main()
