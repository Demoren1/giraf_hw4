import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from score import (
    ANSWER_RE,
    compare,
    extract_answer,
    is_correct,
    read_jsonl,
    same_number,
    score,
)


NAMES = ["base", "dpo", "dpo_beta", "grpo"]
FIELDS = [
    "name",
    "method",
    "generations",
    "train_minutes",
    "dev_accuracy",
    "mean_answer_tokens",
]
COLORS = ["#8397a7", "#31598d", "#9274a5", "#008780"]


def read(path):
    rows, bad = read_jsonl(path)
    if bad:
        raise ValueError(f"Испорченные строки в {path}")
    return rows


def format_flags(text):
    stripped = text.strip()
    match = ANSWER_RE.search(stripped)
    prefix = stripped[: match.start()] if match else ""
    return {
        "with_answer": match is not None,
        "starts_with_answer": match is not None and match.start() == 0,
        "only_answer": ANSWER_RE.fullmatch(stripped) is not None,
        "no_equation": match is not None and not re.search(r"\d\s*[-+*/=×÷]", prefix),
        "multiple_markers": text.count("####") > 1,
    }


def audit_groups(rows):
    correct = Counter()
    sizes = Counter()
    flags = Counter()
    for row in rows:
        key, text = row["id"], row["text"]
        sizes[key] += 1
        correct[key] += int(row["reward"])
        indicators = format_flags(text)
        flags.update({k: int(v) for k, v in indicators.items()})
        flags["rewarded_only_answer"] += indicators["only_answer"] and int(
            row["reward"]
        )
        flags["rewarded_multiple"] += indicators["multiple_markers"] and int(
            row["reward"]
        )
    counts = Counter(correct.values())
    return {
        "tasks": len(sizes),
        "generations": sum(sizes.values()),
        "correct": sum(correct.values()),
        "tasks_by_correct_count": dict(sorted(counts.items())),
        "mixed_groups": sum(0 < correct[k] < n for k, n in sizes.items()),
        **flags,
    }


def audit_training():
    path = Path("results/train_audit.json")
    sources = ["runs/samples.jsonl", "runs/pairs.jsonl", "runs/grpo/rollouts.jsonl"]
    if not all(Path(p).is_file() for p in sources):
        return
    samples, pairs, rollouts = map(read, sources)
    collection = [
        {
            "id": sample["id"],
            "text": r["text"],
            "reward": is_correct(r["text"], sample["answer"]),
        }
        for sample in samples
        for r in sample["outputs"]
    ]
    if Counter(r["id"] for r in collection) != Counter(r["id"] for r in rollouts):
        raise ValueError("Разные задания или размеры групп в DPO и GRPO")
    summary = {
        "dpo": audit_groups(collection),
        "grpo": audit_groups(rollouts),
        "pairs": len(pairs),
        "rejected_missing": sum(extract_answer(p["rejected"]) is None for p in pairs),
    }
    path.write_text(json.dumps(summary, indent=2) + "\n")


def inspect_answers(path, refs):
    answers = read(path)
    if len(answers) != len(refs) or {a["id"] for a in answers} != {
        r["id"] for r in refs
    }:
        raise ValueError(f"Неполный набор id в {path}")
    counts = Counter()
    for row in answers:
        text = row["text"]
        value = extract_answer(text)
        if value != row["answer"]:
            raise ValueError(f"{path}: {row['id']}")
        counts.update({k: int(v) for k, v in format_flags(text).items()})
        counts["n"] += 1
    return answers, dict(counts)


def paired_results(refs):
    models = {name: score(read(f"results/dev_{name}.jsonl"), refs) for name in NAMES}
    return {
        "grpo_vs_dpo": compare(models["grpo"], models["dpo"]),
        "dpo_beta_vs_dpo": compare(models["dpo_beta"], models["dpo"]),
    }


def compare_engines():
    summary = {}
    for name in ("dpo", "grpo"):
        path = Path(f"results/torch_{name}.jsonl")
        if not path.exists():
            continue
        torch_rows = read(path)
        main = {r["id"]: r for r in read(f"results/dev_{name}.jsonl")}
        summary[name] = {
            "n": len(torch_rows),
            "same_text": sum(r["text"] == main[r["id"]]["text"] for r in torch_rows),
            "same_number": sum(
                same_number(r["answer"], main[r["id"]]["answer"]) for r in torch_rows
            ),
        }
    return summary


def metrics(name, refs, base):
    path = Path(f"results/dev_{name}.jsonl")
    answers, flags = inspect_answers(path, refs)
    result = score(answers, refs)
    raw = read(f"results/{name}/lengths.jsonl")
    if [r["id"] for r in raw] != [r["id"] for r in answers]:
        raise ValueError("Исходные генерации расходятся с dev-файлом")
    stats = {"train_minutes": 0, "generations": 0}
    run = re.sub(r"^(?:train|equations|compact)_", "", name)
    if run not in ("base", "demo"):
        stats = json.loads(Path(f"results/{run}/stats.json").read_text())
    row = {
        **stats,
        "name": name,
        "method": "base" if name == "demo" else run.split("_")[0],
        "dev_accuracy": result["accuracy"],
        "mean_answer_tokens": mean(r["tokens"] for r in raw),
        "correct": sum(result["correct"].values()),
        "dev_format": flags,
        "comparison": compare(result, base),
    }
    if name in ("base", "dpo", "grpo"):
        _, row["test_format"] = inspect_answers(
            f"test_answers_{name}.jsonl", read("data/test_inputs.jsonl")
        )
    return row


def plot_reward():
    groups = defaultdict(list)
    for row in read("results/grpo/rewards.jsonl"):
        groups[row["step"]].append(row["reward"])
    steps = sorted(groups)
    rewards = [mean(groups[step]) for step in steps]
    smoothed = [mean(rewards[max(0, i - 4) : i + 1]) for i in range(len(steps))]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.plot(steps, rewards, color="#93b3cb", lw=1.3, marker="o", ms=3, label="За шаг")
    ax.plot(steps, smoothed, color="#007369", lw=2.2, label="За последние 5 шагов")
    ax.set(
        title="GRPO  ·  доля верных решений при обучении",
        xlabel="Шаг оптимизатора",
        ylabel="Средняя награда",
        ylim=(-0.03, 1.04),
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e2e8ef")
    fig.savefig("reward_curve.png", dpi=180)
    plt.close(fig)
    return [{"step": k, "n": len(groups[k]), "reward": mean(groups[k])} for k in steps]


def plot_loss(rows):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for i, name in enumerate(NAMES[1:], 1):
        history = [h for h in read(f"results/{name}/history.jsonl") if "loss" in h]
        ax = axes[1 if name == "grpo" else 0]
        ax.plot(
            [h["step"] for h in history],
            [h["loss"] for h in history],
            lw=1.6,
            color=COLORS[i],
            label=name,
        )
    for ax, title in zip(axes[:2], ["DPO", "GRPO"]):
        ax.set(title=title, xlabel="Шаг оптимизатора", ylabel="Train loss")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    axes[0].legend(frameon=False, fontsize=9)
    bars = axes[2]
    values = [r["dev_accuracy"] * 100 for r in rows]
    rects = bars.bar(NAMES, values, color=COLORS, width=0.68)
    bars.set(
        title="Точность на dev", ylabel="Recall@1, %", ylim=(0, max(values) * 1.18)
    )
    bars.bar_label(rects, fmt="%.2f", padding=3, fontsize=9)
    bars.tick_params(axis="x", labelsize=9)
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e2e8ef")
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig("learning.png", dpi=175)
    plt.close(fig)


def main():
    refs = read("data/dev.jsonl")
    base = score(read("results/dev_base.jsonl"), refs)
    rows = [metrics(name, refs, base) for name in NAMES]
    pilots = [metrics("demo", refs, base)]
    for style in ("train", "equations", "compact"):
        reference = score(read(f"results/dev_{style}_base.jsonl"), refs)
        pilots.extend(metrics(f"{style}_{name}", refs, reference) for name in NAMES)
    audit_training()
    curve = plot_reward()
    if {r["generations"] for r in rows[1:]} != {sum(s["n"] for s in curve)}:
        raise ValueError("Бюджеты генерации не совпадают")
    with open("experiments.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in [*pilots, *rows]:
            writer.writerow(
                {
                    key: f"{row[key]:.2f}" if isinstance(row[key], float) else row[key]
                    for key in FIELDS
                }
            )
            print(f"{row['name']}  {row['dev_accuracy']:.2%}  {row['dev_format']}")
    collection = json.loads(Path("results/collection.json").read_text())
    summary = {
        "runs": [*pilots, *rows],
        "collection": collection,
        "reward": curve,
        "paired": paired_results(refs),
        "torch_vs_saved": compare_engines(),
    }
    Path("results/metrics.json").write_text(json.dumps(summary, indent=2))
    plot_loss(rows)


if __name__ == "__main__":
    main()
