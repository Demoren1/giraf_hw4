import threading
import time
from pathlib import Path

from runtime import BASE, DEVICE, REVISION, save_json, torch

from peft import LoraConfig


ATTENTION = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
]
MLP = ["gate_proj", "up_proj", "down_proj"]


def lora(rank=8, all_layers=True, dora=False):
    return LoraConfig(
        task_type="CAUSAL_LM",
        r=rank,
        lora_alpha=2 * rank,
        target_modules=ATTENTION + (MLP if all_layers else []),
        lora_dropout=0.0,
        bias="none",
        use_dora=dora,
    )


def save_adapter(model, name):
    path = Path("adapters") / name
    config = model.peft_config["default"]
    config.base_model_name_or_path = BASE
    config.revision = REVISION
    model.save_pretrained(path, save_embedding_layers=False)
    write_card(path)


def write_card(path):
    body = (
        f"---\nbase_model: {BASE}\nlibrary_name: peft\n"
        "pipeline_tag: text-generation\ntags: [lora, transformers]\n---\n\n"
        f"# Qwen3.5-0.8B · {path.name}\n\n"
        "Решение текстовых задач с числовым ответом. "
        f"Адаптер для [базовой модели](https://huggingface.co/{BASE}/tree/{REVISION}). "
        "Промпт и настройки жадной генерации находятся в `predict.py`.\n"
    )
    (path / "README.md").write_text(body, encoding="utf-8")


class Resources:
    def __init__(self):
        self.peak = 0
        self.stop = threading.Event()

    def sample(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, torch.mps.current_allocated_memory())
            self.stop.wait(0.02)

    def __enter__(self):
        if DEVICE == "mps":
            torch.mps.synchronize()
            self.thread = threading.Thread(target=self.sample, daemon=True)
            self.thread.start()
        else:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if DEVICE == "mps":
            torch.mps.synchronize()
            self.stop.set()
            self.thread.join()
        else:
            torch.cuda.synchronize()
            self.peak = torch.cuda.max_memory_allocated()
        self.minutes = (time.perf_counter() - self.start) / 60

    def record(self, name, model, **kwargs):
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        values = {
            "name": name,
            "device": DEVICE,
            "trainable_params": params,
            "train_minutes": self.minutes,
            "peak_memory_gb": self.peak / 1e9,
            **kwargs,
        }
        save_json(f"results/{name}/stats.json", values)
        print(
            f"{name}: {params:,} params, {self.minutes:.2f} min, "
            f"{self.peak / 1e9:.2f} GB",
            flush=True,
        )
