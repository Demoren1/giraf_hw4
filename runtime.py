import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTORCH_NO_CUDA_MEMORY_CACHING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


BASE = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
SOURCE = os.environ.get("QWEN_PATH", BASE)
DEVICE = "cuda" if torch.cuda.is_available() else "mps"
SEED = 42


def read_rows(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def save_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=file)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def tokenizer():
    return AutoTokenizer.from_pretrained(SOURCE, revision=REVISION, padding_side="left")


def base_model(training=False, **kwargs):
    if DEVICE == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Нужен CUDA или Apple Metal")
    dtype = torch.float16
    if training and DEVICE == "mps":
        from mps_ops import enable

        enable()
    if training:
        dtype = torch.bfloat16 if DEVICE == "mps" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        SOURCE, revision=REVISION, dtype=dtype, **kwargs
    )
    if "device_map" not in kwargs:
        model.to(DEVICE)
    return model


def inference(adapter):
    model = base_model()
    if adapter != "none":
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()


def chat(tok, messages):
    return tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.inference_mode()
def generate(model, tok, texts, limit, samples=1):
    inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(
        DEVICE
    )
    sampling = {}
    if samples > 1:
        sampling = dict(temperature=0.85, top_p=0.95, top_k=0)
    config = GenerationConfig(
        max_new_tokens=limit,
        do_sample=samples > 1,
        num_return_sequences=samples,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        **sampling,
    )
    output = model.generate(**inputs, generation_config=config)
    ids = output[:, inputs.input_ids.shape[1] :].tolist()
    results = []
    for row in ids:
        if tok.eos_token_id in row:
            row = row[: row.index(tok.eos_token_id)]
        results.append((tok.decode(row, skip_special_tokens=True), len(row)))
    return results


def predict(args, prompt, parse, limit):
    if args.batch_size < 1:
        raise ValueError("Размер батча должен быть положительным")
    rows = read_rows(args.input)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Повтор id во входном файле")
    tok = tokenizer()
    batches = [(r["id"], prompt(tok, r)) for r in rows]
    batches.sort(key=lambda pair: len(pair[1]))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".jsonl.part")
    done = {}
    if args.resume and part.exists():
        done = {r["id"]: r for r in read_rows(part)}
    model = inference(args.adapter)
    decode = generate
    if args.engine == "mlx":
        from apple import convert, generate_apple

        model = convert(model)
        torch.mps.empty_cache()
        decode = generate_apple
    todo = [pair for pair in batches if pair[0] not in done]
    start = time.perf_counter()
    with part.open("a" if args.resume else "w", encoding="utf-8") as file:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i : i + args.batch_size]
            results = decode(model, tok, [p for _, p in batch], limit)
            for (key, _), (text, length) in zip(batch, results, strict=True):
                item = {"id": key, "text": text, "tokens": length}
                done[key] = item
                print(json.dumps(item, ensure_ascii=False), file=file)
            file.flush()
            seconds = time.perf_counter() - start
            print(f"{len(done)}/{len(rows)}   {seconds:.1f} s", flush=True)
    ordered = [done[r["id"]] for r in rows]
    answers = [{"id": r["id"], **parse(r["text"])} for r in ordered]
    save_rows(path, answers)
    save_rows(Path("runs") / (path.stem + "_raw.jsonl"), ordered)
    if path.stem.startswith("dev_"):
        name = path.stem.removeprefix("dev_")
        save_rows(
            f"results/{name}/lengths.jsonl",
            ({"id": r["id"], "tokens": r["tokens"]} for r in ordered),
        )
    part.unlink()
