import hashlib
from pathlib import Path
from urllib.request import urlopen


REVISION = "1347d27bbeef34551cee8e9ac4983541487af2f4"
URL = (
    "https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/"
    f"{REVISION}/homeworks/hw04_dpo_grpo/data"
)
FILES = {
    "dev.jsonl": "cb019d7fd7731246bf174e3dc141384a1a986778",
    "test_inputs.jsonl": "ec450b77a08d5de2c5ccada0d63f509f5bce365e",
    "train.jsonl": "ebfa6ae6cf91ff4098556745fe70a309c72c1f51",
}


def blob_id(data):
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def main():
    directory = Path("data")
    directory.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        path = directory / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(f"{URL}/{name}", timeout=120) as response:
                data = response.read()
        if blob_id(data) != digest:
            raise ValueError(f"Файл {path} отличается от версии курса")
        if not path.exists():
            path.write_bytes(data)
        print(path, len(data.splitlines()))


if __name__ == "__main__":
    main()
