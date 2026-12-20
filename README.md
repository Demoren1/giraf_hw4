# ДЗ 4. DPO и GRPO на GSM8K

**Уденеев Александр Владимирович, М05-602**

[Отчёт](report.md) · [Сравнение вариантов](experiments.csv) · [Награда GRPO](reward_curve.png) · [Графики обучения](learning.png)

Скачать адаптеры можно из одного релиза по ссылкам [DPO](https://github.com/Demoren1/giraf_hw4/releases/download/v1.0/dpo.zip) и [GRPO](https://github.com/Demoren1/giraf_hw4/releases/download/v1.0/grpo.zip).

На 300 задачах dev с единой инструкцией база решила 103 задачи (34,33%), DPO — 127 (42,33%), GRPO — 132 (44,00%). На каждый метод пришлось 512 обучающих генераций. Подробнее о сравнении и выборе инструкции в [отчёте](report.md).

## Подготовка

Команды выполняются из корня работы в отдельном окружении Python 3.12. На Colab выберите ускоритель T4. Если меняли уже импортированные пакеты, перезапустите ядро.

```bash
python -m pip install -r requirements.txt
python download.py
```

Скрипт загружает только три файла из [репозитория курса](https://github.com/Dustin-RS/LLM_MIPT/tree/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks) и сверяет их с Git. Версия [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) зафиксирована в `runtime.py`. Путь к локальной копии можно задать переменной `QWEN_PATH`. Устройство выбирается между CUDA и MPS.

На T4 команды запускаются как написано ниже. Для ускорения генерации на Apple Silicon к командам `predict.py` можно добавить `--engine mlx --batch-size 64`. В обоих случаях веса и адаптер загружаются через Transformers и PEFT. Для MLX объединённые веса переносятся в память без дополнительной квантизации.

## Генерация с готовыми адаптерами

После подготовки окружения можно сразу воспроизвести файлы [базы](test_answers_base.jsonl), [DPO](test_answers_dpo.jsonl) и [GRPO](test_answers_grpo.jsonl). Все три файла получены через MLX с батчем 64. Из-за округления при вычислениях на разных устройствах отдельные ответы могут отличаться.

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
for name in dpo grpo
do
    curl -fL "https://github.com/Demoren1/giraf_hw4/releases/download/v1.0/$name.zip" -o "$name.zip"
    python -m zipfile -e "$name.zip" .
    python predict.py --adapter "adapters/$name" --input data/test_inputs.jsonl --output "test_answers_$name.jsonl"
done
```

## Базовая модель

Первые четыре команды воспроизводят подбор промпта на dev. Для основных замеров используется `--style brief` по умолчанию. В этом режиме просьба ограничить решение 60 словами добавляется к инструкции, использованной при обучении.

```bash
python predict.py --adapter none --style demo --input data/dev.jsonl --output results/dev_demo.jsonl
python predict.py --adapter none --style train --input data/dev.jsonl --output results/dev_train_base.jsonl
python predict.py --adapter none --style equations --input data/dev.jsonl --output results/dev_equations_base.jsonl
python predict.py --adapter none --style compact --input data/dev.jsonl --output results/dev_compact_base.jsonl
python predict.py --adapter none --input data/dev.jsonl --output results/dev_base.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

## Сбор пар и обучение

```bash
python collect.py --count 128 --group 4
python train.py dpo
python train.py dpo_beta
python train.py grpo
```

На Mac для сбора использовалась команда `python collect.py --count 128 --group 4 --batch-size 12 --engine mlx`. В `runs/samples.jsonl` остаются все решения, в `runs/pairs.jsonl` по одной паре для каждой подходящей задачи. Для повторного запуска с другим коэффициентом DPO используются те же пары. GRPO получает исходные задачи из train и генерирует решения заново. Число генераций сверяется по каждой задаче. Для продолжения между сессиями Colab сохраните каталоги `runs/`, `results/` и `adapters/`. При прерывании сбора пар повторите его с `--resume`.

## Оценка

```bash
for style in train equations compact
do
    for name in dpo dpo_beta grpo
    do
        python predict.py --adapter "adapters/$name" --style "$style" --input data/dev.jsonl --output "results/dev_${style}_$name.jsonl"
    done
done

for name in dpo dpo_beta grpo
do
    python predict.py --adapter "adapters/$name" --input data/dev.jsonl --output "results/dev_$name.jsonl"
    python score.py --pred "results/dev_$name.jsonl" --ref data/dev.jsonl --base results/dev_base.jsonl
done
python predict.py --adapter adapters/dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
python analyze.py
```

Все три модели получают один промпт из `predict.py`. Декодирование жадное, лимит 256 новых токенов. Аргумент `--adapter` принимает локальный путь, идентификатор на Hugging Face или `none`. Для продолжения прерванной генерации повторите ту же команду с `--resume`. Размер батча при генерации меняется через `--batch-size`. При нехватке памяти для GRPO можно указать `--micro-batch 1` без изменения бюджета.

Скрипт `analyze.py` формирует `experiments.csv`, `reward_curve.png`, `learning.png` и `results/metrics.json`. Точность дана долей. Средняя длина учитывает только текст после промпта до первого токена конца ответа. Время сбора пар приведено отдельно от времени оптимизации. Строки с префиксами `train_`, `equations_` и `compact_` показывают повторную оценку тех же весов с другими промптами. Для всех строк DPO использован один набор пар.

Чтобы пересчитать таблицу и графики по готовым предсказаниям, достаточно выполнить `python download.py` и `python analyze.py` после установки зависимостей. При наличии локальных журналов в `runs/` этот же скрипт заново сверяет состав задач и пересчитывает [статистику награды на обучении](results/train_audit.json).

## Сравнение движков на Mac

Для дополнительной оценки взяты 64 случайные задачи dev. Полные файлы в `results/dev_dpo.jsonl` и `results/dev_grpo.jsonl` получены через MLX. Команды ниже запускают Transformers с батчем 16 на той же базовой модели и тех же адаптерах. Числа сравниваются по идентификаторам с помощью `same_number` из `score.py`.

```bash
mkdir -p runs
python - <<'PY'
import random
from pathlib import Path

lines = Path("data/dev.jsonl").read_text().splitlines()
sample = random.Random(42).sample(lines, 64)
Path("runs/subset.jsonl").write_text("\n".join(sample) + "\n")
PY
for name in dpo grpo
do
    python predict.py --adapter "adapters/$name" --input runs/subset.jsonl --output "results/torch_$name.jsonl" --engine torch --batch-size 16
done
python analyze.py
```

Задачи взяты из [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT, в разбиении [ДЗ 4](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw04_dpo_grpo). Веса базовой модели, вопросы и собранные пары исключены из Git. Для оценки используется исходный `score.py` из материалов курса.
