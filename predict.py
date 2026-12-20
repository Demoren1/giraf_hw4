import argparse
from functools import partial

from runtime import chat, predict
from score import extract_answer


LIMIT = 256
SYSTEM = (
    "Solve the math problem with short step-by-step calculations. "
    "Write one equation per line with a brief label. "
    "End with a separate line: #### followed by the final number only. "
    "No LaTeX, no units on the last line."
)
EXAMPLE = (
    "During a staff meeting, 50 doughnuts were served. If each of the 19 "
    "staff ate 2 doughnuts, how many doughnuts are left?"
)
SOLUTION = "Eaten = 19 * 2 = 38\nLeft = 50 - 38 = 12\n#### 12"


def prompt(tok, row, style="train"):
    if style == "equations":
        question = (
            row["question"] + "\n\nSolve step by step. Show only the necessary "
            "calculations, one per line, in plain text. Use short labels "
            "like 'Total = expression = result'. Do not number the steps. "
            "End with a separate line in the exact format '#### <number>'. "
            "Replace <number> with the final numerical answer."
        )
        return chat(
            tok,
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": question},
            ],
        )
    if style == "compact":
        question = (
            row["question"] + "\n\nGive only the calculations in at most "
            "5 short lines. No explanations or headings. "
            "On the last line write #### followed by the numerical answer."
        )
        return chat(
            tok,
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": question},
            ],
        )
    if style in ("train", "brief"):
        length = "Keep the solution under 60 words. " if style == "brief" else ""
        question = (
            row["question"] + "\n\nSolve step by step with short calculations. "
            f"{length}End your solution with a new line in the exact format "
            "'#### <number>'. Replace <number> with the numerical answer."
        )
        return chat(
            tok,
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": question},
            ],
        )
    return chat(
        tok,
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": EXAMPLE},
            {"role": "assistant", "content": SOLUTION},
            {"role": "user", "content": row["question"]},
        ],
    )


def parse(text):
    return {"text": text, "answer": extract_answer(text)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--engine", choices=["torch", "mlx"], default="torch")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--style",
        choices=["demo", "train", "compact", "equations", "brief"],
        default="brief",
    )
    args = parser.parse_args()
    predict(args, partial(prompt, style=args.style), parse, LIMIT)


if __name__ == "__main__":
    main()
