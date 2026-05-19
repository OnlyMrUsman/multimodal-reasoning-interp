"""
Day 6: Patched baseline evaluation.
Fixes vs v1:
  - MAX_NEW_TOKENS bumped 1024 -> 2048 (reasoning needs more room)
  - Fallback extraction when \\boxed{} missing
  - Robust grading: strips units, degree symbols, commas
"""

import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

# Config
MODEL_ID = "Qwen/Qwen3.5-4B"
DATASET_ID = "AI4Math/MathVista"
SPLIT = "testmini"
N_PROBLEMS = 50
MAX_NEW_TOKENS = 2048          # BUMPED from 1024
RESULTS_DIR = Path(__file__).parent.parent / "data" / "eval_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_NAME = f"baseline_n{N_PROBLEMS}_v2.json"


# Multi-strategy answer extraction
NUMBER_PATTERN = re.compile(r"-?\d+\.?\d*(?:[eE][+-]?\d+)?")

def extract_answer(text: str, problem: dict) -> tuple[str | None, str]:
    """Return (extracted, strategy_used). strategy is useful for diagnostics."""
    # Strategy 1: \boxed{...} (gold standard)
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if matches:
        return matches[-1].strip(), "boxed"

    # Look at the response tail (where final answers usually live)
    tail = text[-600:]

    # Strategy 2: Multi-choice — find choice text in the tail
    choices = problem.get("choices")
    if choices:
        for choice in choices:
            if choice.lower() in tail.lower():
                return choice, "choice_match"

    # Strategy 3: Numeric — find last number in the tail
    if problem.get("answer_type") in ("integer", "float"):
        numbers = NUMBER_PATTERN.findall(tail)
        if numbers:
            return numbers[-1], "last_number"

    return None, "none"


# Robust grading
def strip_noise(s: str) -> str:
    """Remove units, symbols, whitespace that don't affect the answer's meaning."""
    s = s.strip().lower()
    s = s.replace(",", "")
    s = re.sub(r"\\(text|mathrm|mbox)\{[^}]*\}", "", s)  # strip LaTeX units
    s = re.sub(r"[°%$]", "", s)                          # strip symbols
    s = re.sub(r"\s+", " ", s).strip()
    return s


def grade(predicted: str | None, gold: str, answer_type: str, precision: int | None) -> bool:
    if predicted is None:
        return False
    p = strip_noise(predicted)
    g = strip_noise(gold)

    if answer_type == "integer":
        try:
            return int(float(p)) == int(float(g))
        except ValueError:
            return p == g
    if answer_type == "float":
        try:
            tol = 10 ** (-int(precision)) if precision else 1e-2
            return abs(float(p) - float(g)) < tol * 1.5
        except ValueError:
            return p == g
    # text type — fuzzy: equal, or contained either way (covers "145" vs "145°" etc.)
    return p == g or g in p or p in g


# Prompt
def build_prompt(problem: dict) -> str:
    q = problem["question"]
    choices = problem.get("choices")
    if choices:
        choices_str = "\n".join(f"- {c}" for c in choices)
        return (
            f"{q}\n\nChoices:\n{choices_str}\n\n"
            "Think step by step, then put your final answer (the exact choice text) "
            "inside \\boxed{}. Keep your reasoning concise."
        )
    return (
        f"{q}\n\nThink step by step, then put your final numerical answer "
        "inside \\boxed{}. Keep your reasoning concise."
    )


# Load model
print(f"Loading {MODEL_ID} in 4-bit ...")
quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID, quantization_config=quant, device_map="auto", dtype=torch.bfloat16,
)
model.eval()
print(f"VRAM after model load: {torch.cuda.memory_allocated()/1e9:.2f} GB")


# Load dataset
print(f"\nLoading {DATASET_ID} [{SPLIT}] ...")
ds = load_dataset(DATASET_ID, split=SPLIT).select(range(N_PROBLEMS))
print(f"Evaluating on {len(ds)} problems with MAX_NEW_TOKENS={MAX_NEW_TOKENS}\n")


# Eval loop
results = []
correct = 0
strategy_counts = {"boxed": 0, "choice_match": 0, "last_number": 0, "none": 0}
t_start = time.time()

for i, problem in enumerate(tqdm(ds, desc="Evaluating")):
    prompt_text = build_prompt(problem)
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": problem["decoded_image"]},
            {"type": "text", "text": prompt_text},
        ],
    }]

    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        out_ids = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False, pad_token_id=processor.tokenizer.eos_token_id,
        )
    new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
    response = processor.decode(new_tokens, skip_special_tokens=True)

    predicted, strategy = extract_answer(response, problem)
    strategy_counts[strategy] += 1
    is_correct = grade(predicted, problem["answer"], problem["answer_type"],
                       problem.get("precision"))
    correct += int(is_correct)

    results.append({
        "pid": problem["pid"],
        "question_type": problem["question_type"],
        "answer_type": problem["answer_type"],
        "gold": problem["answer"],
        "predicted": predicted,
        "extraction_strategy": strategy,
        "correct": is_correct,
        "response_length_chars": len(response),
        "response": response,
    })

    if (i + 1) % 10 == 0:
        print(f"  [{i+1}/{len(ds)}] running acc={correct/(i+1):.1%}  "
              f"elapsed={(time.time()-t_start)/60:.1f}min")


by_qtype, by_atype = {}, {}
for r in results:
    by_qtype.setdefault(r["question_type"], []).append(r["correct"])
    by_atype.setdefault(r["answer_type"], []).append(r["correct"])

summary = {
    "model": MODEL_ID, "split": SPLIT, "n_problems": len(ds),
    "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
    "total_time_min": (time.time() - t_start) / 60,
    "accuracy_overall": correct / len(ds),
    "accuracy_by_question_type": {k: sum(v)/len(v) for k, v in by_qtype.items()},
    "accuracy_by_answer_type": {k: sum(v)/len(v) for k, v in by_atype.items()},
    "extraction_strategies": strategy_counts,
}

with open(RESULTS_DIR / OUT_NAME, "w") as f:
    json.dump({"summary": summary, "results": results}, f, indent=2)

print("\n" + "=" * 60)
print("BASELINE V2 RESULTS")
print("=" * 60)
print(json.dumps(summary, indent=2))
print(f"\nSaved: {RESULTS_DIR / OUT_NAME}")