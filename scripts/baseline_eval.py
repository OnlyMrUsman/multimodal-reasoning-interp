import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


# Config — knobs you might tune

MODEL_ID = "Qwen/Qwen3.5-4B"
DATASET_ID = "AI4Math/MathVista"
SPLIT = "testmini"
N_PROBLEMS = 50            # Start small. Bump to 200 once pipeline is verified.
MAX_NEW_TOKENS = 1024      # Reasoning needs room. Below this, model gets cut off.
RESULTS_DIR = Path(__file__).parent.parent / "data" / "eval_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)



# Answer extraction + grading

def extract_boxed_answer(text: str) -> str | None:
    """Pull the last \\boxed{...} content from the response. Returns None if absent."""
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    return matches[-1].strip() if matches else None


def normalize(s: str) -> str:
    """Lowercase, strip, drop trailing periods/commas — for fuzzy text matching."""
    return s.strip().lower().rstrip(".,").strip()


def grade(predicted: str | None, gold: str, answer_type: str, precision: int | None) -> bool:
    """Return True if the model's answer matches the gold answer."""
    if predicted is None:
        return False
    if answer_type == "integer":
        try:
            return int(float(predicted.replace(",", ""))) == int(float(gold))
        except ValueError:
            return False
    if answer_type == "float":
        try:
            tol = 10 ** (-int(precision)) if precision else 1e-2
            return abs(float(predicted) - float(gold)) < tol * 1.5
        except ValueError:
            return False
    # answer_type == "text" (covers multi-choice text answers like "145°")
    return normalize(predicted) == normalize(gold)




def build_prompt(problem: dict) -> str:
    """Construct the text prompt asked of the model."""
    q = problem["question"]
    choices = problem.get("choices")
    if choices:
        choices_str = "\n".join(f"- {c}" for c in choices)
        return (
            f"{q}\n\nChoices:\n{choices_str}\n\n"
            "Think step by step, then put your final answer (the exact choice text) "
            "inside \\boxed{}."
        )
    return (
        f"{q}\n\nThink step by step, then put your final numerical answer "
        "inside \\boxed{}."
    )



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
ds = load_dataset(DATASET_ID, split=SPLIT)
ds = ds.select(range(N_PROBLEMS))
print(f"Evaluating on {len(ds)} problems\n")



# Eval loop

results = []
correct = 0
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
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=processor.tokenizer.eos_token_id,
        )
    new_tokens = out_ids[0][inputs["input_ids"].shape[1]:]
    response = processor.decode(new_tokens, skip_special_tokens=True)

    predicted = extract_boxed_answer(response)
    is_correct = grade(predicted, problem["answer"], problem["answer_type"],
                       problem.get("precision"))
    correct += int(is_correct)

    results.append({
        "pid": problem["pid"],
        "question_type": problem["question_type"],
        "answer_type": problem["answer_type"],
        "gold": problem["answer"],
        "predicted": predicted,
        "correct": is_correct,
        "response": response,
    })

    if (i + 1) % 10 == 0:
        elapsed = time.time() - t_start
        running_acc = correct / (i + 1)
        print(f"  [{i+1}/{len(ds)}] running acc={running_acc:.1%}  "
              f"elapsed={elapsed/60:.1f}min")


total_time = time.time() - t_start
acc_overall = correct / len(ds)

by_qtype = {}
by_atype = {}
for r in results:
    by_qtype.setdefault(r["question_type"], []).append(r["correct"])
    by_atype.setdefault(r["answer_type"], []).append(r["correct"])

summary = {
    "model": MODEL_ID,
    "split": SPLIT,
    "n_problems": len(ds),
    "max_new_tokens": MAX_NEW_TOKENS,
    "decoding": "greedy",
    "total_time_min": total_time / 60,
    "accuracy_overall": acc_overall,
    "accuracy_by_question_type": {k: sum(v)/len(v) for k, v in by_qtype.items()},
    "accuracy_by_answer_type": {k: sum(v)/len(v) for k, v in by_atype.items()},
}

out_path = RESULTS_DIR / f"baseline_n{len(ds)}.json"
with open(out_path, "w") as f:
    json.dump({"summary": summary, "results": results}, f, indent=2)

print("\n" + "=" * 60)
print("BASELINE RESULTS")
print("=" * 60)
print(json.dumps(summary, indent=2))
print(f"\nFull predictions saved to: {out_path}")
