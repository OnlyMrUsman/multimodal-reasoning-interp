import gc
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
N_PROBLEMS = 200
MAX_NEW_TOKENS = 2048
RESULTS_DIR = Path(__file__).parent.parent / "data" / "eval_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = RESULTS_DIR / f"baseline_n{N_PROBLEMS}_v3_checkpoint.json"
FINAL_PATH = RESULTS_DIR / f"baseline_n{N_PROBLEMS}_v3.json"


# Answer extraction + grading (same as v2)
NUMBER_PATTERN = re.compile(r"-?\d+\.?\d*(?:[eE][+-]?\d+)?")

def extract_answer(text, problem):
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if matches:
        return matches[-1].strip(), "boxed"
    tail = text[-600:]
    choices = problem.get("choices")
    if choices:
        for choice in choices:
            if choice.lower() in tail.lower():
                return choice, "choice_match"
    if problem.get("answer_type") in ("integer", "float"):
        numbers = NUMBER_PATTERN.findall(tail)
        if numbers:
            return numbers[-1], "last_number"
    return None, "none"


def strip_noise(s):
    s = s.strip().lower().replace(",", "")
    s = re.sub(r"\\(text|mathrm|mbox)\{[^}]*\}", "", s)
    s = re.sub(r"[°%$]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def grade(predicted, gold, answer_type, precision):
    if predicted is None:
        return False
    p, g = strip_noise(predicted), strip_noise(gold)
    if answer_type == "integer":
        try: return int(float(p)) == int(float(g))
        except ValueError: return p == g
    if answer_type == "float":
        try:
            tol = 10 ** (-int(precision)) if precision else 1e-2
            return abs(float(p) - float(g)) < tol * 1.5
        except ValueError: return p == g
    return p == g or g in p or p in g


def build_prompt(problem):
    q = problem["question"]
    choices = problem.get("choices")
    if choices:
        choices_str = "\n".join(f"- {c}" for c in choices)
        return (f"{q}\n\nChoices:\n{choices_str}\n\n"
                "Think step by step, then put your final answer (the exact choice "
                "text) inside \\boxed{}. Keep your reasoning concise.")
    return (f"{q}\n\nThink step by step, then put your final numerical answer "
            "inside \\boxed{}. Keep your reasoning concise.")


# Resume from checkpoint
results = []
done_pids = set()
if CHECKPOINT_PATH.exists():
    with open(CHECKPOINT_PATH) as f:
        results = json.load(f)
    done_pids = {r["pid"] for r in results}
    print(f"Resuming: {len(done_pids)} problems already complete.")
else:
    print("Starting fresh.")


# Load model
print(f"\nLoading {MODEL_ID} in 4-bit ...")
quant = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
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


# Eval loop with cleanup + checkpointing
t_start = time.time()
remaining = [i for i, p in enumerate(ds) if p["pid"] not in done_pids]
print(f"Problems remaining: {len(remaining)} of {len(ds)}\n")

for loop_idx, ds_idx in enumerate(tqdm(remaining, desc="Evaluating")):
    problem = ds[ds_idx]

    prompt_text = build_prompt(problem)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": problem["decoded_image"]},
        {"type": "text", "text": prompt_text},
    ]}]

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
    is_correct = grade(predicted, problem["answer"], problem["answer_type"],
                       problem.get("precision"))

    results.append({
        "pid": problem["pid"],
        "question_type": problem["question_type"],
        "answer_type": problem["answer_type"],
        "gold": problem["answer"], "predicted": predicted,
        "extraction_strategy": strategy, "correct": is_correct,
        "response_length_chars": len(response), "response": response,
    })

    # CRITICAL: cleanup. This is the v2 -> v3 fix.
    del inputs, out_ids, new_tokens, response
    torch.cuda.empty_cache()
    gc.collect()

    # Checkpoint every 10 problems
    if (loop_idx + 1) % 10 == 0:
        with open(CHECKPOINT_PATH, "w") as f:
            json.dump(results, f, indent=2)
        vram = torch.cuda.memory_allocated() / 1e9
        running_acc = sum(r["correct"] for r in results) / len(results)
        elapsed = (time.time() - t_start) / 60
        print(f"\n  [done={len(results)}/{N_PROBLEMS}] acc={running_acc:.1%}  "
              f"VRAM={vram:.2f}GB  elapsed={elapsed:.1f}min  "
              f"checkpoint saved")


# Final summary
by_qtype, by_atype, strategy_counts = {}, {}, {}
for r in results:
    by_qtype.setdefault(r["question_type"], []).append(r["correct"])
    by_atype.setdefault(r["answer_type"], []).append(r["correct"])
    strategy_counts[r["extraction_strategy"]] = strategy_counts.get(r["extraction_strategy"], 0) + 1

summary = {
    "model": MODEL_ID, "split": SPLIT, "n_problems": len(results),
    "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
    "total_time_min": (time.time() - t_start) / 60,
    "accuracy_overall": sum(r["correct"] for r in results) / len(results),
    "accuracy_by_question_type": {k: sum(v)/len(v) for k, v in by_qtype.items()},
    "accuracy_by_answer_type": {k: sum(v)/len(v) for k, v in by_atype.items()},
    "extraction_strategies": strategy_counts,
}

with open(FINAL_PATH, "w") as f:
    json.dump({"summary": summary, "results": results}, f, indent=2)

print("\n" + "=" * 60)
print("BASELINE V3 RESULTS")
print("=" * 60)
print(json.dumps(summary, indent=2))
print(f"\nSaved: {FINAL_PATH}")