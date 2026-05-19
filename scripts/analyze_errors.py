import json
from collections import Counter
from pathlib import Path

RESULTS_PATH = Path(__file__).parent.parent / "data" / "eval_results" / "baseline_n50.json"

with open(RESULTS_PATH) as f:
    data = json.load(f)

results = data["results"]
print(f"Total: {len(results)} | Correct: {sum(r['correct'] for r in results)}\n")

# 1) Failure mode analysis
no_box = 0          # no \boxed{} at all
empty_pred = 0      # \boxed{} present but extracted nothing
wrong_value = 0     # extracted something but graded wrong
correct_count = 0

for r in results:
    if r["correct"]:
        correct_count += 1
    elif r["predicted"] is None:
        # Did the response even contain "boxed"?
        if "boxed" in r["response"].lower():
            empty_pred += 1
        else:
            no_box += 1
    else:
        wrong_value += 1

print("=" * 60)
print("FAILURE MODE BREAKDOWN")
print("=" * 60)
print(f"  Correct:                {correct_count}")
print(f"  Wrong (value mismatch): {wrong_value}")
print(f"  No \\boxed{{}} found:     {no_box}")
print(f"  Empty extraction:       {empty_pred}")
print()

# 2) Show every WRONG float problem in detail
print("=" * 60)
print("ALL WRONG FLOAT PROBLEMS (the 0% category)")
print("=" * 60)
for r in results:
    if r["answer_type"] != "float":
        continue
    if r["correct"]:
        continue
    print(f"\n--- pid {r['pid']} ---")
    print(f"GOLD:      {r['gold']!r}")
    print(f"PREDICTED: {r['predicted']!r}")
    # last 400 chars of response (likely where the answer lives)
    print(f"RESPONSE TAIL:\n{r['response'][-500:]}")
    print("-" * 40)


print("\n" + "=" * 60)
print("FIRST 5 WRONG MULTI-CHOICE PROBLEMS")
print("=" * 60)
shown = 0
for r in results:
    if r["question_type"] != "multi_choice" or r["correct"]:
        continue
    if shown >= 5:
        break
    print(f"\n--- pid {r['pid']} ---")
    print(f"GOLD:      {r['gold']!r}")
    print(f"PREDICTED: {r['predicted']!r}")
    print(f"RESPONSE TAIL:\n{r['response'][-300:]}")
    print("-" * 40)
    shown += 1