from datasets import load_dataset

ds = load_dataset("AI4Math/MathVista", split="testmini")
print(f"Total problems: {len(ds)}")
print(f"Fields: {list(ds[0].keys())}\n")

for i in range(3):
    p = ds[i]
    print(f"--- Problem {i} (pid={p['pid']}) ---")
    print(f"Question: {p['question']}")
    print(f"Choices: {p.get('choices')}")
    print(f"Question type: {p['question_type']}")  # multi_choice or free_form
    print(f"Answer type: {p['answer_type']}")
    print(f"Correct answer: {p['answer']}")
    print(f"Image size: {p['decoded_image'].size}")
    print()