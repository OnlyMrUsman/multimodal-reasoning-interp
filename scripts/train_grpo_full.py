import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from unsloth import FastVisionModel
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

from src.rewards import total_reward

MODEL_ID = "Qwen/Qwen3.5-4B"
MAX_SEQ_LEN = 2048
MAX_COMPLETION = 1024
NUM_GENERATIONS = 2
MAX_STEPS = 60
OUTPUT_DIR = "models/grpo_geometry_run1"

print("Loading Qwen3.5-4B with Unsloth (4-bit)...")
model, tokenizer = FastVisionModel.from_pretrained(
    MODEL_ID,
    max_seq_length=MAX_SEQ_LEN,
    load_in_4bit=True,
    fast_inference=False,
    max_lora_rank=8,
)

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=False,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=8,
    lora_alpha=16,
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)
print("LoRA attached.")

print("Loading Geometry3K...")
ds = load_dataset("hiyouga/geometry3k", split="train")

INSTRUCTION = ("\n\nThink step by step inside <think> </think>, then give the "
               "final answer inside \\boxed{}.")

def format_example(example):
    question = example["problem"].replace("<image>", "").strip()
    return {
        "prompt": [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question + INSTRUCTION},
            ],
        }],
        "image": example["images"][0],
        "answer": example["answer"],
    }

ds = ds.map(format_example)
print(f"Dataset ready: {len(ds)} examples")

def reward_fn(completions, answer, **kwargs):
    scores = []
    for completion, gold in zip(completions, answer):
        text = completion[0]["content"] if isinstance(completion[0], dict) else completion
        scores.append(total_reward(text, gold))
    return scores


config = GRPOConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    num_generations=NUM_GENERATIONS,
    max_completion_length=MAX_COMPLETION,
    max_prompt_length=1024,
    beta=0.0,
    learning_rate=1e-5,
    logging_steps=1,
    max_steps=MAX_STEPS,
    save_steps=20,
    report_to="none",
    temperature=0.9,
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[reward_fn],
    args=config,
    train_dataset=ds,
)

print(f"\n=== Full GRPO run: {MAX_STEPS} steps ===")
trainer.train()

trainer.save_model(OUTPUT_DIR)
print(f"\n Training complete. LoRA adapter saved to {OUTPUT_DIR}")