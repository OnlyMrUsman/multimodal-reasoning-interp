import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen3.5-4B"

print(f"Loading tokenizer for {MODEL_ID} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# 4-bit quantization config (NF4 is the modern standard;
# bf16 compute dtype keeps numerics stable during the forward pass)
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print("Loading model in 4-bit (first time ≈ 8 GB download, then cached)...")
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quant_config,
    device_map="auto",
    dtype=torch.bfloat16,
)
load_time = time.time() - t0
print(f"Model loaded in {load_time:.1f}s")

vram_used = torch.cuda.memory_allocated() / 1e9
vram_reserved = torch.cuda.memory_reserved() / 1e9
print(f"VRAM allocated: {vram_used:.2f} GB | reserved: {vram_reserved:.2f} GB")

messages = [
    {"role": "user", "content": "Hello! In one sentence, what can you do?"},
]
prompt_text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
print("\nPrompt:")
print(prompt_text)

inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)

print("\nGenerating...")
t0 = time.time()
with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=1024,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
gen_time = time.time() - t0

new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
response = tokenizer.decode(new_tokens, skip_special_tokens=True)
n_new = len(new_tokens)

print(f"\nResponse ({n_new} tokens, {gen_time:.1f}s, {n_new/gen_time:.1f} tok/s):")
print(response)

print("\nFirst inference done.")