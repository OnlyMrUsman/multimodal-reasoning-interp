import time
from pathlib import Path
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen3.5-4B"
IMAGE_PATH = Path(__file__).parent.parent / "data" / "test_images" / "test.jpg"

assert IMAGE_PATH.exists(), f"Image not found at {IMAGE_PATH}"
print(f"Using image: {IMAGE_PATH}")

print(f"\nLoading processor for {MODEL_ID} ...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print("Loading model with vision components (4-bit)...")
t0 = time.time()
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    quantization_config=quant_config,
    device_map="auto",
    dtype=torch.bfloat16,
)
model.eval()
load_time = time.time() - t0
print(f"Model loaded in {load_time:.1f}s")

vram_used = torch.cuda.memory_allocated() / 1e9
print(f"VRAM allocated: {vram_used:.2f} GB")

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "url": str(IMAGE_PATH)},
            {"type": "text", "text": "Describe this image in 2-3 sentences. What do you see?"},
        ],
    }
]

print("\nProcessing image + text...")
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

print(f"  Input tensors:")
for k, v in inputs.items():
    if hasattr(v, "shape"):
        print(f"    {k}: shape={tuple(v.shape)}, dtype={v.dtype}")

print("\nGenerating response...")
t0 = time.time()
with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
        pad_token_id=processor.tokenizer.eos_token_id,
    )
gen_time = time.time() - t0

# Decode only the newly generated tokens
new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
response = processor.decode(new_tokens, skip_special_tokens=True)
n_new = len(new_tokens)

print(f"\nResponse ({n_new} tokens, {gen_time:.1f}s, {n_new/gen_time:.1f} tok/s):")
print(response)

print("\n Multimodal inference done.")