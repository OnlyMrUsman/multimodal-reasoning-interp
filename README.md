# Multimodal Reasoning + Mechanistic Interpretability

Training **Qwen3.5-4B** with Group Relative Policy Optimization (GRPO) so it
learns to produce visible chain-of-thought reasoning over images. Then using
sparse autoencoders to identify and ablate the specific internal features
responsible for distinct reasoning behaviors.

## Status
🚧 **Phase 1 — Baseline evaluation** (Week 1 complete)

## Results so far

| Eval | Setup | Overall | Float | Integer | Text |
|---|---|---|---|---|---|
| v1 (50 problems) | max_tokens=1024, strict \boxed{} | 34% | 0% | 45% | 28% |
| v2 (50 problems) | max_tokens=2048, fallback extraction | **66%** | 100% | 75% | 59% |

In v1, we limited the model to 1024 output tokens and used a very strict \boxed{} answer extraction rule. The model was often reasoning correctly, but many responses got cut off before reaching the final answer or formatting it properly, which led to an artificially low accuracy of 34% — especially for float questions, where accuracy dropped to 0%.  

For v2, we increased the output limit to 2048 tokens so the model had more room to fully think through and complete its reasoning. We also added smarter fallback extraction methods like choice_match and last_number to catch valid answers even when the exact boxed format was missing. These changes boosted the overall accuracy from 34% to 66%, showing that the main issue wasn’t the model’s intelligence, but the evaluation pipeline and inference setup itself.
## Setup

```bash
git clone https://github.com/YOUR_USERNAME/multimodal-reasoning-interp.git
cd multimodal-reasoning-interp
uv venv --python 3.11
source .venv/bin/activate
uv pip install torch torchvision
uv pip install transformers datasets accelerate peft bitsandbytes trl pillow wandb