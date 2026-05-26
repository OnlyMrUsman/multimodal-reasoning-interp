# Multimodal Reasoning + Interpretability

This is my undergrad research project. I'm training Qwen3.5-4B (a small
open vision-language model) with reinforcement learning so it gets better
at reasoning through problems that involve images math diagrams, charts,
geometry. After that, I want to look inside the model with sparse
autoencoders and find the actual internal features that fire when it
reasons, then test whether turning them off breaks its reasoning.

Everything runs on my laptop: an RTX 4060 with 8GB of VRAM. No cloud, no
paid APIs. Part of the goal is to show how far you can push a 4B model on
consumer hardware.

## Current status

Phase 1 done: working multimodal inference + a solid baseline.
Next: GRPO training (Phase 2).

## Baseline results (MathVista testmini)

I evaluated the untrained Qwen3.5-4B first, so I'd have a number to beat.

| Run | Problems | Setup | Accuracy |
|-----|----------|-------|----------|
| v1  | 50  | 1024 tokens, strict \boxed{} only | 34% |
| v2  | 50  | 2048 tokens + fallback extraction | 66% |
| v3  | 200 | same as v2, crash-proofed         | 63% |

The jump from 34% to 66% wasn't the model getting smarter, it was me fixing my evaluation. In v1 I capped output at 1024 tokens and only accepted answers inside \boxed{}. Problem is, this model thinks a LOT
before answering, so a lot of responses got cut off mid-reasoning and
scored as wrong (float questions hit 0% this way). Bumping the token
limit and adding fallback answer-extraction fixed it.

The v3 run on 200 problems (63%) is my real baseline. About 10% of
problems still don't produce an extractable answer, so the true number
is likely a bit higher.

## Smoke test (pipeline validation)

Before the full run I validated the GRPO loop with a 3-step smoke test
(`scripts/train_grpo_smoke.py`). It confirmed:

- Qwen3.5-4B loads in 4-bit (~3.3 GB VRAM), LoRA attaches with 16.2M
  trainable params (0.36% of the model)
- The reward function works: when a completion finishes its reasoning
  (~975 tokens) and produces a \boxed{} answer, it scores the full 1.1
  (1.0 correctness + 0.2 format)
- VRAM sits around 3.6 GB and spikes toward 8 GB during the loss step;
  on an 8 GB card the overflow spills into shared system RAM
- Completions need ~1000 tokens to finish shorter caps starve the reward

Config: Qwen3.5-4B, LoRA r=8, GRPO with beta=0 (no KL reference model,
R1-Zero style), 2 generations per prompt, completion length 1024.

Only after this passed did I launch the full 60-step training run.

## Hardware

- Honor MagicBook Pro 16 (2024), Core Ultra 7 155H, 32GB RAM
- RTX 4060 Laptop GPU, 8GB VRAM
- WSL2 Ubuntu, CUDA 13, PyTorch 2.12

## Setup

```bash
git clone https://github.com/OnlyMrUsman/multimodal-reasoning-interp.git
cd multimodal-reasoning-interp
uv venv --python 3.11
source .venv/bin/activate
uv pip install torch torchvision
uv pip install transformers datasets accelerate peft bitsandbytes trl pillow wandb
```

## Plan

- [x] Environment + multimodal inference working
- [x] Baseline evaluation (63% on MathVista-200)
- [ ] GRPO training on a visual-reasoning curriculum
- [ ] Measure accuracy gains vs baseline
- [ ] Train sparse autoencoders on the model's activations
- [ ] Find + ablate reasoning features
- [ ] Write it up

## License

Apache 2.0