"""Verify PyTorch can see and use the GPU."""
import torch

print(f"PyTorch version:       {torch.__version__}")
print(f"CUDA available:        {torch.cuda.is_available()}")
print(f"CUDA version (built):  {torch.version.cuda}")
print(f"GPU count:             {torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"GPU name:              {torch.cuda.get_device_name(0)}")
    print(f"Total VRAM:            {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Actually run a computation on the GPU
    a = torch.randn(1000, 1000, device="cuda")
    b = torch.randn(1000, 1000, device="cuda")
    c = a @ b  # matrix multiply
    torch.cuda.synchronize()  # wait for GPU to finish
    print(f"Sample tensor on GPU:  {c.shape}, on {c.device}")
    print("✅ GPU compute works.")
else:
    print("❌ GPU not visible to PyTorch.")