"""Run inside the WSL2 vLLM venv."""
import torch

print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
    print("VRAM GB", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
