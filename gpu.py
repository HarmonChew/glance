"""Resolve a PyTorch device or select one of the original GPUs by name.

Explicit cpu, cuda, and cuda:N selectors use the current process configuration.
The named selectors match the card in nvidia-smi, check utilisation and memory,
and set CUDA_VISIBLE_DEVICES to its PCI-order index. Call a named selector
before CUDA initialization.
"""
import os
import subprocess
import sys

NAMES = {"3090": "NVIDIA GeForce RTX 3090", "ti": "NVIDIA GeForce RTX 3090 Ti"}


def device(card="cuda", min_free_gib=8.0, max_util=20, force=False):
    import torch

    if card == "cpu" or card == "cuda" or card.startswith("cuda:"):
        return torch.device(card)
    if card not in NAMES:
        sys.exit(f"unknown device {card!r}; choose cpu, cuda, cuda:N, 3090 or ti")
    if torch.cuda.is_initialized():
        sys.exit("gpu.device() must run before CUDA is initialised")
    rows = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free,utilization.gpu",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    for line in rows.strip().splitlines():
        index, name, free_mib, util = (x.strip() for x in line.split(","))
        if name == NAMES[card]:
            break
    else:
        sys.exit(f"no {NAMES[card]} found")
    free = int(free_mib) / 1024
    if not force and (free < min_free_gib or int(util) > max_util):
        sys.exit(f"{name} is busy: {free:.1f} GiB free, {util}% utilisation (use --force to override)")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = index
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).name != name:
        sys.exit(f"could not select {name}")
    print(f"using {name} ({free:.1f} GiB free, {util}% busy)", flush=True)
    return torch.device("cuda")
