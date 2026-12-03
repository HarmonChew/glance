#!/usr/bin/env python3
"""Export a Glance training checkpoint for use with evaluate.py and match.py."""
import argparse
import os
import tempfile
from pathlib import Path

import torch

MODEL_FIELDS = ("arch", "width", "layers", "heads", "buckets", "ffn_mult",
                "bias", "head", "query_layers", "loss_state_value")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.checkpoint.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    model_args = {field: checkpoint["args"][field] for field in MODEL_FIELDS if field in checkpoint["args"]}
    weights = checkpoint.get("ema") or checkpoint.get("state_dict") or checkpoint["model"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            torch.save({"args": model_args, "state_dict": weights}, temp)
            temp.close()
            os.replace(temp_path, args.output)
        finally:
            temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
