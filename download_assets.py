"""Download official runtime weights from Hugging Face Hub during Docker build.

Keeps the Space Git repository tiny (~5 MB instead of 1.11 GB) while baking the
exact official runtime assets (~1.14 GB) into the container image directly from
the public `peterhan91/CLEAR` repository.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

REPO_ID = "peterhan91/CLEAR"
OUT_DIR = Path(__file__).resolve().parent / "models" / "pretrained" / "clear"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print(f"[1/4] Downloading best_model.pt from {REPO_ID}...")
    ckpt = OUT_DIR / "best_model.pt"
    if not ckpt.is_file():
        hf_hub_download(repo_id=REPO_ID, filename="best_model.pt", local_dir=str(OUT_DIR))

    print(f"[2/4] Downloading mimic_concepts.csv from {REPO_ID}...")
    vocab = OUT_DIR / "mimic_concepts.csv"
    if not vocab.is_file():
        hf_hub_download(repo_id=REPO_ID, filename="mimic_concepts.csv", local_dir=str(OUT_DIR))

    print(f"[3/4] Downloading & converting concept_embeddings_368294.pt -> fp16 .npy...")
    npy_path = OUT_DIR / "concept_embeddings_368294_fp16.npy"
    if not npy_path.is_file():
        pt_file = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename="concept_embeddings_368294.pt",
                local_dir=str(OUT_DIR),
            )
        )
        tensor = torch.load(pt_file, map_location="cpu", weights_only=True)
        tensor = F.normalize(tensor.float(), dim=-1)
        np.save(npy_path, tensor.numpy().astype(np.float16))
        del tensor
        # Remove the 1.08 GB raw fp32 file to keep image lean
        try:
            pt_file.unlink()
        except OSError:
            pass
        print(f"      Saved {npy_path.name} ({npy_path.stat().st_size / 1e6:.1f} MB)")

    print("[4/4] Pre-warming TorchXRayVision DenseNet-121 + PSPNet weights...")
    import torchxrayvision as xrv

    xrv.models.DenseNet(weights="densenet121-res224-all")
    xrv.baseline_models.chestx_det.PSPNet()

    print("All runtime model assets ready!")


if __name__ == "__main__":
    main()
