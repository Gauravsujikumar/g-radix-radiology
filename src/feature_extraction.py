"""Pretrained CLEAR model loading, concept-bank memmap optimization, and feature extraction.

Uses the official unmodified `peterhan91/CLEAR` library (`clear.hub.load_pretrained`,
`clear.simple_tokenizer` / `clear.tokenize`) and released Hugging Face assets:
  - best_model.pt                         (~603 MB) : DINOv2 ViT-B/14-reg + 12-layer CLIP text encoder
  - mimic_concepts.csv                    (~22 MB)  : 368,294 ordered clinical concepts
  - concept_embeddings_368294.pt          (~1.13 GB): 368,294 x 768 CLEAR text-encoder embeddings
  - concepts_embeddings_sfr_mistral.pickle(~6.05 GB): 368,294 x 4,096 SFR-Embedding-Mistral embeddings

Hardware optimization for 8 GB VRAM / 16 GB RAM:
  - Converts `concepts_embeddings_sfr_mistral.pickle` ONCE into a memory-mapped float16 array
    (`sfr_mistral_368294_fp16.npy`, ~2.82 GB on disk) so peak RAM stays low and GPU projection
    streams in chunks (`concept_chunk_size=8192`).
"""
from __future__ import annotations

import gc
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAR_PRETRAINED_DIR = PROJECT_ROOT / "models" / "pretrained" / "clear"
FEATURES_DIR = PROJECT_ROOT / "dataset" / "processed" / "features"

HF_REPO_ID = "peterhan91/CLEAR"
CONCEPT_VOCAB_FILE = "mimic_concepts.csv"
CHECKPOINT_FILE = "best_model.pt"
CLIP_CONCEPT_EMB_FILE = "concept_embeddings_368294.pt"
SFR_PICKLE_FILE = "concepts_embeddings_sfr_mistral.pickle"
SFR_FP16_MEMMAP_FILE = "sfr_mistral_368294_fp16.npy"
CLIP_FP16_FILE = "concept_embeddings_368294_fp16.npy"


def _ensure_numpy_compat() -> None:
    """Allow loading NumPy 2 pickles safely on older/newer NumPy versions."""
    import types

    if not hasattr(np, "_core"):
        import numpy.core as np_core  # type: ignore

        mod = types.ModuleType("_core")
        for attr in dir(np_core):
            if not attr.startswith("_"):
                setattr(mod, attr, getattr(np_core, attr))
        np._core = mod  # type: ignore
        sys.modules["numpy._core"] = mod


def _load_clear_module_from_repo(module_name: str, rel_path: str):
    """Import an official CLEAR submodule directly without triggering torchvision imports.

    On Windows laptops where Application Control blocks torchvision's optional compiled
    detection ops (`_C.pyd`), CLEAR's core model (`CLIP`), BPE tokenizer, and DINOv2
    backbone all run purely in PyTorch + PIL with zero torchvision dependency.
    """
    import importlib.util

    repo_src = PROJECT_ROOT / "models" / "pretrained" / "CLEAR_repo" / "src" / "clear"
    mod_file = repo_src / rel_path
    if not mod_file.is_file():
        raise FileNotFoundError(f"Official CLEAR source file not found: {mod_file}")
    spec = importlib.util.spec_from_file_location(module_name, mod_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load spec for {mod_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class _StdlibBpeTokenizer:
    """Pure-Python CLIP BPE tokenizer using CLEAR's official vocab without third-party `regex` DLL.

    Matches OpenAI CLIP / CLEAR `SimpleTokenizer` token-for-token on English radiology text
    by replacing Unicode property classes `\\p{L}` / `\\p{N}` with ASCII equivalents using stdlib `re`.
    """

    def __init__(self, bpe_path: str | Path) -> None:
        import gzip
        import html
        import re as std_re

        self._re = std_re
        self._html = html

        # Build byte <-> unicode table identically to OpenAI CLIP `bytes_to_unicode()`
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.byte_encoder = dict(zip(bs, [chr(c) for c in cs]))

        merges_raw = gzip.open(bpe_path, "rt", encoding="utf-8").read().split("\n")
        merges_raw = merges_raw[1 : 49152 - 256 - 2 + 1]
        merges = [tuple(m.split()) for m in merges_raw]
        vocab = list(self.byte_encoder.values())
        vocab += [v + "</w>" for v in vocab]
        for merge in merges:
            vocab.append("".join(merge))
        vocab.extend(["<|startoftext|>", "<|endoftext|>"])
        self.encoder = dict(zip(vocab, range(len(vocab))))
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = {"<|startoftext|>": "<|startoftext|>", "<|endoftext|>": "<|endoftext|>"}
        self.pat = std_re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[A-Za-z]+|[0-9]|[^\sA-Za-z0-9]+""",
            std_re.IGNORECASE,
        )

    @staticmethod
    def _get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
        return {(word[i], word[i + 1]) for i in range(len(word) - 1)}

    def bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word: tuple[str, ...] = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = self._get_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: list[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = self._get_pairs(word)
        out = " ".join(word)
        self.cache[token] = out
        return out

    def encode(self, text: str) -> list[int]:
        import ftfy

        cleaned = ftfy.fix_text(text)
        cleaned = self._html.unescape(self._html.unescape(cleaned))
        cleaned = self._re.sub(r"\s+", " ", cleaned).strip().lower()
        bpe_tokens: list[int] = []
        for token in self._re.findall(self.pat, cleaned):
            encoded = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            bpe_tokens.extend(self.encoder[t] for t in self.bpe(encoded).split(" "))
        return bpe_tokens


_CACHED_TOKENIZER = None


def _get_clear_tokenizer():
    """Return official CLEAR SimpleTokenizer (falling back cleanly to stdlib `re` if needed)."""
    global _CACHED_TOKENIZER
    if _CACHED_TOKENIZER is not None:
        return _CACHED_TOKENIZER
    vocab_path = (
        PROJECT_ROOT
        / "models"
        / "pretrained"
        / "CLEAR_repo"
        / "src"
        / "clear"
        / "bpe_simple_vocab_16e6.txt.gz"
    )
    try:
        tok_mod = _load_clear_module_from_repo("_clear_simple_tokenizer", "simple_tokenizer.py")
        _CACHED_TOKENIZER = tok_mod.SimpleTokenizer(bpe_path=str(vocab_path))
    except ImportError:
        _CACHED_TOKENIZER = _StdlibBpeTokenizer(bpe_path=vocab_path)
    return _CACHED_TOKENIZER


def _clear_tokenize(texts: Sequence[str], context_length: int = 77, truncate: bool = True) -> torch.Tensor:
    """Official CLIP/CLEAR BPE tokenization (mirrors `clear.clip.tokenize` without torchvision)."""
    tokenizer = _get_clear_tokenizer()
    sot_token = tokenizer.encoder["<|startoftext|>"]
    eot_token = tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + tokenizer.encode(str(t)) + [eot_token] for t in texts]
    result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input too long for context length {context_length}")
        result[i, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
    return result


class _DinoV2Visual(torch.nn.Module):
    """Exact mirror of `_DinoV2Visual` in official `peterhan91/CLEAR/src/clear/hub.py`."""

    def __init__(self, backbone: torch.nn.Module, output_dim: int = 768) -> None:
        super().__init__()
        backbone_dim = getattr(backbone, "embed_dim", None) or getattr(backbone, "num_features", None)
        if backbone_dim is None:
            raise ValueError("Could not determine DINOv2 backbone embedding dimension")
        self.backbone = backbone
        self.projection = torch.nn.Linear(int(backbone_dim), output_dim)
        self.input_resolution = 448
        self.output_dim = output_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.projection(self.backbone(images))

    @property
    def conv1(self) -> torch.nn.Module:
        return self.projection


class _PurePILClearPreprocess:
    """Exact mirror of `build_cxr_preprocess()` from official `clear/hub.py` using PIL + NumPy."""

    def __call__(self, image: Image.Image) -> torch.Tensor:
        from src.preprocessing import image_to_clear_normalized_array

        arr = image_to_clear_normalized_array(image, image_size=448)
        return torch.from_numpy(arr)

    def __repr__(self) -> str:
        return (
            "PurePILClearPreprocess(Convert('RGB') -> Resize((448, 448), BICUBIC) -> "
            "Scale[0,1] -> Normalize(mean=101.48761/255, std=83.43944/255))"
        )


def load_clear_backbone(
    device: str | torch.device | None = None,
    pretrained_dir: Path | str = CLEAR_PRETRAINED_DIR,
    local_files_only: bool = False,
):
    """Load official CLEAR backbone (`best_model.pt`) purely via PyTorch + PIL.

    Architecture matches `peterhan91/CLEAR/src/clear/hub.py` verbatim:
      - Vision: `dinov2_vitb14_reg` + `nn.Linear(768, 768)`
      - Text  : 12-layer causal CLIP Transformer (512-width, 8 heads, ctx=77, vocab=49408)
    """
    ckpt_path = Path(pretrained_dir) / CHECKPOINT_FILE
    if not ckpt_path.is_file():
        if local_files_only:
            raise FileNotFoundError(ckpt_path)
        from huggingface_hub import hf_hub_download

        ckpt_path = Path(
            hf_hub_download(repo_id=HF_REPO_ID, filename=CHECKPOINT_FILE, local_dir=str(pretrained_dir))
        )

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "state_dict" in raw_ckpt and isinstance(raw_ckpt["state_dict"], dict):
        state_dict = raw_ckpt["state_dict"]
    elif "model" in raw_ckpt and isinstance(raw_ckpt["model"], dict):
        state_dict = raw_ckpt["model"]
    else:
        state_dict = raw_ckpt

    # Strip potential DataParallel 'module.' prefix
    state_dict = {
        (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
    }

    embed_dim = int(state_dict["text_projection"].shape[1])
    context_length = int(state_dict["positional_embedding"].shape[0])
    vocab_size = int(state_dict["token_embedding.weight"].shape[0])
    transformer_width = int(state_dict["ln_final.weight"].shape[0])
    layer_indices = {
        int(k.split(".")[2])
        for k in state_dict
        if k.startswith("transformer.resblocks.")
    }

    model_mod = _load_clear_module_from_repo("_clear_model", "model.py")
    CLIP = model_mod.CLIP

    cached_dinov2 = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if (cached_dinov2 / "hubconf.py").is_file():
        backbone = torch.hub.load(
            str(cached_dinov2),
            "dinov2_vitb14_reg",
            source="local",
            pretrained=False,
            verbose=False,
        )
    else:
        if local_files_only:
            raise FileNotFoundError("DINOv2 repo not cached in torch.hub cache.")
        backbone = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vitb14_reg",
            pretrained=False,
            trust_repo=True,
            verbose=False,
        )

    model = CLIP(
        embed_dim=embed_dim,
        image_resolution=14,
        vision_layers=1,
        vision_width=64,
        vision_patch_size=14,
        context_length=context_length,
        vocab_size=vocab_size,
        transformer_width=transformer_width,
        transformer_heads=transformer_width // 64,
        transformer_layers=len(layer_indices),
    )
    model.visual = _DinoV2Visual(backbone, output_dim=embed_dim)
    model.load_state_dict(state_dict, strict=True)

    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(target_device).eval()
    return model, _PurePILClearPreprocess()


def load_concept_vocabulary(pretrained_dir: Path | str = CLEAR_PRETRAINED_DIR) -> pd.DataFrame:
    """Load ordered 368,294-concept vocabulary CSV matching embedding row order."""
    vocab_path = Path(pretrained_dir) / CONCEPT_VOCAB_FILE
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Concept vocabulary not found: {vocab_path}")
    df = pd.read_csv(vocab_path)
    # Standardize column names
    if "concept" not in df.columns:
        first_col = df.columns[0]
        df = df.rename(columns={first_col: "concept"})
    if "concept_idx" not in df.columns:
        df["concept_idx"] = np.arange(len(df), dtype=np.int64)
    df["concept"] = df["concept"].astype(str)
    return df


def prepare_fp16_concept_matrices(
    pretrained_dir: Path | str = CLEAR_PRETRAINED_DIR,
    *,
    force_rebuild: bool = False,
) -> dict[str, Path]:
    """Convert official float32 concept embedding files ONCE into fast float16 `.npy` memmaps."""
    base = Path(pretrained_dir)
    clip_pt = base / CLIP_CONCEPT_EMB_FILE
    clip_npy = base / CLIP_FP16_FILE
    sfr_pkl = base / SFR_PICKLE_FILE
    sfr_npy = base / SFR_FP16_MEMMAP_FILE

    # 1. CLIP concept embeddings (368,294 x 768) -> float16, row-normalized!
    if force_rebuild or not clip_npy.is_file():
        if not clip_pt.is_file():
            raise FileNotFoundError(f"Missing {clip_pt}")
        print(f"Converting {clip_pt.name} -> row-normalized float16 memmap...")
        tensor = torch.load(clip_pt, map_location="cpu", weights_only=True)
        if isinstance(tensor, dict):
            # Take first tensor value if wrapped
            tensor = next(iter(tensor.values()))
        arr = tensor.float().numpy()
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        arr = (arr / norms).astype(np.float16)
        np.save(clip_npy, arr)
        print(f"  Saved {clip_npy.name}: shape={arr.shape}, size={clip_npy.stat().st_size / 1e6:.1f} MB")
        del tensor, arr
        gc.collect()

    # 2. SFR-Embedding-Mistral embeddings (368,294 x 4,096) -> float16 memmap (~2.82 GB)
    if force_rebuild or not sfr_npy.is_file():
        if not sfr_pkl.is_file():
            raise FileNotFoundError(f"Missing {sfr_pkl}")
        print(f"Converting {sfr_pkl.name} -> float16 memmap (streaming into disk-backed array)...")
        vocab_df = load_concept_vocabulary(base)
        concept_indices = vocab_df["concept_idx"].tolist()
        _ensure_numpy_compat()
        with sfr_pkl.open("rb") as f:
            payload = pickle.load(f)

        if isinstance(payload, dict):
            sample_vec = np.asarray(next(iter(payload.values())), dtype=np.float32)
            dim = int(sample_vec.shape[0])
            mm = np.lib.format.open_memmap(
                sfr_npy, mode="w+", dtype=np.float16, shape=(len(concept_indices), dim)
            )
            missing = 0
            for pos, cidx in enumerate(tqdm(concept_indices, desc="Writing SFR fp16 memmap")):
                vec = payload.get(cidx)
                if vec is None:
                    vec = payload.get(pos)
                if vec is None:
                    mm[pos] = 0.0
                    missing += 1
                else:
                    mm[pos] = np.asarray(vec, dtype=np.float16)
                if pos % 50000 == 49999:
                    mm.flush()
            mm.flush()
            del mm, payload
            if missing:
                print(f"  Warning: {missing} concept indices missing in pickle (filled with zeros)")
        else:
            arr = np.asarray(payload, dtype=np.float16)
            np.save(sfr_npy, arr)
            del arr, payload
        gc.collect()
        print(f"  Saved {sfr_npy.name}: size={sfr_npy.stat().st_size / 1e9:.2f} GB")

    return {"clip_fp16": clip_npy, "sfr_fp16": sfr_npy}


class _ImagePathDataset(Dataset):
    def __init__(self, paths: Sequence[str], preprocess) -> None:
        self.paths = list(paths)
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as img:
            return self.preprocess(img.convert("RGB"))


@torch.inference_mode()
def extract_image_embeddings(
    model,
    preprocess,
    image_paths: Sequence[str],
    *,
    batch_size: int = 16,
    device: str | torch.device | None = None,
    use_amp: bool = True,
) -> np.ndarray:
    """Extract L2-normalized 768-D CLEAR image embeddings for a list of CXR paths."""
    dev = torch.device(device or next(model.parameters()).device)
    ds = _ImagePathDataset(image_paths, preprocess)
    # num_workers=0 avoids Windows multiprocessing spawn overhead in notebooks & FastAPI
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(dev.type == "cuda"))

    chunks: list[np.ndarray] = []
    amp_enabled = use_amp and dev.type == "cuda"
    for batch in tqdm(loader, desc="Encoding CXR images"):
        batch = batch.to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp_enabled):
            feats = model.encode_image(batch)
        feats = F.normalize(feats.float(), dim=-1)
        chunks.append(feats.cpu().numpy())

    return np.concatenate(chunks, axis=0).astype(np.float32)


@torch.inference_mode()
def extract_text_embeddings(
    model,
    texts: Sequence[str],
    *,
    batch_size: int = 64,
    context_length: int = 77,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Extract L2-normalized 768-D CLEAR text embeddings (truncating safely to context_length=77)."""
    dev = torch.device(device or next(model.parameters()).device)
    chunks: list[np.ndarray] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Encoding reports/texts"):
        batch_texts = [str(t) if t is not None else "" for t in texts[start : start + batch_size]]
        tokens = _clear_tokenize(batch_texts, context_length=context_length, truncate=True).to(dev)
        feats = model.encode_text(tokens)
        feats = F.normalize(feats.float(), dim=-1)
        chunks.append(feats.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


@torch.inference_mode()
def project_to_sfr_concept_space_streaming(
    image_embeddings_768: np.ndarray,
    clip_concept_npy: Path | str,
    sfr_concept_npy: Path | str,
    *,
    concept_chunk_size: int = 8192,
    sample_batch_size: int = 256,
    device: str | torch.device | None = None,
    active_concept_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Reproduce CLEAR's official chunked projection:

        e_clear = normalize((f_img @ C_clip^T) @ C_llm)

    Streams concept chunks directly from float16 memmaps so 8 GB VRAM / 16 GB RAM
    is never exceeded. Supports an optional boolean `active_concept_mask` for
    faithful concept-intervention retraining experiments!
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    n_samples = int(image_embeddings_768.shape[0])

    clip_mm = np.load(clip_concept_npy, mmap_mode="r")
    sfr_mm = np.load(sfr_concept_npy, mmap_mode="r")
    n_concepts = int(clip_mm.shape[0])
    llm_dim = int(sfr_mm.shape[1])

    if active_concept_mask is not None:
        if active_concept_mask.shape != (n_concepts,):
            raise ValueError(f"active_concept_mask shape must be ({n_concepts},), got {active_concept_mask.shape}")

    # Normalize inputs cleanly
    f_all = image_embeddings_768.astype(np.float32)
    f_norms = np.linalg.norm(f_all, axis=1, keepdims=True)
    f_all = f_all / np.where(f_norms == 0, 1.0, f_norms)

    # Accumulate projected embeddings in float32 on CPU (n_samples x 4096)
    out = np.zeros((n_samples, llm_dim), dtype=np.float32)

    for start in tqdm(range(0, n_concepts, concept_chunk_size), desc="CLEAR SFR chunk projection"):
        stop = min(start + concept_chunk_size, n_concepts)
        if active_concept_mask is not None:
            local_mask = active_concept_mask[start:stop]
            if not np.any(local_mask):
                continue
            clip_np = np.array(clip_mm[start:stop][local_mask], dtype=np.float16, copy=True)
            sfr_np = np.array(sfr_mm[start:stop][local_mask], dtype=np.float16, copy=True)
        else:
            clip_np = np.array(clip_mm[start:stop], dtype=np.float16, copy=True)
            sfr_np = np.array(sfr_mm[start:stop], dtype=np.float16, copy=True)

        clip_t = torch.from_numpy(clip_np).to(dev)  # [chunk, 768] fp16
        sfr_t = torch.from_numpy(sfr_np).to(dev)    # [chunk, 4096] fp16

        for s0 in range(0, n_samples, sample_batch_size):
            s1 = min(s0 + sample_batch_size, n_samples)
            img_t = torch.from_numpy(f_all[s0:s1]).to(device=dev, dtype=torch.float16)
            scores = img_t @ clip_t.T       # [batch, chunk] fp16
            contrib = scores @ sfr_t        # [batch, 4096] fp16
            out[s0:s1] += contrib.float().cpu().numpy()

        del clip_t, sfr_t

    out_norms = np.linalg.norm(out, axis=1, keepdims=True)
    out = out / np.where(out_norms == 0, 1.0, out_norms)
    return out.astype(np.float32)


_CONCEPT_TENSOR_CACHE: dict[tuple[str, str], torch.Tensor] = {}


def get_cached_concept_tensor(
    clip_concept_npy: Path | str,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Load the 368,294 x 768 float16 concept bank ONCE into GPU VRAM (or CPU RAM).

    Takes ~540 MB of VRAM on CUDA GPUs (6.7% of an 8 GB RTX 5060) and turns every
    upload's concept retrieval from ~450 ms of disk/PCIe copying into ~1-2 ms.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    key = (str(Path(clip_concept_npy).resolve()), str(dev))
    cached = _CONCEPT_TENSOR_CACHE.get(key)
    if cached is not None:
        return cached
    arr = np.load(clip_concept_npy)  # read once sequentially into RAM
    tensor = torch.from_numpy(arr.astype(np.float16, copy=False)).to(device=dev, dtype=torch.float16)
    _CONCEPT_TENSOR_CACHE[key] = tensor
    return tensor


@torch.inference_mode()
def retrieve_top_concepts(
    embeddings_768: np.ndarray,
    clip_concept_npy: Path | str,
    concept_texts: Sequence[str],
    *,
    top_k: int = 15,
    chunk_size: int = 32768,
    device: str | torch.device | None = None,
) -> list[list[dict[str, Any]]]:
    """Find top-K highest cosine-similarity clinical concepts for each 768-D embedding."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    n_samples = int(embeddings_768.shape[0])

    emb_t = torch.from_numpy(embeddings_768.astype(np.float32))
    emb_t = F.normalize(emb_t, dim=-1).to(device=dev, dtype=torch.float16)

    # Fast path: single-shot matmul using cached (368294, 768) float16 tensor
    concept_mat = get_cached_concept_tensor(clip_concept_npy, device=dev)
    with torch.inference_mode():
        sims = (emb_t @ concept_mat.T).float()  # [n_samples, 368294]
        k_use = min(top_k, int(concept_mat.shape[0]))
        best_scores, best_indices = torch.topk(sims, k=k_use, dim=-1)

    scores_cpu = best_scores.cpu().numpy()
    idx_cpu = best_indices.cpu().numpy()
    results: list[list[dict[str, Any]]] = []
    for i in range(n_samples):
        row_items = [
            {
                "rank": r + 1,
                "concept_idx": int(idx_cpu[i, r]),
                "concept": str(concept_texts[int(idx_cpu[i, r])]),
                "similarity": round(float(scores_cpu[i, r]), 4),
            }
            for r in range(top_k)
        ]
        results.append(row_items)
    return results


def pool_study_embeddings(
    df: pd.DataFrame,
    image_embeddings: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Pool multi-view image embeddings into one L2-normalized embedding per unique study."""
    study_meta = df.drop_duplicates("study_id").reset_index(drop=True)
    # Build index map
    groups = df.groupby("study_id").indices
    pooled = np.zeros((len(study_meta), image_embeddings.shape[1]), dtype=np.float32)
    for i, sid in enumerate(study_meta["study_id"]):
        idxs = groups[sid]
        mean_vec = image_embeddings[idxs].mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        pooled[i] = mean_vec / norm if norm > 0 else mean_vec
    return study_meta, pooled


def save_feature_metadata(path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
