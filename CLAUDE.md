# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository purpose

A from-scratch educational implementation of Vision Transformers and CLIP in PyTorch. The intent is to mirror the original papers (Dosovitskiy et al. for ViT, Radford et al. for CLIP) using small, readable building blocks rather than to be a production library. Hyperparameters in the notebooks are deliberately scaled-down compared to paper values (comments in each cell preserve the paper's numbers).

## Layout

- `modules.py` — canonical building blocks: `PatchEmbedding`, `TransformerEncoder` (supports `is_causal=True` for the text tower), `MLPHead`, and a standalone `VisionTransformer`. This is the source of truth.
- `clip.ipynb` — full CLIP: imports `PatchEmbedding` and `TransformerEncoder` from `modules.py`, builds `ImageEncoder` / `TextEncoder` / `CLIP` (with linear projections, L2 norm, learnable log-temperature, symmetric cross-entropy), trains on Flickr30k via HuggingFace `datasets`, and includes zero-shot CIFAR-10 + image/text retrieval.
- `clip_eval.ipynb` — evaluation cells (prompt-ensemble classifier, zero-shot eval, retrieval). Not standalone: relies on `model`, `tokenizer`, `train_dataset`, `DEVICE`, `val_transform`, `DataLoader`, `CONTEXT_LEN`, and `F` being present in the kernel from a prior `clip.ipynb` run.
- `visual_transformer_classification.ipynb` — ViT on MNIST. Note: this notebook **redefines** `PatchEmbedding`, `TransformerEncoder`, `MLPHead`, `VisionTransformer` inline (with `num_*` kwarg names instead of the `n_*` names in `modules.py`) instead of importing them. The inline `TransformerEncoder` has no `is_causal` flag.
- `data/MNIST` — local MNIST. CIFAR-10 and Flickr30k are downloaded on demand (Flickr30k only has a `test` split on HuggingFace, used as training data).

## Conventions worth knowing

- The `modules.py` `TransformerEncoder` builds its causal mask lazily on the fly when `is_causal=True` and no `attn_mask` is provided — it's not cached, so each forward pass allocates a fresh upper-triangular `-inf` mask on `x.device`.
- `TextEncoder` in `clip.ipynb` gathers the EOS feature using `attention_mask.sum(dim=1) - 1` (the last position with a real token), matching the OpenAI CLIP behavior. The tokenizer is the actual `openai/clip-vit-base-patch32` BPE with `eos_token_id == pad_token_id == 49407`.
- `build_optimizer` in `clip.ipynb` excludes biases, LayerNorm params (`ndim <= 1`), and any parameter with `'embedding'` in its name from weight decay — paper §2.5. Mirror this rule if adding new parameters.
- `clip_loss` is symmetric (i2t + t2i)/2; logits are scaled by `clamp(exp(log_temperature), max=100)` not raw `log_temperature.exp()`.

## Running

Notebooks are run interactively (Jupyter). Python 3.9 (`c:\Users\dumon\AppData\Local\Programs\Python\Python39`), Windows. Dependencies in use: `torch`, `torchvision`, `transformers`, `datasets`, `PIL`, `matplotlib`. There is no `requirements.txt` or test suite.

## Windows / DataLoader gotcha

On this Windows setup, `DataLoader(..., num_workers=4)` has crashed mid-training in `clip.ipynb` with "DataLoader worker (pid(s) ...) exited unexpectedly". If you hit this when re-running, set `num_workers=0` (the worker spawn model on Windows requires the `Dataset` class to be importable from a `__main__`-guarded module, which notebooks don't satisfy cleanly).

## When making changes

- If you change a class signature in `modules.py`, also update `clip.ipynb` (which imports from it). `visual_transformer_classification.ipynb` is independent — its inline copies won't be affected.
- Don't unify the two `TransformerEncoder` definitions unless explicitly asked; the MNIST notebook is intentionally self-contained for pedagogy.
