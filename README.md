# NanoVLM

Small, from-scratch PyTorch implementations of Vision Transformer (ViT) and CLIP. Built to read and learn the papers, not to be a library — the whole thing is three notebooks and one shared module file.

Hyperparameters are scaled down so you can train on a laptop GPU. Comments preserve the paper values.

## What's in here

- `modules.py` — shared building blocks: `PatchEmbedding`, `TransformerEncoder` (with optional causal mask), `MLPHead`, `VisionTransformer`
- `visual_transformer_classification.ipynb` — ViT on MNIST, end to end
- `clip.ipynb` — full CLIP: image + text encoders, symmetric contrastive loss with learnable temperature, training on Flickr30k, zero-shot CIFAR-10, image↔text retrieval
- `clip_eval.ipynb` — extra eval cells you can run after `clip.ipynb` (same kernel)

## Run

```bash
pip install torch torchvision transformers datasets pillow matplotlib
jupyter notebook
```

Open a notebook and run top-to-bottom.

Flickr30k (~4 GB) and CIFAR-10 download on first use. The CLIP notebook uses the real OpenAI BPE tokenizer via `transformers.CLIPTokenizer`.

## Notes

- On Windows, the DataLoader in `clip.ipynb` sometimes crashes with `num_workers > 0`. Set it to `0` if that happens.
- `visual_transformer_classification.ipynb` redefines the modules inline instead of importing from `modules.py` — it's intentionally self-contained for reading.

## References

- Dosovitskiy et al., *An Image is Worth 16x16 Words* (ViT)
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP)
