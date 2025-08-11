# Minimal Transformer (Annotated Transformer style)

A compact PyTorch implementation of the original Transformer (encoder–decoder) inspired by "The Annotated Transformer."

- Core modules: multi-head attention, feed-forward, embeddings, positional encodings
- Training loop with Adam + warmup schedule + optional label smoothing
- Two runnable demos:
  - Synthetic copy task (no external data)
  - Tiny parallel TSV demo (`data/tiny.tsv`)

## Setup

```
pip install -r requirements.txt
```

Apple Silicon: PyTorch uses MPS automatically when available.

## Run

- Synthetic copy task (fastest):
```
python main.py --task copy --epochs 5 --d_model 256 --layers 2 --heads 4 --d_ff 512 --warmup 400
```

- Tiny TSV parallel data (edit `data/tiny.tsv` to your liking):
```
python main.py --task tiny --tiny_path data/tiny.tsv --epochs 5 --tiny_max_len 24
```

Key flags:
- `--d_model, --layers, --heads, --d_ff`: model size
- `--warmup`: LR warmup steps
- `--smooth`: label smoothing (e.g., 0.1)

## Files
- `main.py`: model + training + data utilities
- `data/tiny.tsv`: toy pairs (tab separated)
- `requirements.txt`: dependencies

## Notes
- For a larger run, move to Colab GPU. The script is self-contained.
- Mirrors the structure and training recipe from the annotated transformer, scaled down for quick demos.
