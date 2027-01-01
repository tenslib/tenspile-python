# Examples

Each of these makes a GGUF file from an original model, with a mix of formats that was chosen by measuring that model.

```bash
pip install tenspile huggingface_hub
python gemma-4-E2B-it-mix-Q4_K_M.py
```

| Original model | Mixes, smallest first | Download |
|---|---|---|
| [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) | [Q4_K_S](gemma-4-E2B-it-mix-Q4_K_S.py), [Q3_K_M](gemma-4-E2B-it-mix-Q3_K_M.py), [Q4_K_M](gemma-4-E2B-it-mix-Q4_K_M.py) | 10 GB |
| [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | [IQ3_XXS](gemma-4-E4B-it-mix-IQ3_XXS.py), [Q4_K_M](gemma-4-E4B-it-mix-Q4_K_M.py) | 16 GB |
| [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) | [Q3_K_M](gemma-4-12B-it-mix-Q3_K_M.py), [Q4_K_M](gemma-4-12B-it-mix-Q4_K_M.py) | 24 GB |
| [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | [IQ3_XXS](gemma-4-26B-A4B-it-mix-IQ3_XXS.py), [IQ4_XS](gemma-4-26B-A4B-it-mix-IQ4_XS.py), [Q4_K_M](gemma-4-26B-A4B-it-mix-Q4_K_M.py) | 52 GB |
| [nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16) | [Q4_K_S](Nemotron-3.5-Bolt-E2B-mix-Q4_K_S.py), [Q4_K_M](Nemotron-3.5-Bolt-E2B-mix-Q4_K_M.py) | 10 GB |
| [nvidia/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) | [Q3_K_M](Nemotron-Labs-Cascade-3-30B-A3B-mix-Q3_K_M.py), [IQ4_XS](Nemotron-Labs-Cascade-3-30B-A3B-mix-IQ4_XS.py) | 63 GB |

You don't need a GPU or a Hugging Face account. You do need room on your disk for the original and the new file.

- **To make a mix of your own,** change `BLOCKS` and `choose`. The one that's there won't necessarily suit another model, and each importance matrix is only
  for its own model.
- **Put your own name in `metadata`** before you share a file.

## In your browser

[gemma-4-E2B-mix-in-Colab.ipynb](gemma-4-E2B-mix-in-Colab.ipynb) makes the E2B in Google Colab, with nothing to install:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tenslib/tenspile-python/blob/main/examples/gemma-4-E2B-mix-in-Colab.ipynb)
