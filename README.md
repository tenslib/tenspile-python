# tenspile

Make GGUF files from Python, with the number format you want for each tensor.

```bash
pip install tenspile
```

```python
import tensformats
import tenspile

model = tensformats.open("my-fine-tune/")      # a model folder from Hugging Face
tenspile.save(model, "mine.gguf", "Q6_K")
```

The file works in any program that reads GGUF. You don't need PyTorch or a GPU.

## Your own mix

Give it a function instead of a format, and it asks you about each tensor:

```python
def choose(t):
    if "embed_tokens" in t.name: return "IQ4_XS"
    if "v_proj" in t.name:       return "Q8_0"
    return "Q6_K"

tenspile.save(model, "mine.gguf", choose)
```

`t` is a tensor from [tensformats](https://github.com/tenslib/tensformats-python), so you can go by its name, its shape, its block (`t.block`), or the
numbers in it (`t.data`, a NumPy array). In a mixture of experts, each block's experts go in the file as one tensor, and you're given the first of them.

To see what you'd get without making the file:

```python
planned = tenspile.plan(model, choose)
print(sum(t.nbytes for t in planned) / 1e9, "GB")
```

[Make your own GGUF](https://github.com/tenslib/tenspile-python/blob/main/docs/make-your-own-gguf.md) goes through it step by step, from looking inside a model to measuring how good your file is.

For real mixes, see the [examples](https://github.com/tenslib/tenspile-python/tree/main/examples). They're for Gemma 4 and
Nemotron models, and one of them runs in your browser with Google Colab.

## Changing the model as it's saved

`change` is a function that gets each tensor just before it's written, and returns its new values. This merges two models:

```python
a = tensformats.open("model-a/")
b = tensformats.open("model-b/")

def merge(t):
    return 0.7 * t.data + 0.3 * b[t.name].data

tenspile.save(a, "merged.gguf", "Q6_K", change=merge)
```

Return `None` to leave a tensor as it is.

## Large models

Tensors are read, converted and written one at a time, so the model can be a lot bigger than your memory. A few models have a single tensor that's
too big to work on comfortably (Gemma 4 E2B has one of 2.3 billion numbers). For those, do some rows at a time:

```python
def merge(t):
    for rows in t.parts():
        yield 0.7 * t[rows] + 0.3 * b[t.name][rows]
```

## Recipe files

If you'd like to keep a mix, or share it, you can write it as a small text file instead of a function:

```text
# mix.recipe
default = Q6_K
token_embd = IQ4_XS
attn_v = Q8_0
ffn_down @ 0-1 = Q8_0
```

```python
tenspile.save(model, "from-recipe.gguf", "mix.recipe")
```

The first line that matches a tensor is used, and `@ 0-1` means only blocks 0 and 1. Recipes use the names tensors have in a GGUF file, without the
`blk.0.` and `.weight` parts. `tenspile.plan` shows you those names.

## All of `save`

| | |
|---|---|
| `model` | an open model, or the path of its folder |
| `path` | the file to write. It only appears once it's complete |
| `formats` | a format, a function, or a recipe file. `tenspile.FORMATS` lists the formats |
| `change=` | a function that gives tensors new values |
| `imatrix=` | an importance matrix file, which makes the smaller formats better. A few formats need one (IQ2_XXS, for example) |
| `metadata=` | details for the file's header, such as `{"general.name": "My model"}` |
| `file_type=` | what programs should call the mix as a whole, such as `"Q4_K_M"`. It's only a label |

- **Small tensors** such as norms always stay F32. A tensor whose rows don't fit a format gets the nearest one that does.
- **Start from the original model.** It won't convert a GGUF file or a model that's already quantised, because quantising twice loses more than it needs
  to.
- **Which models:** the text models tenslib knows, Llama, Qwen, Gemma, Phi and LFM among them. You get a clear error for one it doesn't.

## Licence

Copyright (c) 2026-2027 Nick Reynolds (goldnode) and contributors.

MIT or Apache-2.0, whichever you prefer: [LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE). The wheels also hold the licences of the Rust
libraries inside them (THIRD-PARTY-LICENSES.txt).
