# Make your own GGUF

Models are published as large files, with every number stored in 16 bits. Most people run a GGUF file made from that, where the numbers have been squeezed into
4 or so. This page makes one: first the ordinary way, then with a mix of formats you choose yourself by measuring, and at the end you chat with it.

It uses four small packages that fit together. `tensformats` opens models, `tensmath` squeezes numbers, `tenspile` writes the file, and `tensrun` runs it.

**You'll need** `pip install tenspile tensmath tensrun`, and about 4 GB of space. You don't need a graphics card. The model is a small one, so making a file
takes a few seconds, and testing it a little longer.

## 1. Get the original

```python
import tensformats
import tensrun

folder = tensrun.pull("Qwen/Qwen3.5-0.8B")      # 1.8 GB
model = tensformats.open(folder)
print(len(model.tensors), "tensors,", round(sum(t.nbytes for t in model.tensors) / 1e9, 2), "GB")
```

A tensor is a table of numbers, and a model is a few hundred of them. Opening it only reads the list, so it takes no time and hardly any memory.

## 2. Look inside

Every block (or layer) of the model has much the same parts, so add them up by part:

```python
from collections import Counter

def part(t):
    """What a tensor is, without which block it's in: q_proj, down_proj, embed_tokens and so on."""
    return t.name.removesuffix(".weight").split(".")[-1]

sizes = Counter()
for t in model.tensors:
    if "visual" not in t.name:      # this model can see as well, and a GGUF keeps that in a file of its own
        sizes[part(t)] += t.nbytes
for name, size in sizes.most_common(10):
    print(f"{name:<14} {size / 1e6:5.0f} MB")
```

`embed_tokens` is the table of words, and most of the rest do the thinking. Three of them, `up_proj`, `gate_proj` and `down_proj`, together take up about as
much as the word table.

## 3. What squeezing costs

Each format stores numbers in fewer bits, and gives back something close to what went in. `tensmath` does it both ways, so you can see how close:

```python
import numpy as np
import tensmath

def loss(t, format):
    """How far a tensor is from itself after being squeezed, as a percentage."""
    before = t.data
    after = tensmath.dequantize(tensmath.quantize(before, format), format)
    return 100 * float(np.linalg.norm(after - before) / np.linalg.norm(before))

one = next(t for t in model.tensors if t.name.endswith("layers.10.mlp.down_proj.weight"))
for format in ["Q8_0", "Q6_K", "Q5_K", "Q4_K", "IQ4_XS", "Q3_K", "Q2_K"]:
    squeezed = tensmath.quantize(one.data, format)
    print(f"{format:<7} {8 * squeezed.nbytes / one.data.size:4.1f} bits a number, {loss(one, format):5.2f}% off")
```

Each bit you take away roughly doubles the error. That's why 4 to 6 bits is where most people settle.

## 4. The ordinary way

`plan` tells you what you'd get, without making anything:

```python
import tenspile

def megabytes(formats):
    return round(sum(t.nbytes for t in tenspile.plan(model, formats)) / 1e6)

for format in ["Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K"]:
    print(f"{format:<5} {megabytes(format)} MB")
```

And `save` makes it:

```python
tenspile.save(model, "plain.gguf", "Q4_K")
print(tensrun.run("plain.gguf", "What is the capital of France? One word.", thinking=False, temperature=0))
```

That's a whole GGUF file, and it works in any program that reads them.

## 5. How good is it?

What matters is whether the small file still says what the original would. So go through a text, stop at a few hundred places, and ask both for the next word.
The more often they agree, the better the file:

```python
import json
import urllib.request
from pathlib import Path

book = Path("alice.txt")
if not book.exists():
    urllib.request.urlretrieve("https://www.gutenberg.org/cache/epub/11/pg11.txt", book)
text = book.read_text(encoding="utf-8-sig").split("***")[2][3000:9000]

def next_words(name, places=300):
    """The word the model would write next, at each of a number of places in the text."""
    opened = tensrun.load(name)
    tokens = opened.tokenizer.encode(text, add_special=False)
    words = []
    with opened.serve(port=0) as server:
        for place in range(20, 20 + places):
            asked = {"prompt": opened.tokenizer.decode(tokens[:place]), "max_tokens": 1, "temperature": 0}
            request = urllib.request.Request(server.url + "/v1/completions", json.dumps(asked).encode(), {"Content-Type": "application/json"})
            words.append(json.load(urllib.request.urlopen(request))["choices"][0]["text"])
    tensrun.unload()      # so that the file can be written again: Windows won't allow it while a model is open
    return words

original = next_words(folder)

def score(formats):
    """How often a file made like this picks the same next word as the original."""
    tenspile.save(model, "try.gguf", formats)
    same = sum(a == b for a, b in zip(original, next_words("try.gguf")))
    return same / len(original)

for format in ["Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K"]:
    print(f"{format:<5} {megabytes(format):>4} MB  {score(format):.0%} the same")
```

It goes through the model's own server, because carrying on a plain piece of text, with no chat around it, is something only the server offers.

With 300 places, a difference of two or three percent is chance. Use more for a finer comparison. And notice how the last step costs far more than the others:
so 3 bits is for when nothing else fits.

The number depends on the text as much as on the file, so only compare numbers from the same text, and use one like what you'll really give it.

## 6. Which parts mind most?

One format for everything is the simple choice, but the parts aren't all alike. Squeeze one of them hard, leave the rest alone, and see what it costs:

```python
def only(name):
    return lambda t: "Q3_K" if part(t) == name else "Q8_0"

everything = megabytes("Q8_0")
for name in ["embed_tokens", "up_proj", "down_proj", "out_proj", "v_proj"]:
    print(f"{name:<13} saves {everything - megabytes(only(name)):>3} MB, and then {score(only(name)):.0%} are the same")
```

Look at what you save for what you lose. Squeezing `v_proj` is a bad bargain: it's tiny, so there's nothing to gain and something to lose. The word table is the
best one, because it's so big.

## 7. Your own mix

Instead of a format, give `save` a function. It's called with each tensor, and says which format that one gets. This one is kind to the small parts that mind,
keeps the word table in between, and squeezes the rest:

```python
SMALL = {"q_proj", "k_proj", "v_proj", "o_proj", "out_proj"}

def choose(t):
    if part(t) in SMALL:
        return "Q6_K"
    if part(t) == "embed_tokens":
        return "Q5_K"
    return "Q4_K"

print(megabytes(choose), "MB,", f"{score(choose):.0%} the same")
tenspile.save(model, "mix.gguf", choose, metadata={"general.name": "Qwen3.5 0.8B, my mix"})
print(tensrun.run("mix.gguf", "Name a fruit. One word.", thinking=False, temperature=0))
```

It comes out between `Q4_K` and `Q5_K`, in size and in quality. That's useful if it has to fit somewhere, but it's not a free lunch, and I tried about a dozen
mixes of this model without finding one. Good ones exist: the mixes in the [examples](../examples/README.md) beat the ordinary files of their size, but it took
a lot more measuring than this to find them, block by block.

## Going further

- **An importance matrix** tells the squeezing which numbers matter most. Pass it as `imatrix=`, and only use one made for the same model. Many GGUF
  repositories have one, with `imatrix` in the name. It matters most at 3 bits and below, and a few formats can't do without.
- **Keep your mix** as a small text file that you can share: see [recipe files](../README.md#recipe-files).
- **Change the model as you save it,** for example to merge two: see [changing the model](../README.md#changing-the-model-as-its-saved).
- **See real mixes** in the [examples](../examples/README.md). Theirs were chosen by measuring hundreds of combinations.
- **Always start from the original.** Squeezing something that's already been squeezed loses much more.

## The whole program

Give it a model's name on Hugging Face, and it makes the mix above and tries it.

```python
import sys

import tensformats
import tenspile
import tensrun

SMALL = {"q_proj", "k_proj", "v_proj", "o_proj", "out_proj"}


def choose(t):
    part = t.name.removesuffix(".weight").split(".")[-1]
    if part in SMALL:
        return "Q6_K"
    if part == "embed_tokens":
        return "Q5_K"
    return "Q4_K"


name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-0.8B"
short = name.split("/")[-1]
model = tensformats.open(tensrun.pull(name))
print("Making a file of about", round(sum(t.nbytes for t in tenspile.plan(model, choose)) / 1e6), "MB")
tenspile.save(model, f"{short}-my-mix.gguf", choose, metadata={"general.name": f"{short}, my mix"})
print(tensrun.run(f"{short}-my-mix.gguf", "Say hello, and tell me what you are.", max_tokens=200, thinking=False))
```
