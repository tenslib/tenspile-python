"""Files made from Python: their formats, their values, and that they are the ``tenspile`` program's."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import tensformats

import tenspile
from conftest import write_imatrix

EMBED, V0, Q0 = (f"model.{n}.weight" for n in ("embed_tokens", "layers.0.self_attn.v_proj", "layers.0.self_attn.q_proj"))


def choose(t):
    if "embed_tokens" in t.name:
        return "IQ4_XS"
    if "v_proj" in t.name:
        return "q8_0"
    return "Q6_K"


RECIPE = "default = Q6_K\ntoken_embd = IQ4_XS\nattn_v = Q8_0\n"


def formats(path: Path) -> dict[str, str]:
    return {t.name: t.format for t in tensformats.open(path)}


def test_one_format(folder: Path, tmp_path: Path):
    model = tensformats.open(folder)
    out = tenspile.save(model, tmp_path / "a.gguf", "Q6_K")
    assert out == tmp_path / "a.gguf"
    made = tensformats.open(out)
    assert made.metadata["general.architecture"] == "llama" and made.metadata["llama.block_count"] == 2
    assert made.metadata["tokenizer.ggml.tokens"][3:5] == ["a", "b"]
    assert {t.format for t in made if len(t.shape) > 1} == {"Q6_K"}
    assert {t.format for t in made if len(t.shape) == 1} == {"F32"}
    np.testing.assert_allclose(made["blk.0.attn_v.weight"].data, model[V0].data, atol=0.1)
    # A path does as well as an open model, and any case.
    tenspile.save(str(folder), str(tmp_path / "b.gguf"), "q6_k")
    assert (tmp_path / "b.gguf").read_bytes() == out.read_bytes()


def test_a_function_and_a_recipe(folder: Path, tmp_path: Path):
    model, asked = tensformats.open(folder), []

    def noting(t):
        asked.append(t)
        return choose(t)

    out = tenspile.save(model, tmp_path / "a.gguf", noting)
    got = formats(out)
    assert (got["token_embd.weight"], got["blk.1.attn_v.weight"], got["blk.1.attn_q.weight"]) == ("IQ4_XS", "Q8_0", "Q6_K")
    # It is given the model's own tensors, once each, and not those that stay F32.
    assert all(t is model[t.name] for t in asked) and len({t.name for t in asked}) == len(asked) == 16
    recipe = tmp_path / "mix.recipe"
    recipe.write_text(RECIPE)
    for given in [recipe, str(recipe)]:
        tenspile.save(model, tmp_path / "b.gguf", given)
        assert (tmp_path / "b.gguf").read_bytes() == out.read_bytes()


def test_plan_is_what_save_writes(folder: Path, tmp_path: Path):
    model = tensformats.open(folder)
    planned = tenspile.plan(model, choose)
    made = tensformats.open(tenspile.save(model, tmp_path / "a.gguf", choose))
    assert [(p.name, p.shape, p.format, p.nbytes) for p in planned] == [(t.name, t.shape, t.format, t.nbytes) for t in made]
    sources = {p.name: p.source for p in planned}
    assert (sources["blk.0.attn_v.weight"], sources["blk.0.attn_norm.weight"]) == (V0, None)


def test_a_merge_done_three_ways(folder: Path, other: Path, tmp_path: Path):
    a, b = tensformats.open(folder), tensformats.open(other)

    def whole(t):
        return 0.7 * t.data + 0.3 * b[t.name].data

    def in_parts(t):
        for rows in t.parts(5000):
            yield 0.7 * t[rows] + 0.3 * b[t.name][rows]

    files = [tenspile.save(a, tmp_path / f"{f.__name__}.gguf", "F32", change=f) for f in (whole, in_parts)]
    for t in a.tensors:
        t.data = whole(t)
    files.append(tenspile.save(a, tmp_path / "loop.gguf", "F32"))
    assert len({f.read_bytes() for f in files}) == 1
    wanted = 0.7 * tensformats.open(folder)[V0].data + 0.3 * b[V0].data
    np.testing.assert_array_equal(tensformats.open(files[0])["blk.0.attn_v.weight"].data, wanted)


def test_change(folder: Path, tmp_path: Path, monkeypatch):
    model = tensformats.open(folder)
    model[V0].data = model[V0].data * 2
    seen = []

    def change(t):
        seen.append(t.name)
        return t.data * 3 if t.name == EMBED else None

    out = tenspile.save(model, tmp_path / "a.gguf", "F32", change=change)
    assert sorted(seen) == sorted(t.name for t in model)
    made, original = tensformats.open(out), tensformats.open(folder)
    np.testing.assert_array_equal(made["token_embd.weight"].data, original[EMBED].data * 3)
    np.testing.assert_array_equal(made["blk.0.attn_v.weight"].data, original[V0].data * 2)
    np.testing.assert_array_equal(made["output.weight"].data, original["lm_head.weight"].data)
    # Large new values go through a file, which is gone afterwards.
    monkeypatch.setattr(tenspile, "_IN_MEMORY", 0)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    again = tenspile.save(model, tmp_path / "b.gguf", "F32", change=change)
    assert again.read_bytes() == out.read_bytes()
    assert list((tmp_path / "cache" / "tensformats").iterdir()) == []


def test_a_change_that_fails_leaves_no_file(folder: Path, tmp_path: Path):
    model = tensformats.open(folder)

    def broken(t):
        raise RuntimeError("no good")

    for change, error, words in [
        (broken, RuntimeError, "no good"),
        (lambda t: t.data[:1], ValueError, "shape"),
        (lambda t: (t.data[:1] for _ in range(1)) if t.name == EMBED else None, ValueError, "rows"),
        (lambda t: "text", ValueError, "shape"),
    ]:
        with pytest.raises(error, match=words):
            tenspile.save(model, tmp_path / "a.gguf", "Q8_0", change=change)
        assert not [f for f in tmp_path.iterdir() if "a.gguf" in f.name]


def test_metadata(folder: Path, tmp_path: Path):
    keys = {
        "general.name": "Mine", "general.base_model.count": 1, "general.tags": ["a", "b"],
        "general.sampling.temp": 1.0, "general.sampling.top_p": 0.95,
    }
    made = tensformats.open(tenspile.save(folder, tmp_path / "a.gguf", "F16", metadata=keys))
    assert {k: made.metadata[k] for k in keys} == keys | {"general.sampling.top_p": pytest.approx(0.95)}
    # A number given with decimals is stored as one (GGUF's type 6, float32), a whole one too.
    header = (tmp_path / "a.gguf").read_bytes()
    assert b"general.sampling.temp" + struct.pack("<If", 6, 1) in header
    with pytest.raises(tenspile.TenspileError, match="descriptive"):
        tenspile.save(folder, tmp_path / "b.gguf", "F16", metadata={"general.architecture": "x"})
    with pytest.raises(TypeError, match="general.name"):
        tenspile.save(folder, tmp_path / "b.gguf", "F16", metadata={"general.name": object()})


def test_an_importance_matrix(folder: Path, tmp_path: Path):
    """A matrix changes the tensors it covers and no others; its directions, if it has them, those of its directions."""
    plain = write_imatrix(tmp_path / "plain.imatrix.gguf", directions=False)
    directed = write_imatrix(tmp_path / "directed.imatrix.gguf", directions=True)
    for name in ("IQ4_NL", "Q2_0"):
        files = [
            tensformats.open(tenspile.save(folder, tmp_path / f"{name}-{i}.gguf", name, imatrix=matrix))
            for i, matrix in enumerate((None, plain, directed))
        ]

        def differ(a, b):
            return {t.name for t in a if not np.array_equal(t.data, b[t.name].data)}

        assert differ(files[0], files[1]) == {"blk.0.attn_q.weight", "blk.0.ffn_up.weight"}
        assert differ(files[1], files[2]) == {"blk.0.attn_q.weight"}


def test_file_type(folder: Path, tmp_path: Path):
    made = tensformats.open(tenspile.save(folder, tmp_path / "a.gguf", choose, file_type="Q4_K_M"))
    assert made.metadata["general.file_type"] == 15
    recipe = tmp_path / "mix.recipe"
    recipe.write_text("file_type = Q4_K_M\n" + RECIPE)
    assert (tmp_path / "a.gguf").read_bytes() == tenspile.save(folder, tmp_path / "b.gguf", recipe).read_bytes()
    assert "general.file_type" not in tensformats.open(tenspile.save(folder, tmp_path / "c.gguf", choose)).metadata
    with pytest.raises(tenspile.TenspileError, match="Q9_Z"):
        tenspile.save(folder, tmp_path / "d.gguf", choose, file_type="Q9_Z")


def test_what_is_refused(folder: Path, tmp_path: Path):
    out = tmp_path / "x.gguf"
    with pytest.raises(tenspile.TenspileError, match="FORMATS"):
        tenspile.save(folder, out, "Q9_Z")
    with pytest.raises(tenspile.TenspileError, match="Q9_Z"):
        tenspile.save(folder, out, lambda t: "Q9_Z")
    with pytest.raises(TypeError, match="None"):
        tenspile.save(folder, out, lambda t: None)
    with pytest.raises(TypeError, match="recipe"):
        tenspile.save(folder, out, 7)
    with pytest.raises(tenspile.TenspileError, match="importance matrix"):
        tenspile.save(folder, out, "IQ2_XXS")
    with pytest.raises(FileNotFoundError):
        tenspile.save(tmp_path / "nothing", out, "Q8_0")
    with pytest.raises(FileNotFoundError):
        tenspile.save(folder, out, "Q8_0", imatrix=tmp_path / "nothing")
    # Quantising what is quantised already.
    made = tenspile.save(folder, tmp_path / "made.gguf", "Q8_0")
    with pytest.raises(tenspile.TenspileError, match="already converted"):
        tenspile.save(made, out, "Q4_K")
    with pytest.raises(tenspile.TenspileError, match="folder"):
        tenspile.save(folder / "model.safetensors", out, "Q4_K")
    assert not out.exists()


def test_the_program_makes_the_same_files(folder: Path, tmp_path: Path):
    program = os.environ.get("TENSPILE_TEST_BINARY")
    if not program:
        pytest.skip("TENSPILE_TEST_BINARY is not set")
    published = os.environ.get("TENSPILE_TEST_MODEL")
    for model in [folder, Path(published)] if published else [folder]:
        for formats, text in [("Q4_K", "default = Q4_K"), (choose, RECIPE)]:
            recipe = tmp_path / "mix.recipe"
            recipe.write_text(text)
            theirs = tmp_path / "program.gguf"
            subprocess.run([program, "make", recipe, model, theirs, "--meta", "general.name=Mine"], check=True)
            ours = tenspile.save(model, tmp_path / "python.gguf", formats, metadata={"general.name": "Mine"})
            assert ours.read_bytes() == theirs.read_bytes()


def test_the_readmes_examples(folder: Path, other: Path, tmp_path: Path, monkeypatch):
    """Every Python block of README.md, run in order as one script, on two small models with the names it uses."""
    text = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    folder.rename(tmp_path / "my-fine-tune")
    shutil.copytree(tmp_path / "my-fine-tune", tmp_path / "model-a")
    monkeypatch.chdir(tmp_path)
    Path("mix.recipe").write_text(text.split("```text\n")[1].split("```")[0])
    names: dict = {}
    blocks = [part.split("```")[0] for part in text.split("```python\n")[1:]]
    for block in blocks:
        exec(block, names)
    assert len(blocks) == 6 and names["merge"](names["a"][V0]) is not None
    assert Path("mine.gguf").is_file() and Path("merged.gguf").is_file()
    made = formats(Path("from-recipe.gguf"))
    assert [made[f"blk.0.{n}.weight"] for n in ("attn_v", "ffn_down", "attn_q")] == ["Q8_0", "Q8_0", "Q6_K"]
