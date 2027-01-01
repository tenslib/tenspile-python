"""What the tests share: a small Llama written here, so that no published file is needed.

Two environment variables add tests, which are skipped without them: ``TENSPILE_TEST_BINARY``, the ``tenspile`` program, whose
files must be the same as this package's, and ``TENSPILE_TEST_MODEL``, a published model's folder to compare them on as
well as on the small one.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

BLOCKS = 2
WIDTH = 256


def vocabulary() -> bytes:
    """A tokenizer.model of 32 pieces: each is field 1 of the message, with its text (1), score (2) and type (3: 2
    unknown, 3 control, 1 normal)."""
    out = b""
    for i in range(32):
        text = {0: b"<unk>", 1: b"<s>", 2: b"</s>"}.get(i, bytes([ord("a") + i - 3]))
        piece = b"\x0a" + bytes([len(text)]) + text + b"\x15" + struct.pack("<f", -i) + b"\x18" + bytes([{0: 2, 1: 3, 2: 3}.get(i, 1)])
        out += b"\x0a" + bytes([len(piece)]) + piece
    return out


def write_model(root: Path, seed: int) -> dict[str, np.ndarray]:
    """A two-block Llama of BF16 weights in the new folder ``root``; returns the weights."""
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": WIDTH, "intermediate_size": WIDTH,
        "num_hidden_layers": BLOCKS, "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 32,
        "rms_norm_eps": 1e-5, "max_position_embeddings": 128, "rope_theta": 10000.0, "tie_word_embeddings": False,
    }))
    (root / "tokenizer.model").write_bytes(vocabulary())
    shapes = {"model.embed_tokens": (32, WIDTH), "lm_head": (32, WIDTH), "model.norm": (WIDTH,)}
    for n in range(BLOCKS):
        shapes |= {f"model.layers.{n}.{norm}": (WIDTH,) for norm in ("input_layernorm", "post_attention_layernorm")}
        shapes |= {f"model.layers.{n}.self_attn.{k}_proj": (WIDTH, WIDTH) for k in "qkvo"}
        shapes |= {f"model.layers.{n}.mlp.{k}_proj": (WIDTH, WIDTH) for k in ("gate", "down", "up")}
    rng, weights, header, body = np.random.default_rng(seed), {}, {}, b""
    for name, shape in shapes.items():
        bits = rng.standard_normal(shape, dtype=np.float32).view(np.uint32) >> 16
        data = bits.astype("<u2").tobytes()
        weights[f"{name}.weight"] = (bits << 16).view(np.float32)
        header[f"{name}.weight"] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(body), len(body) + len(data)]}
        body += data
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + body)
    return weights


def write_imatrix(path: Path, directions: bool) -> Path:
    """An importance matrix for the first block's queries and ``up`` matrix of ``write_model``'s Llama, as llama-imatrix
    writes one; with ``directions``, also how the queries' inputs move together (two directions a column)."""
    importance = np.linspace(0.5, 4.5, WIDTH, dtype="<f4")
    tensors = []
    for name, scale in (("attn_q", 1), ("ffn_up", 2)):
        tensors.append((f"blk.0.{name}.weight.in_sum2", (WIDTH, 1), 0, (importance * scale).tobytes()))
        tensors.append((f"blk.0.{name}.weight.counts", (1, 1), 0, struct.pack("<f", 1)))
    if directions:
        columns = np.tile(np.array([0.25, 0.75, 0.25], "<f2"), (WIDTH, 1))
        columns[::2, 1] *= -1
        tensors.append(("blk.0.attn_q.weight.in_directions", (3, WIDTH), 1, columns.tobytes()))

    def text(s: str) -> bytes:
        return struct.pack("<Q", len(s)) + s.encode()

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 3)
    header += text("imatrix.datasets") + struct.pack("<IIQ", 9, 8, 1) + text("a text")
    header += text("imatrix.chunk_count") + struct.pack("<II", 4, 1) + text("imatrix.chunk_size") + struct.pack("<II", 4, 512)
    body = b""
    for name, shape, kind, data in tensors:
        header += text(name) + struct.pack("<IQQIQ", 2, *shape, kind, len(body))
        body += data + b"\0" * (-len(data) % 32)
    path.write_bytes(header + b"\0" * (-len(header) % 32) + body)
    return path


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    write_model(tmp_path / "model-a", 0)
    return tmp_path / "model-a"


@pytest.fixture
def other(tmp_path: Path) -> Path:
    """A second model of the same shape, to merge with the first."""
    write_model(tmp_path / "model-b", 1)
    return tmp_path / "model-b"
