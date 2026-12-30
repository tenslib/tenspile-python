"""Makes gemma-4-E2B-it-mix-Q4_K_S.gguf from Google's original model.

    pip install tenspile huggingface_hub
    python gemma-4-E2B-it-mix-Q4_K_S.py

You don't need a GPU or a Hugging Face account. The original is a download of about 10 GB.

To make a mix of your own, change BLOCKS and choose. The importance matrix only suits this model.
"""

import shutil

import tensformats
import tenspile
from huggingface_hub import hf_hub_download, snapshot_download

folder = snapshot_download(
    "google/gemma-4-E2B-it",
    revision="4adf15748de9e1a0097b6274cee9c15836c41c37",
    local_dir="gemma-4-E2B-it",
)
model = tensformats.open(folder)

# The importance matrix, which tells the smaller formats which numbers matter most.
imatrix = shutil.copyfile(
    hf_hub_download("goldnode/gemma-4-E2B-it-gnde-GGUF", "gemma-4-E2B-it-gnde.imatrix.gguf"),
    "imatrix.gguf",
)

# Which parts of which blocks (layers) get something other than Q5_K.
BLOCKS = [
    (range(0, 4), {"q_proj": "Q4_K", "v_proj": "Q6_K", "per_layer_projection": "Q6_K"}),
    (range(4, 13), {
        "k_proj": "Q6_K", "v_proj": "Q8_0", "o_proj": "Q6_K", "down_proj": "Q6_K", "per_layer_input_gate": "Q6_K",
        "per_layer_projection": "Q8_0",
    }),
    (range(13, 22), {
        "k_proj": "Q8_0", "v_proj": "Q8_0", "o_proj": "Q6_K", "gate_proj": "Q4_K", "per_layer_input_gate": "Q6_K",
        "per_layer_projection": "Q8_0",
    }),
    (range(22, 31), {
        "q_proj": "IQ4_XS", "gate_proj": "IQ4_XS", "up_proj": "IQ4_XS", "down_proj": "IQ4_XS",
        "per_layer_input_gate": "Q6_K",
    }),
    (range(31, 35), {
        "q_proj": "IQ4_XS", "o_proj": "Q4_K", "gate_proj": "IQ4_XS", "up_proj": "IQ4_XS", "down_proj": "IQ4_XS",
        "per_layer_input_gate": "Q6_K",
    }),
]


def choose(t):
    part = t.name.removesuffix(".weight").split(".")[-1]
    if part == "embed_tokens":
        return "Q4_K"
    if part == "embed_tokens_per_layer":
        return "Q3_K"
    for blocks, formats in BLOCKS:
        if t.block in blocks and part in formats:
            return formats[part]
    return "Q5_K"


# Details for the file's header, which programs and websites show.
metadata = {
    "general.name": "Gemma 4 E2B It",
    "general.basename": "gemma-4",
    "general.finetune": "it",
    "general.size_label": "E2B",
    "general.license": "apache-2.0",
    "general.license.link": "https://ai.google.dev/gemma/docs/gemma_4_license",
    "general.base_model.count": 1,
    "general.base_model.0.name": "Gemma 4 E2B It",
    "general.base_model.0.organization": "Google",
    "general.base_model.0.repo_url": "https://huggingface.co/google/gemma-4-E2B-it",
    "general.quantized_by": "put your name here",
}

tenspile.save(
    model, "gemma-4-E2B-it-mix-Q4_K_S.gguf", choose,
    imatrix=imatrix, file_type="Q4_K_S", metadata=metadata,
)
