"""Makes gemma-4-12B-it-mix-Q4_K_M.gguf from Google's original model.

    pip install tenspile huggingface_hub
    python gemma-4-12B-it-mix-Q4_K_M.py

You don't need a GPU or a Hugging Face account. The original is a download of about 24 GB.

To make a mix of your own, change BLOCKS and choose. The importance matrix only suits this model.
"""

import shutil

import tensformats
import tenspile
from huggingface_hub import hf_hub_download, snapshot_download

folder = snapshot_download(
    "google/gemma-4-12B-it",
    revision="43c9d014b231474fa7212dbb48a762566c2b255d",
    local_dir="gemma-4-12B-it",
)
model = tensformats.open(folder)

# The importance matrix, which tells the smaller formats which numbers matter most.
imatrix = shutil.copyfile(
    hf_hub_download("goldnode/gemma-4-12B-it-gnde-GGUF", "gemma-4-12B-it-gnde.imatrix.gguf"),
    "imatrix.gguf",
)

# Which parts of which blocks (layers) get something other than IQ4_XS.
BLOCKS = [
    (range(0, 6), {
        "k_proj": "Q4_K", "v_proj": "Q6_K", "o_proj": "Q5_K", "gate_proj": "Q5_K", "up_proj": "Q6_K",
        "down_proj": "Q5_K",
    }),
    (range(6, 18), {
        "q_proj": "Q4_K", "k_proj": "Q6_K", "v_proj": "Q5_K", "o_proj": "Q5_K", "up_proj": "Q5_K",
        "down_proj": "Q5_K",
    }),
    (range(18, 30), {"k_proj": "Q5_K", "v_proj": "Q6_K", "o_proj": "Q6_K"}),
    (range(30, 42), {"q_proj": "Q4_K", "k_proj": "Q4_K", "v_proj": "Q5_K", "o_proj": "Q4_K", "up_proj": "Q4_K"}),
    (range(42, 48), {"q_proj": "Q4_K", "k_proj": "Q6_K", "v_proj": "Q5_K", "o_proj": "Q5_K", "down_proj": "Q4_K"}),
]


def choose(t):
    part = t.name.removesuffix(".weight").split(".")[-1]
    if part == "embed_tokens":
        return "Q6_K"
    for blocks, formats in BLOCKS:
        if t.block in blocks and part in formats:
            return formats[part]
    return "IQ4_XS"


# Details for the file's header, which programs and websites show.
metadata = {
    "general.name": "Gemma 4 12B It",
    "general.finetune": "it",
    "general.basename": "gemma-4",
    "general.size_label": "12B",
    "general.license": "apache-2.0",
    "general.license.link": "https://ai.google.dev/gemma/docs/gemma_4_license",
    "general.base_model.count": 1,
    "general.base_model.0.name": "Gemma 4 12B It",
    "general.base_model.0.organization": "Google",
    "general.base_model.0.repo_url": "https://huggingface.co/google/gemma-4-12B-it",
    "general.tags": ["any-to-any"],
    "general.quantized_by": "put your name here",
}

tenspile.save(
    model, "gemma-4-12B-it-mix-Q4_K_M.gguf", choose,
    imatrix=imatrix, file_type="Q4_K_M", metadata=metadata,
)
