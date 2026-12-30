"""Makes gemma-4-26B-A4B-it-mix-IQ4_XS.gguf from Google's original model.

    pip install tenspile huggingface_hub
    python gemma-4-26B-A4B-it-mix-IQ4_XS.py

You don't need a GPU or a Hugging Face account. The original is a download of about 52 GB.

To make a mix of your own, change BLOCKS and choose. The importance matrix only suits this model.
"""

import shutil

import tensformats
import tenspile
from huggingface_hub import hf_hub_download, snapshot_download

folder = snapshot_download(
    "google/gemma-4-26B-A4B-it",
    revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
    local_dir="gemma-4-26B-A4B-it",
)
model = tensformats.open(folder)

# The importance matrix, which tells the smaller formats which numbers matter most.
imatrix = shutil.copyfile(
    hf_hub_download("goldnode/gemma-4-26B-A4B-it-gnde-GGUF", "gemma-4-26B-A4B-it-gnde.imatrix.gguf"),
    "imatrix.gguf",
)

# Which parts of which blocks (layers) get something other than Q6_K.
BLOCKS = [
    (range(0, 3), {
        "q_proj": "IQ4_XS", "k_proj": "Q4_K", "up_proj": "IQ4_XS", "down_proj": "Q5_1",
        "experts.gate_up_proj": "IQ4_XS", "experts.down_proj": "Q5_1",
    }),
    (range(3, 11), {
        "k_proj": "Q8_0", "v_proj": "Q5_K", "down_proj": "Q5_1", "experts.gate_up_proj": "IQ4_XS",
        "experts.down_proj": "IQ4_NL",
    }),
    (range(11, 19), {
        "k_proj": "Q5_K", "v_proj": "Q8_0", "o_proj": "Q8_0", "down_proj": "Q8_0",
        "experts.gate_up_proj": "IQ3_XXS", "experts.down_proj": "IQ4_NL",
    }),
    (range(19, 27), {
        "k_proj": "Q4_K", "v_proj": "Q8_0", "gate_proj": "Q5_K", "up_proj": "Q8_0", "down_proj": "Q5_1",
        "experts.gate_up_proj": "IQ3_XXS", "experts.down_proj": "IQ4_NL",
    }),
    (range(27, 30), {
        "q_proj": "Q4_K", "k_proj": "Q8_0", "v_proj": "Q8_0", "o_proj": "Q8_0", "gate_proj": "Q8_0",
        "up_proj": "Q8_0", "down_proj": "Q8_0", "experts.gate_up_proj": "IQ4_XS", "experts.down_proj": "IQ4_NL",
    }),
]


def choose(t):
    part = t.name.removesuffix(".weight").split(".")[-1]
    if ".experts." in t.name:
        part = "experts." + part
    for blocks, formats in BLOCKS:
        if t.block in blocks and part in formats:
            return formats[part]
    return "Q6_K"


# Details for the file's header, which programs and websites show.
metadata = {
    "general.name": "Gemma 4 26B A4B It",
    "general.basename": "gemma-4",
    "general.finetune": "it",
    "general.size_label": "26B-A4B",
    "general.license": "apache-2.0",
    "general.license.link": "https://ai.google.dev/gemma/docs/gemma_4_license",
    "general.base_model.count": 1,
    "general.base_model.0.name": "Gemma 4 26B A4B It",
    "general.base_model.0.organization": "Google",
    "general.base_model.0.repo_url": "https://huggingface.co/google/gemma-4-26B-A4B-it",
    "general.quantized_by": "put your name here",
}

tenspile.save(
    model, "gemma-4-26B-A4B-it-mix-IQ4_XS.gguf", choose,
    imatrix=imatrix, file_type="IQ4_XS", metadata=metadata,
)
