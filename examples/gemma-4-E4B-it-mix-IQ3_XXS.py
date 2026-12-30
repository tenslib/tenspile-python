"""Makes gemma-4-E4B-it-mix-IQ3_XXS.gguf from Google's original model.

    pip install tenspile huggingface_hub
    python gemma-4-E4B-it-mix-IQ3_XXS.py

You don't need a GPU or a Hugging Face account. The original is a download of about 16 GB.

To make a mix of your own, change BLOCKS and choose. The importance matrix only suits this model.
"""

import shutil

import tensformats
import tenspile
from huggingface_hub import hf_hub_download, snapshot_download

folder = snapshot_download(
    "google/gemma-4-E4B-it",
    revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    local_dir="gemma-4-E4B-it",
)
model = tensformats.open(folder)

# The importance matrix, which tells the smaller formats which numbers matter most.
imatrix = shutil.copyfile(
    hf_hub_download("goldnode/gemma-4-E4B-it-gnde-GGUF", "gemma-4-E4B-it-gnde.imatrix.gguf"),
    "imatrix.gguf",
)

# Which parts of which blocks (layers) get something other than IQ4_XS.
BLOCKS = [
    (range(0, 5), {
        "q_proj": "IQ3_XXS", "k_proj": "Q3_K", "v_proj": "IQ3_XXS", "o_proj": "Q3_K", "gate_proj": "Q2_K",
        "up_proj": "Q2_K", "down_proj": "Q2_K", "per_layer_input_gate": "IQ3_XXS", "per_layer_projection": "Q4_K",
    }),
    (range(5, 16), {
        "q_proj": "Q3_K", "v_proj": "Q4_K", "o_proj": "Q4_K", "per_layer_input_gate": "Q8_0",
        "per_layer_projection": "Q5_K",
    }),
    (range(16, 27), {
        "k_proj": "Q5_K", "v_proj": "Q6_K", "o_proj": "Q5_K", "per_layer_input_gate": "Q5_K",
        "per_layer_projection": "Q5_K",
    }),
    (range(27, 37), {"q_proj": "IQ3_XXS", "per_layer_input_gate": "Q5_K", "per_layer_projection": "Q5_K"}),
    (range(37, 42), {"q_proj": "IQ3_XXS", "per_layer_input_gate": "Q4_K", "per_layer_projection": "Q5_K"}),
]


def choose(t):
    part = t.name.removesuffix(".weight").split(".")[-1]
    if part == "embed_tokens":
        return "Q3_K"
    if part == "embed_tokens_per_layer":
        return "Q2_K"
    for blocks, formats in BLOCKS:
        if t.block in blocks and part in formats:
            return formats[part]
    return "IQ4_XS"


# Details for the file's header, which programs and websites show.
metadata = {
    "general.name": "Gemma 4 E4B It",
    "general.basename": "gemma-4",
    "general.finetune": "it",
    "general.size_label": "E4B",
    "general.license": "apache-2.0",
    "general.license.link": "https://ai.google.dev/gemma/docs/gemma_4_license",
    "general.base_model.count": 1,
    "general.base_model.0.name": "Gemma 4 E4B It",
    "general.base_model.0.organization": "Google",
    "general.base_model.0.repo_url": "https://huggingface.co/google/gemma-4-E4B-it",
    "general.quantized_by": "put your name here",
}

tenspile.save(
    model, "gemma-4-E4B-it-mix-IQ3_XXS.gguf", choose,
    imatrix=imatrix, file_type="IQ3_XXS", metadata=metadata,
)
