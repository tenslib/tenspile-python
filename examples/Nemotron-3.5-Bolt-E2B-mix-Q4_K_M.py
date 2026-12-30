"""Makes Nemotron-3.5-Bolt-E2B-mix-Q4_K_M.gguf from NVIDIA's original model.

    pip install tenspile huggingface_hub
    python Nemotron-3.5-Bolt-E2B-mix-Q4_K_M.py

You don't need a GPU or a Hugging Face account. The original is a download of about 10 GB.

To make a mix of your own, change BLOCKS and choose. The importance matrix only suits this model.
"""

import shutil

import tensformats
import tenspile
from huggingface_hub import hf_hub_download, snapshot_download

folder = snapshot_download(
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
    revision="a72c56a64fbff24246ca8ffb44e7e445c1d08631",
    local_dir="NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
)
model = tensformats.open(folder)

# The importance matrix, which tells the smaller formats which numbers matter most.
imatrix = shutil.copyfile(
    hf_hub_download("goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF", "Nemotron-3.5-Bolt-E2B-gnde.imatrix.gguf"),
    "imatrix.gguf",
)

# Which parts of which blocks (layers) get something other than Q8_0.
BLOCKS = [
    (range(0, 4), {
        "q_proj": "Q6_K", "k_proj": "Q5_K", "v_proj": "Q6_K", "gate_proj": "Q6_K", "up_proj": "Q6_K",
        "per_layer_input_gate": "Q5_K", "per_layer_projection": "Q6_K",
    }),
    (range(4, 13), {"q_proj": "Q6_K"}),
    (range(13, 22), {"gate_proj": "Q6_K"}),
    (range(22, 31), {"q_proj": "Q6_K", "gate_proj": "Q6_K", "up_proj": "Q6_K", "down_proj": "Q6_K"}),
    (range(31, 35), {
        "q_proj": "Q6_K", "gate_proj": "Q6_K", "up_proj": "Q6_K", "down_proj": "Q6_K",
        "per_layer_input_gate": "Q6_K", "per_layer_projection": "Q5_K",
    }),
]


def choose(t):
    part = t.name.removesuffix(".weight").split(".")[-1]
    if part == "embed_tokens":
        return "Q6_K"
    if part == "embed_tokens_per_layer":
        return "IQ4_XS"
    for blocks, formats in BLOCKS:
        if t.block in blocks and part in formats:
            return formats[part]
    return "Q8_0"


# Details for the file's header, which programs and websites show.
metadata = {
    "general.name": "Nemotron 3.5 Bolt E2B",
    "general.basename": "Nemotron-3.5-Bolt",
    "general.size_label": "E2B",
    "general.license": "other",
    "general.license.name": "openmdw-1.1",
    "general.license.link": "https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1",
    "general.base_model.count": 1,
    "general.base_model.0.name": "NVIDIA Nemotron 3.5 Bolt E2B BF16",
    "general.base_model.0.organization": "NVIDIA",
    "general.base_model.0.repo_url": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16",
    "general.quantized_by": "put your name here",
}

tenspile.save(
    model, "Nemotron-3.5-Bolt-E2B-mix-Q4_K_M.gguf", choose,
    imatrix=imatrix, file_type="Q4_K_M", metadata=metadata,
)
