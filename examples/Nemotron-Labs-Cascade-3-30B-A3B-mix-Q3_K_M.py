"""Makes Nemotron-Labs-Cascade-3-30B-A3B-mix-Q3_K_M.gguf from NVIDIA's original model.

    pip install "tenspile>=0.1.1" huggingface_hub
    python Nemotron-Labs-Cascade-3-30B-A3B-mix-Q3_K_M.py

You don't need a GPU or a Hugging Face account. The original is a download of about 63 GB.

To make a mix of your own, change BLOCKS and choose. The importance matrix only suits this model.
"""

import shutil

import tensformats
import tenspile
from huggingface_hub import hf_hub_download, snapshot_download

folder = snapshot_download(
    "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
    revision="382ac0c782af4bf77e1648df08cbfd219b99dcf1",
    local_dir="Nemotron-Labs-Cascade-3-30B-A3B",
)
model = tensformats.open(folder)

# The importance matrix, which tells the smaller formats which numbers matter most.
imatrix = shutil.copyfile(
    hf_hub_download(
        "goldnode/Nemotron-Labs-Cascade-3-30B-A3B-gnde-GGUF", "Nemotron-Labs-Cascade-3-30B-A3B-gnde.imatrix.gguf"
    ),
    "imatrix.gguf",
)

# The blocks (layers) whose experts get 2 bits, where that costs least.
BLOCKS = {
    "down_proj": [10, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51],
    "up_proj": [10, 13, 15, 17, 38, 40, 43, 45, 47, 49, 51],
}


def choose(t):
    part = t.name.removesuffix(".weight").split(".")[-1]
    if part == "lm_head":
        return "Q8_0"
    if ".experts." in t.name and t.block in BLOCKS[part]:
        return "Q2_0"
    return "IQ4_NL"


# Details for the file's header, which programs and websites show. The last two are NVIDIA's own settings for writing.
metadata = {
    "general.name": "Nemotron Labs Cascade 3 30B A3B",
    "general.basename": "Nemotron-Labs-Cascade-3",
    "general.size_label": "30B-A3B",
    "general.license": "other",
    "general.license.name": "openmdw-1.1",
    "general.license.link": "https://openmdw.ai/license/1-1/",
    "general.base_model.count": 1,
    "general.base_model.0.name": "Nemotron Labs Cascade 3 30B A3B",
    "general.base_model.0.organization": "Nvidia",
    "general.base_model.0.repo_url": "https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
    "general.quantized_by": "put your name here",
    "general.sampling.temp": 1.0,
    "general.sampling.top_p": 0.95,
}

tenspile.save(
    model, "Nemotron-Labs-Cascade-3-30B-A3B-mix-Q3_K_M.gguf", choose,
    imatrix=imatrix, file_type="Q3_K_M", metadata=metadata,
)
