"""Makes Nemotron-Labs-Cascade-3-30B-A3B-mix-IQ4_XS.gguf from NVIDIA's original model.

    pip install "tenspile>=0.1.1" huggingface_hub
    python Nemotron-Labs-Cascade-3-30B-A3B-mix-IQ4_XS.py

You don't need a GPU or a Hugging Face account. The original is a download of about 63 GB.

To make a mix of your own, change choose. The importance matrix only suits this model.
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


def choose(t):
    return "Q8_0" if t.name == "lm_head.weight" else "IQ4_NL"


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
    model, "Nemotron-Labs-Cascade-3-30B-A3B-mix-IQ4_XS.gguf", choose,
    imatrix=imatrix, file_type="IQ4_XS", metadata=metadata,
)
