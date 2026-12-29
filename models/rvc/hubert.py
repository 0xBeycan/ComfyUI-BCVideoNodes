# Copyright (c) 2023 liujing04
# Copyright (c) 2023 源文雨
# Copyright (c) 2023 Ftps
# MIT License, see models/rvc/LICENSE.
"""The content features RVC converts: ContentVec (RVC's hubert_base, a HuBERT with a final
projection) through transformers, as RVC-Project/Retrieval-based-Voice-Conversion-WebUI (81eed5e8,
infer/hubert.py) runs it. v2 voices read the last encoder layer (layer 12, `last_hidden_state`,
768-dim); v1 voices layer 9 through the final projection (256-dim). transformers' hidden_states[0]
is the embedding before the first layer, so hidden_states[9] is layer 9: the same numbers fairseq's
output_layer=9 gives.

transformers is imported inside the functions (models/rvc imports torch, numpy and the standard
library only)."""
import torch

# the features' frame: 320 samples at 16 kHz (20 ms), the model's input rate
SAMPLE_RATE = 16000
FEATURE_DIMS = {"v1": 256, "v2": 768}
V1_LAYER = 9
# hubert_base's weights: the release's pytorch_model.bin as safetensors, float16
WEIGHTS = "model_fp16.safetensors"


def feature_frames(samples):
    """The frames HuBERT's convolutional front end (kernels 10, 3, 3, 3, 3, 2, 2; strides 5, 2, 2,
    2, 2, 2, 2) makes of `samples` 16 kHz samples: floor((samples - 400) / 320) + 1, 0 below 400."""
    if samples < 400:
        return 0
    return (samples - 400) // 320 + 1


def load_hubert(folder, dtype):
    """The ContentVec model in `folder` (a transformers folder: config.json and WEIGHTS, RVC's assets/hubert_base) in
    `dtype`, in eval mode on the CPU, with its final projection, as transformers' from_pretrained builds it
    (weights.pretrained). Safetensors only: a folder with only pytorch_model.bin is refused, never unpickled."""
    from torch import nn
    from transformers import HubertModel

    from ..common.tts import weights

    class HubertModelWithFinalProj(HubertModel):
        def __init__(self, config):
            super().__init__(config)
            self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)

    # transformers' HuBERT draws its masked_spec_embed through torch.Tensor while it builds: pretrained keeps the RNG
    return weights.pretrained(HubertModelWithFinalProj, folder, WEIGHTS, dtype)


def extract_features(model, audio, version):
    """[1, frames, 256 or 768] features of 16 kHz mono `audio` ([1, samples], the model's dtype and
    device): v2 the last encoder layer, v1 layer 9 through final_proj. No attention mask: the input is
    never padded."""
    if version not in FEATURE_DIMS:
        raise ValueError(f"unknown RVC version {version!r}; expected one of {', '.join(FEATURE_DIMS)}")
    with torch.no_grad():
        if version == "v1":
            outputs = model(input_values=audio, output_hidden_states=True, return_dict=True)
            return model.final_proj(outputs.hidden_states[V1_LAYER])
        return model(input_values=audio, output_hidden_states=False, return_dict=True).last_hidden_state
