"""The package must import with nothing but pytest installed (no torch, no
ComfyUI): this is how ComfyUI's loader and tooling see it, and how
tests/conftest.py binds it."""

import importlib
import inspect

import pytest

# id -> (display name, core node, category)
SAMPLERS = {
    "BCVWanAnimateLongVideoSampler": ("Wan Animate Long Video Sampler", "WanAnimateToVideo", "BCVideoNodes/Wan/Animate"),
    "BCVWanAnimate2LongVideoSampler": ("Wan Animate 2 Long Video Sampler", "WanAnimate2ToVideo", "BCVideoNodes/Wan/Animate"),
    "BCVSCAIL2LongVideoSampler": ("SCAIL-2 Long Video Sampler", "WanSCAILToVideo", "BCVideoNodes/SCAIL"),
}

# id -> (display name, category, output names)
PREPROCESS = {
    "BCVPoseDetection": ("Pose Detection", "BCVideoNodes", ("pose_images", "pose_data", "bboxes", "key_frame_body_points")),
    "BCVPoseConfig": ("Pose Config", "BCVideoNodes", ("pose_config",)),
    "BCVSAM3VideoTrack": ("SAM 3.1 Multiplex Video Track", "BCVideoNodes", ("mask",)),
    "BCVSAM3Config": ("SAM 3.1 Multiplex Config", "BCVideoNodes", ("sam3_config",)),
    "BCVFaceCrop": ("Face Crop", "BCVideoNodes", ("face_images", "face_bboxes")),
    "BCVPoseGuard": ("Pose Guard", "BCVideoNodes", ("pose_data", "report", "metrics", "timeline")),
    "BCVMaskGuard": ("Mask Guard", "BCVideoNodes", ("mask", "report", "metrics", "timeline")),
    # the source node's outputs in the source order, then the individual nodes' new ones
    "BCVWanAnimatePreprocess": ("WanAnimate Preprocess", "BCVideoNodes/Wan/Animate",
                                ("pose_images", "face_images", "mask", "pose_data", "bboxes", "key_frame_body_points", "face_bboxes",
                                 "final_mask", "bg_images")),
    "BCVWanAnimatePreprocessGuard": ("WanAnimate Preprocess Guard", "BCVideoNodes/Wan/Animate",
                                     ("mask", "pose_data", "report", "metrics", "timeline")),
    "BCVSCAIL2ColoredMask": ("SCAIL-2 Colored Mask", "BCVideoNodes/SCAIL", ("pose_video_mask", "reference_image_mask")),
    "BCVSCAIL2Preprocess": ("SCAIL-2 Preprocess", "BCVideoNodes/SCAIL",
                            ("pose_video", "pose_video_mask", "reference_image_mask", "reference_images", "mask",
                             "reference_mask", "replacement_mode")),
    "BCVSCAIL2PreprocessGuard": ("SCAIL-2 Preprocess Guard", "BCVideoNodes/SCAIL",
                                 ("pose_video_mask", "reference_image_mask", "report", "metrics", "timeline")),
    # the video input nodes
    "BCVLoadVideo": ("Load Video", "BCVideoNodes/Video", ("images", "audio", "video_info")),
    "BCVGetVideoInfo": ("Get Video Info", "BCVideoNodes/Video",
                        ("audio", "model", "resolution", "orientation", "source_fps", "source_frame_count",
                         "source_duration", "source_width", "source_height", "loaded_fps", "loaded_frame_count",
                         "loaded_duration", "loaded_width", "loaded_height")),
    "BCVLoadReferenceImage": ("Load Reference Image", "BCVideoNodes/Video", ("resized_image", "resized_mask", "source_image",
                                                                             "source_mask")),
    "BCVConformVideo": ("Conform Video", "BCVideoNodes/Video", ("images",)),
}

# id -> (display name, category, output names): the audio-video nodes
AV = {
    "BCVAVClock": ("AV Clock", "BCVideoNodes/Video", ("clock", "out_fps")),
    "BCVAudioMix": ("Audio Mix", "BCVideoNodes/Audio", ("audio",)),
    "BCVSpeechSegments": ("Speech Segments", "BCVideoNodes/Audio", ("speech",)),
    "BCVSpeechQA": ("Speech QA", "BCVideoNodes/Audio", ("report", "metrics")),
    "BCVWanT2VSampler": ("Wan T2V Sampler", "BCVideoNodes/Wan", ("images", "latent")),
    "BCVWanI2VLongVideoSampler": ("Wan I2V Long Video Sampler", "BCVideoNodes/Wan", ("images", "frame_count", "chunk_plan")),
    "BCVFrameInterpolate": ("Frame Interpolate", "BCVideoNodes/Video", ("images",)),
    "BCVFrameResample": ("Frame Resample", "BCVideoNodes/Video", ("images",)),
    "BCVSegmentColorMatch": ("Segment Color Match", "BCVideoNodes/Video", ("images",)),
    "BCVScriptParse": ("Script Parse", "BCVideoNodes/Audio", ("script",)),
    "BCVQwen3TTSVoiceDesign": ("Qwen3-TTS Voice Design", "BCVideoNodes/Audio", ("reference_audio",)),
    "BCVQwen3TTSClone": ("Qwen3-TTS Clone", "BCVideoNodes/Audio", ("voice",)),
    "BCVQwen3TTSCustomVoice": ("Qwen3-TTS Custom Voice", "BCVideoNodes/Audio", ("voice",)),
    "BCVVoxCPM2VoiceDesign": ("VoxCPM2 Voice Design", "BCVideoNodes/Audio", ("reference_audio",)),
    "BCVVoxCPM2Clone": ("VoxCPM2 Clone", "BCVideoNodes/Audio", ("voice",)),
    "BCVBreezyVoiceVoice": ("BreezyVoice Voice", "BCVideoNodes/Audio", ("voice",)),
    "BCVSpeechRouter": ("Speech Router", "BCVideoNodes/Audio", ("speech", "audio")),
    "BCVWanS2VModelLoader": ("Wan S2V Model Loader", "BCVideoNodes/Wan/Audio", ("model",)),
    "BCVWanS2VLongVideoSampler": ("Wan S2V Long Video Sampler", "BCVideoNodes/Wan/Audio",
                                  ("images", "frame_count", "chunk_plan", "av_plan")),
    "BCVBerniniConfig": ("Bernini Config", "BCVideoNodes/Wan/Audio", ("bernini",)),
    "BCVStandInPreprocess": ("Stand-In Preprocess", "BCVideoNodes/Wan/Stand-In", ("stand_in", "reference")),
    "BCVPromptTimeline": ("Prompt Timeline", "BCVideoNodes/Wan", ("positive", "duration", "keyframes")),
    "BCVRVCLoader": ("RVC Loader", "BCVideoNodes/Audio", ("rvc_model",)),
    "BCVRVCConvert": ("RVC Convert", "BCVideoNodes/Audio", ("speech", "audio")),
    "BCVRVCGoldenPack": ("RVC Golden Pack", "BCVideoNodes/Audio", ("dataset_path", "summary")),
    "BCVRVCDatasetPrep": ("RVC Dataset Prep", "BCVideoNodes/Audio", ("dataset",)),
    "BCVRVCTrain": ("RVC Train", "BCVideoNodes/Audio", ("rvc_model",)),
    "BCVSeparateAudio": ("Separate Audio", "BCVideoNodes/Audio", ("vocals", "background")),
    "BCVHunyuanFoleyLoader": ("HunyuanVideo-Foley Loader", "BCVideoNodes/Audio", ("hunyuan_foley",)),
    "BCVHunyuanFoley": ("HunyuanVideo-Foley", "BCVideoNodes/Audio", ("audio",)),
    "BCVLTXFoley": ("LTX Foley", "BCVideoNodes/Audio", ("audio",)),
    "BCVStepAudioEdit": ("Step-Audio-EditX Edit", "BCVideoNodes/Audio", ("speech", "audio")),
    "BCVCoInteractLongVideoSampler": ("CoInteract Long Video Sampler", "BCVideoNodes/Wan/Audio",
                                      ("images", "frame_count", "chunk_plan")),
    "BCVCoInteractConfig": ("CoInteract Config", "BCVideoNodes/Wan/Audio", ("config",)),
    "BCVLoadSpeech": ("Load Speech", "BCVideoNodes/Audio", ("speech", "audio")),
}

# id -> (display name, category, output names): the output nodes that return nothing (the video and
# speech previews and savers)
OUTPUT = {
    "BCVSaveVideo": ("Save Video", "BCVideoNodes/Video", ()),
    "BCVVideoComparer": ("Video Comparer", "BCVideoNodes/Video", ()),
    "BCVSpeechPreview": ("Speech Preview", "BCVideoNodes/Audio", ()),
    "BCVSaveSpeech": ("Save Speech", "BCVideoNodes/Audio", ()),
}

# id -> (display name, category, output names): the diffusion video nodes
VIDEO_DIFFUSION = {
    "BCVKandinskyVideoUpscale": ("Kandinsky Video Upscale", "BCVideoNodes/Video", ("images",)),
}


def test_mappings():
    nodes = importlib.import_module("bcvideonodes")
    assert set(nodes.NODE_CLASS_MAPPINGS) == set(SAMPLERS) | set(PREPROCESS) | set(AV) | set(OUTPUT) | set(VIDEO_DIFFUSION)
    assert set(nodes.NODE_DISPLAY_NAME_MAPPINGS) == set(SAMPLERS) | set(PREPROCESS) | set(AV) | set(OUTPUT) | set(VIDEO_DIFFUSION)
    assert nodes.WEB_DIRECTORY == "./web"


@pytest.mark.parametrize("node_id", sorted(SAMPLERS))
def test_node_contract(node_id):
    nodes = importlib.import_module("bcvideonodes")
    display_name, animate_node, category = SAMPLERS[node_id]
    assert nodes.NODE_DISPLAY_NAME_MAPPINGS[node_id] == display_name

    # the mapping holds every node class: an attribute not all of them have is read by name
    cls = nodes.NODE_CLASS_MAPPINGS[node_id]
    assert cls.__name__ == node_id
    assert getattr(cls, "ANIMATE_NODE") == animate_node
    assert cls.CATEGORY == category
    assert cls.DESCRIPTION
    assert len(cls.RETURN_TYPES) == len(getattr(cls, "RETURN_NAMES")) == 3
    assert callable(getattr(cls, cls.FUNCTION))
    assert inspect.ismethod(cls.INPUT_TYPES)
    # the node-specific inputs are widgets/links the core node also has
    required, optional = getattr(cls, "_animate_inputs")(16384)
    assert required
    assert not (set(required) & set(optional))


@pytest.mark.parametrize("node_id", sorted(PREPROCESS) + sorted(AV))
def test_preprocess_node_contract(node_id):
    nodes = importlib.import_module("bcvideonodes")
    display_name, category, outputs = {**PREPROCESS, **AV}[node_id]
    assert nodes.NODE_DISPLAY_NAME_MAPPINGS[node_id] == display_name

    cls = nodes.NODE_CLASS_MAPPINGS[node_id]
    assert cls.__name__ == node_id
    assert cls.CATEGORY == category
    assert cls.DESCRIPTION
    assert getattr(cls, "RETURN_NAMES") == outputs
    assert len(cls.RETURN_TYPES) == len(getattr(cls, "RETURN_NAMES"))
    assert callable(getattr(cls, cls.FUNCTION))
    assert inspect.ismethod(cls.INPUT_TYPES)


@pytest.mark.parametrize("node_id", sorted(VIDEO_DIFFUSION))
def test_video_diffusion_node_contract(node_id):
    nodes = importlib.import_module("bcvideonodes")
    display_name, category, outputs = VIDEO_DIFFUSION[node_id]
    assert nodes.NODE_DISPLAY_NAME_MAPPINGS[node_id] == display_name

    cls = nodes.NODE_CLASS_MAPPINGS[node_id]
    assert cls.__name__ == node_id
    assert cls.CATEGORY == category
    assert cls.DESCRIPTION
    assert getattr(cls, "RETURN_NAMES") == outputs and cls.RETURN_TYPES == ("IMAGE",)
    assert not getattr(cls, "OUTPUT_NODE", False) and not getattr(cls, "HEAVY_OUTPUTS", ())
    assert callable(getattr(cls, cls.FUNCTION))
    assert inspect.ismethod(cls.INPUT_TYPES)


@pytest.mark.parametrize("node_id", sorted(OUTPUT))
def test_output_node_contract(node_id):
    nodes = importlib.import_module("bcvideonodes")
    display_name, category, outputs = OUTPUT[node_id]
    assert nodes.NODE_DISPLAY_NAME_MAPPINGS[node_id] == display_name

    cls = nodes.NODE_CLASS_MAPPINGS[node_id]
    assert cls.__name__ == node_id
    assert cls.CATEGORY == category
    assert cls.DESCRIPTION
    assert cls.RETURN_TYPES == outputs and getattr(cls, "OUTPUT_NODE") is True
    assert callable(getattr(cls, cls.FUNCTION))
    assert inspect.ismethod(cls.INPUT_TYPES)


def test_module_top_level_has_no_heavy_imports():
    import os
    import types

    root = importlib.import_module("bcvideonodes")
    folder = os.path.join(root.__path__[0], "nodes")
    names = sorted("bcvideonodes.nodes" + ("" if f == "__init__.py" else "." + f[:-3])
                   for f in os.listdir(folder) if f.endswith(".py"))
    for module in [root] + [importlib.import_module(name) for name in names]:
        # pack modules (the root binds `nodes`, nodes/ binds its modules) are not imports
        imported = {name for name, value in vars(module).items() if isinstance(value, types.ModuleType)
                    and value.__name__.split(".")[0] != "bcvideonodes"}
        assert imported <= {"inspect", "logging"}, module.__name__
