"""Registration only: the pack's nodes, as ComfyUI lists them."""
from .nodes.sampler import BCVWanAnimate2LongVideoSampler, BCVWanAnimateLongVideoSampler, BCVSCAIL2LongVideoSampler
from .nodes.pose import BCVPoseConfig, BCVPoseDetection
from .nodes.sam3_1_multiplex import BCVSAM3Config, BCVSAM3VideoTrack
from .nodes.face import BCVFaceCrop
from .nodes.guard import BCVMaskGuard, BCVPoseGuard
from .nodes.preprocess import BCVWanAnimatePreprocess, BCVWanAnimatePreprocessGuard
from .nodes.scail2 import BCVSCAIL2ColoredMask, BCVSCAIL2Preprocess, BCVSCAIL2PreprocessGuard
from .nodes.video_input import BCVConformVideo, BCVGetVideoInfo, BCVLoadReferenceImage, BCVLoadVideo, register_plan_route
from .nodes.video_output import BCVPreviewVideo, BCVSaveVideo, BCVVideoComparer
from .nodes.flashvsr_plus import BCVFlashVSRPlusOptions, BCVFlashVSRPlusUpscale
from .nodes.kandinsky_vsr import BCVKandinskyVideoUpscale
from .nodes.av import BCVAVClock
from .nodes.audio import BCVAudioMix, BCVSpeechQA, BCVSpeechSegments
from .nodes.interpolation import BCVFrameInterpolate, BCVFrameResample
from .nodes.tts import (BCVIndexTTSClone, BCVIndexTTSOptions, BCVQwen3TTSClone, BCVQwen3TTSCustomVoice,
                        BCVQwen3TTSOptions, BCVQwen3TTSVoiceDesign, BCVScriptParse, BCVSpeechRouter, BCVVoxCPM2Clone,
                        BCVVoxCPM2Options, BCVVoxCPM2VoiceDesign, BCVZonos3Clone, BCVZonos3Options, BCVZonos3Voice,
                        BCVZonos3VoiceDesign)
from .nodes.tts_lora import BCVTTSLoRA
from .nodes.voice import (BCVRVCConvert, BCVRVCDatasetPrep, BCVRVCGoldenPack, BCVRVCLoader, BCVRVCTrain,
                          BCVSeedVCConvert, BCVSeparateAudio, BCVSpeechGate)
from .nodes.speech_edit import BCVZonos3SpeechEdit
from .nodes.speech_io import BCVLoadSpeech, BCVSaveSpeech, BCVSpeechPreview
from .nodes.sigmas import BCVDynamicSigmas
from .nodes.color_match import BCVColorMatch
from .nodes.unused_outputs import register_link_stamp
from .nodes.full_clear import register_full_clear_hook

NODE_CLASS_MAPPINGS = {
    "BCVWanAnimateLongVideoSampler": BCVWanAnimateLongVideoSampler,
    "BCVWanAnimate2LongVideoSampler": BCVWanAnimate2LongVideoSampler,
    "BCVPoseDetection": BCVPoseDetection,
    "BCVPoseConfig": BCVPoseConfig,
    "BCVSAM3VideoTrack": BCVSAM3VideoTrack,
    "BCVSAM3Config": BCVSAM3Config,
    "BCVFaceCrop": BCVFaceCrop,
    "BCVPoseGuard": BCVPoseGuard,
    "BCVMaskGuard": BCVMaskGuard,
    "BCVWanAnimatePreprocess": BCVWanAnimatePreprocess,
    "BCVWanAnimatePreprocessGuard": BCVWanAnimatePreprocessGuard,
    "BCVSCAIL2LongVideoSampler": BCVSCAIL2LongVideoSampler,
    "BCVSCAIL2ColoredMask": BCVSCAIL2ColoredMask,
    "BCVSCAIL2Preprocess": BCVSCAIL2Preprocess,
    "BCVSCAIL2PreprocessGuard": BCVSCAIL2PreprocessGuard,
    "BCVLoadVideo": BCVLoadVideo,
    "BCVGetVideoInfo": BCVGetVideoInfo,
    "BCVLoadReferenceImage": BCVLoadReferenceImage,
    "BCVConformVideo": BCVConformVideo,
    "BCVSaveVideo": BCVSaveVideo,
    "BCVVideoComparer": BCVVideoComparer,
    "BCVPreviewVideo": BCVPreviewVideo,
    "BCVKandinskyVideoUpscale": BCVKandinskyVideoUpscale,
    "BCVAVClock": BCVAVClock,
    "BCVAudioMix": BCVAudioMix,
    "BCVSpeechSegments": BCVSpeechSegments,
    "BCVSpeechQA": BCVSpeechQA,
    "BCVFrameInterpolate": BCVFrameInterpolate,
    "BCVFrameResample": BCVFrameResample,
    "BCVScriptParse": BCVScriptParse,
    "BCVQwen3TTSVoiceDesign": BCVQwen3TTSVoiceDesign,
    "BCVQwen3TTSClone": BCVQwen3TTSClone,
    "BCVQwen3TTSCustomVoice": BCVQwen3TTSCustomVoice,
    "BCVVoxCPM2VoiceDesign": BCVVoxCPM2VoiceDesign,
    "BCVVoxCPM2Clone": BCVVoxCPM2Clone,
    "BCVZonos3Clone": BCVZonos3Clone,
    "BCVZonos3Voice": BCVZonos3Voice,
    "BCVIndexTTSClone": BCVIndexTTSClone,
    "BCVQwen3TTSOptions": BCVQwen3TTSOptions,
    "BCVVoxCPM2Options": BCVVoxCPM2Options,
    "BCVZonos3Options": BCVZonos3Options,
    "BCVZonos3VoiceDesign": BCVZonos3VoiceDesign,
    "BCVIndexTTSOptions": BCVIndexTTSOptions,
    "BCVTTSLoRA": BCVTTSLoRA,
    "BCVSpeechRouter": BCVSpeechRouter,
    "BCVRVCLoader": BCVRVCLoader,
    "BCVRVCConvert": BCVRVCConvert,
    "BCVRVCGoldenPack": BCVRVCGoldenPack,
    "BCVSpeechGate": BCVSpeechGate,
    "BCVRVCDatasetPrep": BCVRVCDatasetPrep,
    "BCVRVCTrain": BCVRVCTrain,
    "BCVSeedVCConvert": BCVSeedVCConvert,
    "BCVSeparateAudio": BCVSeparateAudio,
    "BCVZonos3SpeechEdit": BCVZonos3SpeechEdit,
    "BCVSpeechPreview": BCVSpeechPreview,
    "BCVSaveSpeech": BCVSaveSpeech,
    "BCVLoadSpeech": BCVLoadSpeech,
    "BCVDynamicSigmas": BCVDynamicSigmas,
    "BCVFlashVSRPlusUpscale": BCVFlashVSRPlusUpscale,
    "BCVFlashVSRPlusOptions": BCVFlashVSRPlusOptions,
    "BCVColorMatch": BCVColorMatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BCVWanAnimateLongVideoSampler": "Wan Animate Long Video Sampler",
    "BCVWanAnimate2LongVideoSampler": "Wan Animate 2 Long Video Sampler",
    "BCVPoseDetection": "Pose Detection",
    "BCVPoseConfig": "Pose Config",
    "BCVSAM3VideoTrack": "SAM 3.1 Multiplex Video Track",
    "BCVSAM3Config": "SAM 3.1 Multiplex Config",
    "BCVFaceCrop": "Face Crop",
    "BCVPoseGuard": "Pose Guard",
    "BCVMaskGuard": "Mask Guard",
    "BCVWanAnimatePreprocess": "WanAnimate Preprocess",
    "BCVWanAnimatePreprocessGuard": "WanAnimate Preprocess Guard",
    "BCVSCAIL2LongVideoSampler": "SCAIL-2 Long Video Sampler",
    "BCVSCAIL2ColoredMask": "SCAIL-2 Colored Mask",
    "BCVSCAIL2Preprocess": "SCAIL-2 Preprocess",
    "BCVSCAIL2PreprocessGuard": "SCAIL-2 Preprocess Guard",
    "BCVLoadVideo": "Load Video",
    "BCVGetVideoInfo": "Get Video Info",
    "BCVLoadReferenceImage": "Load Reference Image",
    "BCVConformVideo": "Conform Video",
    "BCVSaveVideo": "Save Video",
    "BCVVideoComparer": "Video Comparer",
    "BCVPreviewVideo": "Preview Video",
    "BCVKandinskyVideoUpscale": "Kandinsky Video Upscale",
    "BCVAVClock": "AV Clock",
    "BCVAudioMix": "Audio Mix",
    "BCVSpeechSegments": "Speech Segments",
    "BCVSpeechQA": "Speech QA",
    "BCVFrameInterpolate": "Frame Interpolate",
    "BCVFrameResample": "Frame Resample",
    "BCVScriptParse": "Script Parse",
    "BCVQwen3TTSVoiceDesign": "Qwen3-TTS Voice Design",
    "BCVQwen3TTSClone": "Qwen3-TTS Clone",
    "BCVQwen3TTSCustomVoice": "Qwen3-TTS Custom Voice",
    "BCVVoxCPM2VoiceDesign": "VoxCPM2 Voice Design",
    "BCVVoxCPM2Clone": "VoxCPM2 Clone",
    "BCVZonos3Clone": "ZONOS3-Mini Clone",
    "BCVZonos3Voice": "ZONOS3-Mini Voice",
    "BCVIndexTTSClone": "IndexTTS-2.5 Clone",
    "BCVQwen3TTSOptions": "Qwen3-TTS Options",
    "BCVVoxCPM2Options": "VoxCPM2 Options",
    "BCVZonos3Options": "ZONOS3-Mini Options",
    "BCVZonos3VoiceDesign": "ZONOS3-Mini Voice Design",
    "BCVIndexTTSOptions": "IndexTTS-2.5 Options",
    "BCVTTSLoRA": "TTS LoRA",
    "BCVSpeechRouter": "Speech Router",
    "BCVRVCLoader": "RVC Loader",
    "BCVRVCConvert": "RVC Convert",
    "BCVRVCGoldenPack": "RVC Golden Pack",
    "BCVSpeechGate": "Speech Gate",
    "BCVRVCDatasetPrep": "RVC Dataset Prep",
    "BCVRVCTrain": "RVC Train",
    "BCVSeedVCConvert": "Seed-VC Convert",
    "BCVSeparateAudio": "Separate Audio",
    "BCVZonos3SpeechEdit": "ZONOS3-Mini Speech Edit",
    "BCVSpeechPreview": "Speech Preview",
    "BCVSaveSpeech": "Save Speech",
    "BCVLoadSpeech": "Load Speech",
    "BCVDynamicSigmas": "Dynamic Sigmas",
    "BCVFlashVSRPlusUpscale": "FlashVSR+ Upscale",
    "BCVFlashVSRPlusOptions": "FlashVSR+ Options",
    "BCVColorMatch": "Color Match",
}

# writes the link state of the heavy outputs into each prompt, after the other packs' on_prompt
# handlers (nodes/unused_outputs.py)
register_link_stamp(NODE_CLASS_MAPPINGS)
# lets ComfyUI-BCNodes' full clear drop the models the loaders keep (nodes/full_clear.py)
register_full_clear_hook()
# what Load Video will load, for its preview (nodes/video_input.py)
register_plan_route()

# the frontend: the video player of Save Video, Video Comparer, Preview Video and Load Video, the output
# groups of Get Video Info; the speech view of Speech Preview, Save Speech and Load Speech
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
