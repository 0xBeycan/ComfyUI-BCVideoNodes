"""Registration only: the pack's nodes, as ComfyUI lists them."""
from .nodes.sampler import BCVWanAnimate2LongVideoSampler, BCVWanAnimateLongVideoSampler, BCVSCAIL2LongVideoSampler
from .nodes.pose import BCVPoseConfig, BCVPoseDetection
from .nodes.sam3_1_multiplex import BCVSAM3Config, BCVSAM3VideoTrack
from .nodes.face import BCVFaceCrop
from .nodes.guard import BCVMaskGuard, BCVPoseGuard
from .nodes.preprocess import BCVWanAnimatePreprocess, BCVWanAnimatePreprocessGuard
from .nodes.scail2 import BCVSCAIL2ColoredMask, BCVSCAIL2Preprocess, BCVSCAIL2PreprocessGuard
from .nodes.video_input import BCVConformVideo, BCVGetVideoInfo, BCVLoadReferenceImage, BCVLoadVideo, register_plan_route
from .nodes.video_output import BCVSaveVideo, BCVVideoComparer
from .nodes.av import BCVAVClock
from .nodes.audio import BCVAudioMix, BCVSpeechQA, BCVSpeechSegments
from .nodes.wan import BCVWanImageToVideo, BCVWanLongVideoSampler, BCVWanSVIProConditioning
from .nodes.interpolation import BCVFrameInterpolate, BCVFrameResample
from .nodes.color import BCVSegmentColorMatch
from .nodes.tts import (BCVBreezyVoiceVoice, BCVChatterboxVoice, BCVQwen3TTSVoice, BCVScriptParse, BCVSpeechRouter,
                        BCVVoxCPM2Voice)
from .nodes.wan_audio import (BCVHuMoConditioning, BCVWanAudioConditioning, BCVWanS2VLongVideoSampler, BCVWanS2VModelLoader,
                              BCVWanSegmentPlanner)
from .nodes.stand_in import BCVStandInApply, BCVStandInPreprocess
from .nodes.prompt_relay import BCVPromptRelay
from .nodes.voice import (BCVRVCConvert, BCVRVCDatasetPrep, BCVRVCGoldenPack, BCVRVCLoader, BCVRVCTrain,
                          BCVSeparateSpeech)
from .nodes.v2a import BCVHunyuanFoley, BCVHunyuanFoleyLoader, BCVLTXFoley
from .nodes.speech_edit import BCVStepAudioEdit
from .nodes.cointeract import (BCVCoInteractApply, BCVCoInteractConditioning, BCVCoInteractLongVideoSampler,
                               BCVProductPadImage)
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
    "BCVAVClock": BCVAVClock,
    "BCVAudioMix": BCVAudioMix,
    "BCVSpeechSegments": BCVSpeechSegments,
    "BCVSpeechQA": BCVSpeechQA,
    "BCVWanImageToVideo": BCVWanImageToVideo,
    "BCVWanSVIProConditioning": BCVWanSVIProConditioning,
    "BCVWanLongVideoSampler": BCVWanLongVideoSampler,
    "BCVFrameInterpolate": BCVFrameInterpolate,
    "BCVFrameResample": BCVFrameResample,
    "BCVSegmentColorMatch": BCVSegmentColorMatch,
    "BCVScriptParse": BCVScriptParse,
    "BCVChatterboxVoice": BCVChatterboxVoice,
    "BCVQwen3TTSVoice": BCVQwen3TTSVoice,
    "BCVVoxCPM2Voice": BCVVoxCPM2Voice,
    "BCVBreezyVoiceVoice": BCVBreezyVoiceVoice,
    "BCVSpeechRouter": BCVSpeechRouter,
    "BCVWanS2VModelLoader": BCVWanS2VModelLoader,
    "BCVWanAudioConditioning": BCVWanAudioConditioning,
    "BCVWanSegmentPlanner": BCVWanSegmentPlanner,
    "BCVWanS2VLongVideoSampler": BCVWanS2VLongVideoSampler,
    "BCVStandInPreprocess": BCVStandInPreprocess,
    "BCVStandInApply": BCVStandInApply,
    "BCVPromptRelay": BCVPromptRelay,
    "BCVRVCLoader": BCVRVCLoader,
    "BCVRVCConvert": BCVRVCConvert,
    "BCVRVCGoldenPack": BCVRVCGoldenPack,
    "BCVRVCDatasetPrep": BCVRVCDatasetPrep,
    "BCVRVCTrain": BCVRVCTrain,
    "BCVSeparateSpeech": BCVSeparateSpeech,
    "BCVHunyuanFoleyLoader": BCVHunyuanFoleyLoader,
    "BCVHunyuanFoley": BCVHunyuanFoley,
    "BCVLTXFoley": BCVLTXFoley,
    "BCVStepAudioEdit": BCVStepAudioEdit,
    "BCVCoInteractApply": BCVCoInteractApply,
    "BCVProductPadImage": BCVProductPadImage,
    "BCVCoInteractConditioning": BCVCoInteractConditioning,
    "BCVCoInteractLongVideoSampler": BCVCoInteractLongVideoSampler,
    "BCVHuMoConditioning": BCVHuMoConditioning,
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
    "BCVAVClock": "AV Clock",
    "BCVAudioMix": "Audio Mix",
    "BCVSpeechSegments": "Speech Segments",
    "BCVSpeechQA": "Speech QA",
    "BCVWanImageToVideo": "Wan Image To Video",
    "BCVWanSVIProConditioning": "Wan SVI Pro Conditioning",
    "BCVWanLongVideoSampler": "Wan Long Video Sampler",
    "BCVFrameInterpolate": "Frame Interpolate",
    "BCVFrameResample": "Frame Resample",
    "BCVSegmentColorMatch": "Segment Color Match",
    "BCVScriptParse": "Script Parse",
    "BCVChatterboxVoice": "Chatterbox Voice",
    "BCVQwen3TTSVoice": "Qwen3-TTS Voice",
    "BCVVoxCPM2Voice": "VoxCPM2 Voice",
    "BCVBreezyVoiceVoice": "BreezyVoice Voice",
    "BCVSpeechRouter": "Speech Router",
    "BCVWanS2VModelLoader": "Wan S2V Model Loader",
    "BCVWanAudioConditioning": "Wan Audio Conditioning",
    "BCVWanSegmentPlanner": "Wan Segment Planner",
    "BCVWanS2VLongVideoSampler": "Wan S2V Long Video Sampler",
    "BCVStandInPreprocess": "Stand-In Preprocess",
    "BCVStandInApply": "Stand-In Apply",
    "BCVPromptRelay": "Prompt Relay",
    "BCVRVCLoader": "RVC Loader",
    "BCVRVCConvert": "RVC Convert",
    "BCVRVCGoldenPack": "RVC Golden Pack",
    "BCVRVCDatasetPrep": "RVC Dataset Prep",
    "BCVRVCTrain": "RVC Train",
    "BCVSeparateSpeech": "Separate Speech",
    "BCVHunyuanFoleyLoader": "HunyuanVideo-Foley Loader",
    "BCVHunyuanFoley": "HunyuanVideo-Foley",
    "BCVLTXFoley": "LTX Foley",
    "BCVStepAudioEdit": "Step-Audio-EditX Edit",
    "BCVCoInteractApply": "CoInteract Apply",
    "BCVProductPadImage": "Product Pad Image",
    "BCVCoInteractConditioning": "CoInteract Conditioning",
    "BCVCoInteractLongVideoSampler": "CoInteract Long Video Sampler",
    "BCVHuMoConditioning": "HuMo Conditioning",
}

# writes the link state of the heavy outputs into each prompt, after the other packs' on_prompt
# handlers (nodes/unused_outputs.py)
register_link_stamp(NODE_CLASS_MAPPINGS)
# lets ComfyUI-BCNodes' full clear drop the models the loaders keep (nodes/full_clear.py)
register_full_clear_hook()
# what Load Video will load, for its preview (nodes/video_input.py)
register_plan_route()

# the frontend: the video player of Save Video, Video Comparer and Load Video
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
