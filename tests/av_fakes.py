"""The `av` Names the audio-video contract's test bodies read pack names through (tests/names.py):
the AV types, the timing math, the audio helpers and the AV nodes. Standard library only at module
level."""
from names import Names, refs

av = Names("av", {
    **refs("libs.av_types", "Clock", "ScriptLine", "Script", "SpeechLine", "Speech", "AvChunk", "AvPlan", "Keyframes",
           "CLOCK_TYPE", "SCRIPT_TYPE", "SPEECH_TYPE", "AV_PLAN_TYPE", "KEYFRAMES_TYPE"),
    **refs("libs.av_timing", "INTERPOLATE", "RESAMPLE", "RETIMES", "FEATURE_RATE", "FRAMEPACK_4X_ROPE",
           "make_clock", "output_count", "output_position", "frame_time", "frames_to_cover", "latent_count",
           "frame_count", "latent_of_frame", "latent_frames", "known_rows", "s2v_chunk_frames", "av_plan",
           "bucket_source_index", "pose_slice", "interpolated_count", "resample_count", "resample_source",
           "svi_overlap", "resampled_length", "line_spans", "clip_duration", "ltx_padded_frames", "end_frame",
           "keyframe_frame", "KEYFRAME_TOLERANCE"),
    **refs("libs.audio", "S2V_SAMPLE_RATE", "check_audio", "audio_seconds", "audio_dict", "mono", "resample",
           "soxr_resample", "s2v_copy", "fit_length", "pad_to", "silence"),
    **refs("nodes.av", "BCVAVClock"),
    **refs("nodes.common", "VIDEO", "WAN", "WAN_AUDIO", "AUDIO", "WAN_STAND_IN"),
})
