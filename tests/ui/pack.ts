// This pack's part of the UI tests, the one file of tests/ui that is the pack's own: the prefix of its extensions'
// names, which tells the fixture that the pack's web files are loaded, and the files its tests pick, written into the
// test ComfyUI's base directory before it starts (tests/ui/server.ts).
import { execFile } from "node:child_process";
import { join } from "node:path";
import { promisify } from "node:util";

export const extensionPrefix = "BCVideoNodes";

// The synthetic clips the tests pick in Load Video, written into input/ with PyAV by the Python ComfyUI runs on (the
// `python` tests/ui/server.ts starts it with). Each is CLIP_WIDTH x CLIP_HEIGHT, CLIP_FRAMES frames at CLIP_FPS
// (CLIPS.h264Short SHORT_FRAMES, so that a pick of it changes what the loader loads), frame i a solid
// CLIP_COLORS[i / 5]; the audio, where there is one, a 1 kHz tone as long as the video.
const CLIP_WIDTH = 320;
const CLIP_HEIGHT = 180;
const CLIP_FRAMES = 25;
const SHORT_FRAMES = 13;
const CLIP_FPS = 25;
export const CLIP_COLORS: readonly (readonly [number, number, number])[] = [
	[220, 40, 40],
	[40, 200, 60],
	[40, 80, 220],
	[230, 210, 40],
	[200, 50, 200],
];
export const CLIPS = {
	h264Audio: "h264_aac.mp4",
	h264: "h264.mp4",
	h264Short: "h264_short.mp4",
	hevcAudio: "hevc_aac.mp4",
	hevc: "hevc.mp4",
} as const;

const MAKE_CLIPS = `
import json, sys
import av
import numpy as np

folder, spec = sys.argv[1], json.loads(sys.argv[2])
width, height, fps, colors = spec["width"], spec["height"], spec["fps"], spec["colors"]
for name, encoder, audio, frames in spec["clips"]:
    with av.open(f"{folder}/{name}", "w") as container:
        video = container.add_stream(encoder, rate=fps)
        video.width, video.height, video.pix_fmt = width, height, "yuv420p"
        if encoder == "libx265":
            video.codec_context.codec_tag = "hvc1"
            video.options = {"x265-params": "log-level=error"}
        sound = container.add_stream("aac", rate=48000, layout="mono") if audio else None
        picture = np.empty((height, width, 3), np.uint8)
        for i in range(frames):
            picture[:] = colors[i // 5]
            for packet in video.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
        if sound:
            samples = 48000 * frames // fps
            tone = (0.2 * np.sin(2 * np.pi * 1000 * np.arange(samples) / 48000)).astype(np.float32)
            frame = av.AudioFrame.from_ndarray(tone[None], format="fltp", layout="mono")
            frame.sample_rate = 48000
            for packet in [*sound.encode(frame), *sound.encode()]:
                container.mux(packet)
`;

// The sound the speech view specs show as a speech's audio, written into input/ beside the clips: SPEECH_SECONDS of a
// 440 Hz tone, mono WAV at 48 kHz (a file the browser seeks in anywhere).
export const SPEECH_TONE = "speech_tone.wav";
export const SPEECH_SECONDS = 2;
const MAKE_SPEECH = `
import sys
import av
import numpy as np

path, seconds = sys.argv[1], float(sys.argv[2])
with av.open(path, "w", format="wav") as container:
    stream = container.add_stream("pcm_s16le", rate=48000, layout="mono")
    n = round(48000 * seconds)
    tone = (0.2 * 32767 * np.sin(2 * np.pi * 440 * np.arange(n) / 48000)).astype(np.int16)
    frame = av.AudioFrame.from_ndarray(tone[None], format="s16", layout="mono")
    frame.sample_rate = 48000
    for packet in [*stream.encode(frame), *stream.encode()]:
        container.mux(packet)
`;

export async function prepare(base: string): Promise<void> {
	await promisify(execFile)("python", ["-c", MAKE_SPEECH, join(base, "input", SPEECH_TONE), String(SPEECH_SECONDS)]);
	const spec = {
		width: CLIP_WIDTH,
		height: CLIP_HEIGHT,
		fps: CLIP_FPS,
		colors: CLIP_COLORS,
		clips: [
			[CLIPS.h264Audio, "libx264", true, CLIP_FRAMES],
			[CLIPS.h264, "libx264", false, CLIP_FRAMES],
			[CLIPS.h264Short, "libx264", false, SHORT_FRAMES],
			[CLIPS.hevcAudio, "libx265", true, CLIP_FRAMES],
			[CLIPS.hevc, "libx265", false, CLIP_FRAMES],
		],
	};
	await promisify(execFile)("python", ["-c", MAKE_CLIPS, join(base, "input"), JSON.stringify(spec)]);
}
