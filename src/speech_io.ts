import type { LGraphNode, Size } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import { fileInfo, installFileInput } from "./file_input.js";
import {
	PlayerWidget,
	drawError,
	installPlayer,
	isRecord,
	storedOutput,
	viewUrl,
	widget,
	type PlayerNode,
	type Rect,
	type ViewFile,
} from "./player.js";
import {
	SpeechView,
	TAG,
	audioFile,
	isSpeechLine,
	isSpeechPayload,
	type SpeechLine,
	type SpeechPayload,
} from "./speech_view.js";

// Speech Preview, Save Speech and Load Speech: the speech view (speech_view.ts) over the node, on
// the pack's player: play / pause and the speaker at the top, the waveform with each line as a band
// in its speaker's colour (speaker, language, text), the seek bar at the bottom. A click on a line
// plays that line once, a press elsewhere on the waveform seeks and scrubs.
//
// Speech Preview and Save Speech show their last run (the "bcv_speech" output: Speech Preview's
// temp file, the file Save Speech saved). Load Speech shows the file its speech_file names, as the
// loader will read it: the lines from the file's own bcv_speech tag (or its last run's, for that
// file), and the loader's error for a file without the tag. Load Speech also uploads into input/
// (the button, a file dropped on the node) and takes a speech file dragged from the queue or the
// media assets panel (file_input.ts).

const UI_KEY = "bcv_speech";
// pipelines/speech_io.NO_LINES, the loader's error for a file without the tag
const NO_LINES = "no speech lines in this file: load it with Load Audio and run Speech Segments";
const VERSION = 1;

// The node hooks chained here, typed as function properties rather than methods: each original is read apart from
// its object and called on it with apply, which the lint (unbound-method) cannot see for a method.
type Hooks = { [K in "onNodeCreated" | "onDragOver" | "onDragDrop"]?: LGraphNode[K] };

function plural(n: number, word: string) {
	return `${n} ${word}${n === 1 ? "" : "s"}`;
}

// The speech payload of a node's stored output (its first "bcv_speech" entry), which comes from the server, so its
// shape is checked; null without one.
function outputPayload(node: LGraphNode): SpeechPayload | null {
	const entries = storedOutput(node)?.[UI_KEY];
	const payload: unknown = Array.isArray(entries) ? entries[0] : undefined;
	if (payload === undefined) return null;
	if (!isSpeechPayload(payload))
		throw new Error(`speech preview: the output ${JSON.stringify(payload)} is not a speech`);
	return payload;
}

class SpeechWidget extends PlayerWidget {
	declare view: SpeechView;
	declare seen: unknown;
	declare hoverX: number | null;
	declare error: string;

	constructor(node: LGraphNode, empty = "run the workflow to hear the speech") {
		super(node, "preview");
		this.view = new SpeechView(this.player, { empty, onChange: () => this.redraw() });
		this.seen = undefined; // what the view was built from
		this.hoverX = null;
		this.error = ""; // drawn over the view
	}

	// Follow the stored output: a new run, a tab switch, a history click, a fresh workflow.
	sync() {
		const out = storedOutput(this.node);
		if (out === this.seen) return;
		this.seen = out;
		const payload = outputPayload(this.node);
		this.view.set(payload?.audio ? viewUrl(payload.audio) : null, payload);
	}

	controls() {
		const lines = this.view.lines;
		const speakers = this.view.colors.size;
		return {
			audio: !!this.view.url,
			note: lines.length ? `${plural(lines.length, "line")} · ${plural(speakers, "speaker")}` : "",
		};
	}

	hover(x: number | null) {
		this.hoverX = x;
		this.redraw();
	}

	paint(ctx: CanvasRenderingContext2D, box: Rect) {
		const view = this.view;
		const [bx, by, bw, bh] = box;
		const d = view.duration();
		const at = (x: number) => ((x - bx) / bw) * d;
		const hover = this.hoverX != null && d > 0 ? view.lineAt(at(this.hoverX)) : null;
		view.draw(ctx, box, { hover });
		if (this.error) drawError(ctx, this.error, box);
		if (!this.player.clip() || !(d > 0)) return;
		// a press on a line plays it; elsewhere on the waveform it seeks and scrubs (player.ts)
		for (const line of view.lines) {
			const x0 = bx + (line.start_s / d) * bw;
			this.player.hits.push({
				x: x0,
				y: by,
				w: ((line.end_s - line.start_s) / d) * bw,
				h: bh,
				action: () => view.playLine(line),
			});
		}
		this.player.hits.push({
			x: bx,
			y: by,
			w: bw,
			h: bh,
			seek: (x) => this.player.seek(Math.min(Math.max(at(x), 0), d)),
		});
	}
}

// The lines of a bcv_speech tag, or null when it holds none this pack reads.
function tagLines(tag: string): SpeechLine[] | null {
	try {
		const record: unknown = JSON.parse(tag);
		return isRecord(record) &&
			record.version === VERSION &&
			Array.isArray(record.lines) &&
			record.lines.every(isSpeechLine)
			? record.lines
			: null;
	} catch {
		return null;
	}
}

function sameFile(a: ViewFile, b: ViewFile) {
	return (
		a.filename === b.filename &&
		(a.subfolder ?? "") === (b.subfolder ?? "") &&
		(a.type ?? "input") === (b.type ?? "input")
	);
}

class LoadedSpeechWidget extends SpeechWidget {
	// The file speech_file names; its last run's payload while that run loaded this file, else the
	// lines of its tag.
	sync() {
		const value = widget(this.node, "speech_file")?.value;
		const file = fileInfo(value);
		const out = outputPayload(this.node);
		const audio = out?.audio;
		const ran = out && audio && file && sameFile(audio, file) ? out : null;
		const source = ran ?? value ?? null;
		if (source === this.seen) return;
		this.seen = source;
		this.error = "";
		if (ran && audio) {
			this.view.set(viewUrl(audio), ran);
			return;
		}
		const url = file ? viewUrl(file) : null;
		this.view.set(url, null);
		if (!url || !file) return;
		audioFile(url).then(
			(read) => {
				if (this.seen !== source) return; // another file since
				const tag = read.tags.get(TAG);
				const lines = tag == null ? null : tagLines(tag);
				if (lines) this.view.set(url, { lines, duration: read.duration });
				else
					this.error =
						tag == null
							? NO_LINES
							: `${file.filename}: its ${TAG} tag holds no speech lines this pack reads; save the speech again with Save Speech.`;
				this.redraw();
			},
			() => {}, // the view says it cannot play the file
		);
	}
}

// Each node's preview: its widget, the node's minimum size, and whether it uploads (Load Speech).
type Spec = { make: (node: PlayerNode) => PlayerWidget; size: Size; upload?: boolean };

const NODES: Record<string, Spec> = {
	BCVSpeechPreview: { make: (node) => new SpeechWidget(node), size: [360, 220] },
	BCVSaveSpeech: { make: (node) => new SpeechWidget(node), size: [360, 260] },
	BCVLoadSpeech: {
		make: (node) => new LoadedSpeechWidget(node, "choose a speech file"),
		size: [360, 300],
		upload: true,
	},
};

app.registerExtension({
	name: "BCVideoNodes.SpeechIO",
	beforeRegisterNodeDef(nodeType: { prototype: Hooks }, nodeData) {
		const spec = NODES[nodeData.name];
		if (!spec) return;
		// the upload button first, after the inputs' widgets; the preview spans the rest of the node
		if (spec.upload) {
			installFileInput(nodeType, {
				widget: "speech_file",
				kind: "audio",
				accept: "audio/*",
				extensions: [".flac"],
				label: "Load Speech",
				button: "choose speech file to upload",
				canvasOnly: true,
			});
		}
		installPlayer(nodeType, spec.make, spec.size);
	},
});
