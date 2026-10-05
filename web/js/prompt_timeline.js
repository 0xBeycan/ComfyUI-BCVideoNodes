import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { ASSET_INFO, assetValue, draggedAsset, uploadInput } from "./file_input.js";
import { openGallery, shownName, thumbUrl } from "./image_gallery.js";
import { Player, changeTracker, fitText, guard, shortNumber, storedOutput, viewUrl, widget } from "./player.js";
import { SpeechView, rgba } from "./speech_view.js";

// Prompt Timeline: the editor of the `timeline` widget, which it hides and writes.
//
// The value is {"version": 1, "blocks": [{"end": s, "text": "..."}, ...], "keyframes": [{"image":
// name, "time": s, "enabled": bool}, ...]}: blocks contiguous from 0, each until its `end` (seconds);
// an empty text means only the global prompt there; "" (the default) is one empty block over the
// duration; each keyframe an image file (a name as core's Load Image takes it: "pic.png" and
// "keyframes/pic.png" in input/, "t2i/run_00003_.png [output]" in output/, referenced where it is) at
// its time, a disabled one skipped at run time. The total T is the `duration` widget, or with
// `use_speech_length` the speech's length once a run has shown it. T is the end line, the one end of
// the video: the last block absorbs it (it is drawn up to T whatever its stored end; the node extends
// or cuts it there at run time) and ends on the end frame E, the ruler's end mark sits on it, Fit shows
// up to it, and a keyframe on it is stored at T and lands on E (keyFrame, frameTime: as
// libs/av_timing.keyframe_frame maps it), whose own time E / rate lies up to 4 frames past T. A block
// that starts at or past T is drawn dimmed and hatched: the node drops it. Nothing is deleted when T
// shrinks, so a longer T brings it back; an edit after T has grown past the last block's stored end
// stores the end it is drawn with, T, so the ends stay increasing.
//
// The time scale is seconds; frames are the generated frames at the clock's audio_map_fps (generated
// frame n is shown at n / audio_map_fps s): the clock of the AV Clock node linked to `clock`, read off its
// widgets (linkedClock, through reroutes and subgraphs), else the last run's bcv_timeline payload's
// frame_rate, else FRAME_RATE. Block edges and keyframes snap to SNAP_FRAMES generated frames.
//
// Editing: a click on a block selects it (its prompt goes into the text box) and puts the split
// mark there; a drag on an edge between two blocks moves it (the neighbour gives or takes the
// time); a drag on a block's body moves the block, its prompt and its length, to another place
// among the blocks (a line marks where it lands; under DRAG_PX it stays a click); a double click
// splits there. Add splits the last block in two, Split splits the selected
// block at the mark (its middle without one), Delete gives the block's time to the block before it
// (the first block's to the next), Equalize spreads the blocks evenly over T. Text shows the whole
// timeline as "start-end: text" lines to edit or paste: a block lasts until the next line's start
// (gaps and overlaps resolve to that), the last one until T; a line without a time range continues
// the line before it (a prompt over several lines). The wheel zooms around the pointer, shift +
// wheel or a sideways swipe scrolls, a drag on the ruler scrolls, Fit shows it all; ctrl / pinch
// and the middle button go to the graph.
//
// Keyframes: the keyframe lane over the blocks shows each keyframe's thumbnail at its time (the
// server's thumbnail of its file, image_gallery.thumbUrl, so it shows before any run), in a box that
// never overlaps another's (keyBoxes); the outline tells the state: red a missing file or a keyframe
// off a valid frame (offRule), white selected, dashed disabled. + Keyframe adds images picked in the gallery (image_gallery.js: the output or
// input folder) or uploaded (input/keyframes, core's upload); image files dropped on the lanes from
// the desktop are uploaded and placed at the drop, an image dragged from the queue / media assets
// panel is placed there where it is ("[output]"), a preview (temp/, emptied at startup) copied into
// input/keyframes first. The keyframe at frame 0 is the start image (the Wan
// I2V sampler's first frame, the S2V sampler's reference image), marked in its box, the info line and
// the tooltip. Every keyframe, enabled or not, sits on a valid frame: on the SNAP_FRAMES grid, the
// node's minimum gap (`gap`, generated frames: the `timeline` input's bcv_keyframe_min_gap) from every
// other, counting the start at frame 0 (0 itself, or `gap` and later), at most the end frame (the
// linked clock's, else the run payload's `end_frame`, else estimated from T). One placed before a
// clock or length change can be off it: drawn red and counted in the bar until dragged onto a valid
// frame; nothing moves it on its own. Keyframes are drawn at the frame they land on (frameTime). A
// new keyframe goes to frame 0 when it is free, else to the end frame when it is valid, else to the
// middle of the widest gap that takes it (newKeyframeFrame); several go to as many, in the order
// picked from left to right; a drop goes to the valid frame nearest it; a pick with no valid frame
// left is not added (a notice says so). A click selects a keyframe, shift / ctrl + click adds or takes one from the selection, a click
// on the empty lane clears it; the bar under the buttons enables or disables, replaces (one) and
// deletes the selected ones. A drag works as a block's: under DRAG_PX it stays a click, then a line
// marks where the keyframe lands, the valid frame nearest the pointer, or over another keyframe's box
// that one, which it changes places with; it moves on release.
//
// After a run with a speech connected, the speech lane under the blocks shows the speech
// (speech_view.js): play / pause, a click on a line plays it, a click elsewhere or on the ruler
// seeks; the playhead runs over the blocks and lights the one it is in. The chunk lane shows where
// each chunk of the last sampler run starts ("bcvideonodes.timeline_chunks"; a new run replaces
// them). The token meter counts the prompt the node encodes (the global prompt, then each block's
// text after a space, as pipelines/prompt_timeline joins them) with the server's Wan tokenizer.

const NODE = "BCVPromptTimeline";
const CLOCK_NODE = "BCVAVClock";
const GAP_OPTION = "bcv_keyframe_min_gap"; // the `timeline` input's option the keyframes' minimum gap comes in
const TOKENS_ROUTE = "/bcvideonodes/prompt_timeline/tokens";
const CHUNKS_EVENT = "bcvideonodes.timeline_chunks";
const VERSION = 1;
const FRAME_RATE = 15; // until a run says: the default AV Clock's generated frames' rate (30 fps / x2)
const SNAP_FRAMES = 4;
const STORED = 1e6; // the stored ends' resolution: 1 / STORED s (6 decimals)
const TOKEN_DELAY = 300; // ms of quiet before the token count is asked
const TEXT_DELAY = 250; // ms of quiet before text mode's lines are read
const MIN_VIEW = 1; // s: the narrowest zoom
const DRAG_PX = 4; // how far a press on a block or a keyframe moves before it is a drag, not a click
const NOTICE_MS = 5000; // how long a keyframe notice stays in the info line
const UPLOAD_FOLDER = "keyframes"; // input/keyframes: where the keyframe uploads go
const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"]; // the image files the lanes take (the server lists these)
const BLOCK_COLORS = ["#3d6fb6", "#b6763d", "#4f9a4f", "#9a4f9a", "#a8963a", "#3a9a9a", "#b64f6a", "#6a6ab6"];
// the keyframe at frame 0: its role, its box's label and its corner flag's colour
const START_ROLE = "the start: the Wan I2V sampler's first frame, the S2V sampler's reference image";
const START_LABEL = "start";
const START_COLOR = "#5fd38a";

// the lanes, in CSS pixels
const PAD = 6;
const RULER_H = 18;
const BLOCK_H = 46;
const SPEECH_H = 40;
const KEY_H = 40;
const CHUNK_H = 14;
const SCROLL_H = 8;
const GAP = 3;
const EDGE = 5; // how far from an edge a press grabs it

// ---- the value ---------------------------------------------------------------------------------

// The blocks of a widget value ([{end, text}], ends increasing), or [] for an empty or invalid one
// (the node reads that as one empty block over the duration).
export function parseTimeline(value) {
	try {
		const blocks = JSON.parse(value || "null")?.blocks;
		if (!Array.isArray(blocks)) return [];
		let last = 0;
		const out = [];
		for (const b of blocks) {
			const end = Number(b?.end);
			if (!(end > last)) return [];
			out.push({ end, text: typeof b.text === "string" ? b.text : "" });
			last = end;
		}
		return out;
	} catch {
		return [];
	}
}

// The keyframes of a widget value, [{image, time, enabled}] as stored; [] for none or an invalid
// value. An entry without an image name or a time is left out; one without `enabled` false is
// enabled (the node refuses an entry without it: the next edit writes it).
export function parseKeyframes(value) {
	try {
		const out = [];
		for (const k of JSON.parse(value || "null")?.keyframes ?? []) {
			const time = Number(k?.time);
			if (typeof k?.image === "string" && k.image.trim() && Number.isFinite(time)) out.push({ image: k.image, time, enabled: k.enabled !== false });
		}
		return out;
	} catch {
		return [];
	}
}

// The widget value of `blocks` and `keyframes` (in time order).
export function serializeTimeline(blocks, keyframes = []) {
	return JSON.stringify({
		version: VERSION,
		blocks: blocks.map((b) => ({ end: round(b.end), text: b.text })),
		keyframes: [...keyframes].sort((a, b) => a.time - b.time).map((k) => ({ image: k.image, time: round(k.time), enabled: k.enabled })),
	});
}

// Whether a keyframe can go on grid frame `frame` among keyframes on the frames `others`: `gap` frames
// apart, counting the start at frame 0 (frame 0 itself, the start image, or `gap` and later), at most `end`.
function valid(frame, others, end, gap) {
	return (frame === 0 || frame >= gap) && frame <= end && others.every((other) => Math.abs(frame - other) >= gap);
}

// The valid frame (valid) nearest `frame` on the grid, a tie to the earlier; null when there is none.
export function nearestValidFrame(frame, others, end, gap, step = SNAP_FRAMES) {
	const at = Math.min(Math.max(Math.round(frame / step) * step, 0), Math.max(0, end));
	for (let d = 0; at - d >= 0 || at + d <= end; d += step) {
		if (valid(at - d, others, end, gap)) return at - d;
		if (valid(at + d, others, end, gap)) return at + d;
	}
	return null;
}

// Where a new keyframe goes among keyframes on the frames `others`: frame 0, the start image, when it is
// free (valid), else the end frame when it is valid, else the middle (on the grid) of the widest gap
// between frame 0 and the keyframes that takes it; null when none does.
export function newKeyframeFrame(others, end, gap, step = SNAP_FRAMES) {
	for (const frame of [0, end]) if (valid(frame, others, end, gap)) return frame;
	const bounds = [0, ...[...others].sort((a, b) => a - b)];
	let best = null;
	for (let i = 0; i + 1 < bounds.length; i++) {
		const middle = Math.round((bounds[i] + bounds[i + 1]) / 2 / step) * step;
		const width = bounds[i + 1] - bounds[i];
		if (valid(middle, others, end, gap) && (best == null || width > best.width)) best = { width, middle };
	}
	return best?.middle ?? null;
}

// The [x, width] of the boxes of keyframes at the increasing `xs` (px), the thumbnails `widths` wide, in a
// lane from `left` to `right`: each centred on its x, at most its thumbnail's width and twice the space to
// the midpoint towards each neighbour; one inside the lane is shifted inward where it would cross the
// lane's edge (narrowed to the space between its midpoints and the edge). No two boxes overlap.
export function keyBoxes(xs, widths, left, right) {
	return xs.map((x, i) => {
		const lo = i ? (xs[i - 1] + x) / 2 : -Infinity;
		const hi = i + 1 < xs.length ? (x + xs[i + 1]) / 2 : Infinity;
		let w = Math.min(widths[i], 2 * (x - lo), 2 * (hi - x));
		if (x < left || x > right) return [x - w / 2, w];
		const [from, to] = [Math.max(lo, left), Math.min(hi, right)];
		w = Math.min(w, to - from);
		return [Math.min(Math.max(x - w / 2, from), to - w), w];
	});
}

// The clock of an AV Clock node's widget values, as libs/av_timing.make_clock makes it: audio_map_fps, the
// generated frames' rate, is out_fps / multiplier when they are interpolated, gen_fps when resampled; null
// for values make_clock refuses.
export function makeClock(gen_fps, multiplier, out_fps, retime) {
	if (!(gen_fps > 0 && out_fps > 0 && Number.isInteger(multiplier) && multiplier >= 1 && ["interpolate", "resample"].includes(retime))) return null;
	return { gen_fps, multiplier, out_fps, retime, audio_map_fps: retime === "interpolate" ? out_fps / multiplier : gen_fps };
}

// The frame a video `seconds` long on `clock` (makeClock) ends on: libs/av_timing.end_frame of
// frames_to_cover, the fewest generated frames whose saved file (at out_fps) lasts `seconds`; their
// count after the first in exact fractions of the rates, as the Python's Fraction (fraction).
export function clockEndFrame(seconds, clock) {
	const needed = BigInt(Math.max(1, Math.ceil(+(seconds * clock.out_fps).toFixed(6))));
	const [[gen, genDen], [out, outDen]] = [fraction(clock.gen_fps), fraction(clock.out_fps)];
	// (needed - 1) / the output frames per generated frame: the multiplier, or out_fps / gen_fps
	const [num, den] = clock.retime === "interpolate" ? [needed - 1n, BigInt(clock.multiplier)] : [(needed - 1n) * gen * outDen, genDen * out];
	const after = Number((num + den - 1n) / den);
	return Math.ceil(after / SNAP_FRAMES) * SNAP_FRAMES;
}

// A float's exact value, [numerator, denominator] as BigInts.
function fraction(x) {
	let den = 1n;
	for (; !Number.isInteger(x); x *= 2) den *= 2n;
	return [BigInt(x), den];
}

function round(t) {
	return Math.round(t * STORED) / STORED;
}

// [{start, end, text}] as shown over a total T: contiguous from 0; the last block ends at T when it
// starts before T.
export function spansOf(blocks, total) {
	if (!blocks.length) return [{ start: 0, end: total, text: "" }];
	return blocks.map((b, i) => {
		const start = i ? blocks[i - 1].end : 0;
		return { start, end: i === blocks.length - 1 && start < total ? total : b.end, text: b.text };
	});
}

// Text mode: one "start-end: text" line per block (a text's own line breaks continue it).
export function timelineText(spans) {
	return spans.map((s) => `${shortNumber(s.start)}-${shortNumber(s.end)}: ${s.text}`).join("\n");
}

const RANGE = /^\s*(\d+(?:\.\d*)?|\.\d+)\s*s?\s*[-–]\s*(\d+(?:\.\d*)?|\.\d+)\s*s?\s*:\s?(.*)$/;

// The blocks of text mode's lines, or {error}. A block lasts until the next line's start, the last
// one until its own end; a first start after 0 gets an empty block before it; times within a
// millisecond of the snap grid are put on it (the 3 decimals the text shows), and the lines are
// checked on the times as put there (two near one grid time can land on it together).
export function parseTimelineText(text, unit) {
	const grid = (t) => {
		const g = Math.round(t / unit) * unit;
		return Math.abs(g - t) <= 1e-3 ? g : t;
	};
	const entries = [];
	const lines = text.split("\n");
	for (let n = 0; n < lines.length; n++) {
		const m = RANGE.exec(lines[n]);
		if (m) {
			const [start, end] = [grid(Number(m[1])), grid(Number(m[2]))];
			if (!(end > start)) return { error: `line ${n + 1}: the end (${shortNumber(end)}) must come after the start (${shortNumber(start)})` };
			entries.push({ start, end, text: m[3].replace(/\s+$/, ""), line: n + 1 });
		} else if (lines[n].trim()) {
			if (!entries.length) return { error: `line ${n + 1}: a block starts with its time range, e.g. "0-2.5: a man walks in"` };
			entries[entries.length - 1].text += `\n${lines[n].replace(/\s+$/, "")}`;
		}
	}
	if (!entries.length) return { error: 'no block: write one "start-end: text" line per block' };
	entries.sort((a, b) => a.start - b.start);
	for (let i = 1; i < entries.length; i++) {
		if (entries[i].start === entries[i - 1].start) return { error: `lines ${entries[i - 1].line} and ${entries[i].line} start at the same time (${shortNumber(entries[i].start)} s)` };
	}
	const blocks = [];
	if (entries[0].start > 0) blocks.push({ end: entries[0].start, text: "" });
	entries.forEach((e, i) => blocks.push({ end: i + 1 < entries.length ? entries[i + 1].start : e.end, text: e.text }));
	return { blocks };
}

// ---- the editor --------------------------------------------------------------------------------

const STYLE = `
.bcv-tl { position:relative; display:flex; flex-direction:column; gap:4px; width:100%; height:100%; box-sizing:border-box;
  font:11px sans-serif; color:var(--input-text,#ddd); overflow:hidden; }
.bcv-tl-bar { display:flex; align-items:center; gap:3px; flex:0 0 auto; min-width:0; overflow:hidden; }
.bcv-tl-bar button { font:11px sans-serif; line-height:16px; padding:1px 7px; border-radius:4px; cursor:pointer;
  border:1px solid var(--border-color,#4e4e4e); background:var(--comfy-input-bg,#222); color:var(--input-text,#ddd);
  white-space:nowrap; flex:0 0 auto; }
.bcv-tl-bar button:hover:not(:disabled) { filter:brightness(1.35); }
.bcv-tl-bar button:disabled { opacity:.4; cursor:default; }
.bcv-tl-bar button.on { border-color:#4a90e2; color:#fff; }
.bcv-tl-bar .play { width:26px; padding:1px 0; }
.bcv-tl-sep { width:1px; align-self:stretch; margin:2px 3px; background:var(--border-color,#4e4e4e); flex:0 0 auto; }
.bcv-tl-time { margin-left:auto; padding-left:6px; color:var(--descrip-text,#999); white-space:nowrap; overflow:hidden;
  text-overflow:ellipsis; min-width:0; }
.bcv-tl canvas { flex:0 0 auto; width:100%; border-radius:4px; background:#151515; touch-action:none; display:block; }
.bcv-tl-head { display:flex; gap:8px; align-items:baseline; flex:0 0 auto; min-width:0; }
.bcv-tl-info { flex:1 1 auto; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
  color:var(--descrip-text,#aaa); }
.bcv-tl-info.error { color:var(--error-text,#ff6b6b); }
.bcv-tl-tokens { flex:0 0 auto; white-space:nowrap; color:var(--descrip-text,#aaa); }
.bcv-tl-tokens.over, .bcv-tl-time.over { color:#ff5c5c; font-weight:bold; }
.bcv-tl-menu { position:absolute; z-index:5; display:flex; flex-direction:column; padding:3px; gap:2px; border-radius:5px;
  background:var(--comfy-menu-bg,#202020); border:1px solid var(--border-color,#4e4e4e); box-shadow:0 4px 14px rgba(0,0,0,.5); }
.bcv-tl-menu button { font:11px sans-serif; text-align:left; padding:3px 10px; border:0; border-radius:3px; cursor:pointer;
  background:transparent; color:var(--input-text,#ddd); white-space:nowrap; }
.bcv-tl-menu button:hover { background:#4a90e2; color:#fff; }
.bcv-tl textarea.bcv-tl-text { flex:1 1 0; min-height:40px; height:auto; width:100%; resize:none; box-sizing:border-box; }
`;

function addStyle() {
	if (document.getElementById("bcv-timeline-style")) return;
	const style = document.createElement("style");
	style.id = "bcv-timeline-style";
	style.textContent = STYLE;
	document.head.appendChild(style);
}

function element(tag, className, props = {}) {
	const e = document.createElement(tag);
	if (className) e.className = className;
	Object.assign(e, props);
	return e;
}

// The ruler's label step: the smallest whose labels stand at least 56 px apart.
const STEPS = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800];

function clock(t, step) {
	if (t < 60) return `${shortNumber(t)}s`;
	const m = Math.floor(t / 60);
	const s = t - m * 60;
	return `${m}:${(step < 1 ? s.toFixed(1) : String(Math.round(s))).padStart(step < 1 ? 4 : 2, "0")}`;
}

// The node a server message names by its execution id: the node id at the root, "<subgraph
// node id>:<node id>" (and deeper) inside subgraphs.
function nodeByExecutionId(id) {
	let graph = app.rootGraph ?? app.graph;
	let node = null;
	for (const part of String(id ?? "").split(":")) {
		node = graph?.getNodeById?.(Number(part)) ?? graph?.getNodeById?.(part) ?? null;
		graph = node?.subgraph;
	}
	return node;
}

// Every graph of the workflow: the root and its subgraphs.
function graphs() {
	const root = app.rootGraph ?? app.graph;
	return [root, ...(root?.subgraphs?.values?.() ?? [])];
}

// The clock (makeClock) of the AV Clock node whose clock reaches `node`'s `clock` input: its link
// followed through reroute nodes (the virtual nodes that pass their input on) and subgraph boundaries
// (into a subgraph node's output, out of a subgraph's input to the first subgraph node that holds it).
// null when no AV Clock node is found or a widget of it is linked (its value is not known before a run).
function linkedClock(node) {
	let graph = node.graph;
	let link = graph?.getLink?.(node.inputs?.find((input) => input.name === "clock")?.link);
	for (let hops = 0; link && hops < 64; hops++) {
		if (link.originIsIoNode) {
			const holder = graphs().flatMap((g) => g?.nodes ?? []).find((n) => n.isSubgraphNode?.() && n.subgraph === graph);
			graph = holder?.graph;
			link = graph?.getLink?.(holder?.inputs?.[link.origin_slot]?.link);
			continue;
		}
		const origin = graph.getNodeById(link.origin_id);
		if ((origin?.comfyClass ?? origin?.type) === CLOCK_NODE) {
			const names = ["gen_fps", "multiplier", "out_fps", "retime"];
			if (origin.inputs?.some((input) => names.includes(input.widget?.name) && input.link != null)) return null;
			return makeClock(...names.map((name) => widget(origin, name)?.value));
		}
		if (origin?.isSubgraphNode?.()) {
			graph = origin.subgraph;
			link = graph.getLink(graph.outputNode?.slots?.[link.origin_slot]?.linkIds?.[0]);
		} else if (origin?.isVirtualNode) link = graph.getLink(origin.inputs?.[0]?.link);
		else return null;
	}
	return null;
}

class TimelineEditor {
	constructor(node, gap) {
		this.node = node;
		this.gap = gap; // the fewest generated frames between two keyframes, and before the first
		this.blocks = []; // the value's blocks, [] for the default
		this.value = undefined; // the widget value they were read from
		this.selected = 0;
		this.mark = null; // the split mark (s) in the selected block
		this.zoom = null; // [from, to] while zoomed in, null to show it all
		this.textMode = false;
		this.textError = "";
		this.hoverX = null;
		this.drag = null;
		this.chunks = [];
		this.output = undefined; // the stored output the speech and the frame rate were read from
		this.outputs = 0; // how many stored outputs it has read
		this.state = ""; // what sync last saw
		this.clock = null; // the linked AV Clock node's clock (linkedClock)
		this.run = null; // the bcv_timeline payload of the last run
		this.speech = null; // the bcv_speech payload of the last run
		this.tokens = { asked: null, timer: null, text: "", over: false, title: "" };
		this.keys = []; // the value's keyframes: [{image, time, enabled}]
		this.picked = new Set(); // the selected keyframes (objects of this.keys)
		this.dropAt = null; // the time an image dragged over the lanes would land at
		this.notice = ""; // a keyframe edit's message in the info line (no valid frame, an upload failed)
		this.noticeTimer = null;
		this.menu = null; // the open + Keyframe / Replace menu
		this.gallery = null; // the gallery it opened, closed with the editor (an undo removes the editor)
		// url -> HTMLImageElement (failed: a missing or unreadable file); a name an add or a replace writes is
		// dropped, so an upload under a missing file's name shows the file
		this.thumbs = new Map();
		this.textTimer = null;
		this.untouched = false; // nothing typed in the prompt box since a split focused it (undoKey)
		this.frame = null; // the requested repaint
		this.view = new SpeechView(new Player(node), { onPlayhead: () => this.draw(), onChange: () => this.draw() });
		this.build();
	}

	// ---- DOM ---------------------------------------------------------------------------------

	build() {
		addStyle();
		const root = element("div", "bcv-tl");
		const bar = element("div", "bcv-tl-bar");
		const button = (text, title, action, className = "") => {
			const b = element("button", className, { textContent: text, title, type: "button" });
			b.addEventListener("click", () => guard(action));
			bar.appendChild(b);
			return b;
		};
		this.playButton = button("▶", "Play / pause the speech", () => this.togglePlay(), "play");
		bar.appendChild(element("div", "bcv-tl-sep"));
		this.addButton = button("Add", "Add a block: the last block is split in two", () => this.add());
		this.splitButton = button("Split", "Split the selected block at the mark (a click in the block sets it; a double click splits there)", () => this.split());
		this.deleteButton = button("Delete", "Delete the selected block: its time goes to the block before it", () => this.remove());
		this.equalizeButton = button("Equalize", "Give every block the same length", () => this.equalize());
		bar.appendChild(element("div", "bcv-tl-sep"));
		this.textButton = button("Text", 'Edit the whole timeline as "start-end: text" lines', () => this.toggleText());
		this.fitButton = button("Fit", "Show the whole timeline (the wheel zooms, shift + wheel scrolls)", () => this.setZoom(null));
		this.time = element("span", "bcv-tl-time");
		bar.appendChild(this.time);
		// the keyframes' bar
		const keyBar = element("div", "bcv-tl-bar");
		const keyButton = (text, title, action) => {
			const b = element("button", "", { textContent: text, title, type: "button" });
			b.addEventListener("click", () => guard(() => action(b)));
			keyBar.appendChild(b);
			return b;
		};
		this.addKeyButton = keyButton("+ Keyframe", "Add keyframe images: picked from the output or input folder, or uploaded (image files dropped on the lanes are uploaded too)", (b) => this.openMenu(b, null));
		keyBar.appendChild(element("div", "bcv-tl-sep"));
		this.enableKeyButton = keyButton("Disable", "Disable or enable the selected keyframes (a disabled one stays on the lane, dimmed, and is skipped at run time)", () => this.toggleKeys());
		this.replaceKeyButton = keyButton("Replace", "Replace the selected keyframe's image (it keeps its time)", (b) => this.openMenu(b, [...this.picked][0]));
		this.deleteKeyButton = keyButton("Delete", "Delete the selected keyframes", () => this.deleteKeys());
		this.keyCount = element("span", "bcv-tl-time");
		keyBar.appendChild(this.keyCount);

		this.canvas = element("canvas");
		const head = element("div", "bcv-tl-head");
		this.info = element("span", "bcv-tl-info");
		this.meter = element("span", "bcv-tl-tokens");
		head.append(this.info, this.meter);
		this.text = element("textarea", "comfy-multiline-input bcv-tl-text", { spellcheck: false });
		root.append(bar, keyBar, this.canvas, head, this.text);
		this.root = root;

		const c = this.canvas;
		c.addEventListener("pointerdown", (e) => guard(() => this.down(e)));
		c.addEventListener("pointermove", (e) => guard(() => this.move(e)));
		c.addEventListener("pointerup", (e) => guard(() => this.up(e)));
		c.addEventListener("pointercancel", (e) => guard(() => this.up(e)));
		c.addEventListener("pointerleave", () => guard(() => this.hover(null)));
		c.addEventListener("dblclick", (e) => guard(() => this.doubleClick(e)));
		// the wheel over the lanes and over the text box reaches the editor through the document (editorWheel)
		c.bcvWheel = (e) => this.wheel(e);
		// ctrl + click selects keyframes: on macOS it is also a right click, whose menu (the Vue node's) would
		// cover the lane
		c.addEventListener("contextmenu", (e) => guard(() => {
			if (e.ctrlKey && this.laneAt(this.local(e)[1]) === "keys") {
				e.preventDefault();
				e.stopPropagation();
			}
		}));
		// image files from the desktop, an image from the queue / media assets panel: a keyframe at the drop
		c.addEventListener("dragover", (e) => guard(() => this.dragOver(e)));
		c.addEventListener("dragleave", () => guard(() => this.dragOver(null)));
		c.addEventListener("drop", (e) => guard(() => this.drop(e)));
		this.text.addEventListener("input", () => guard(() => this.typed()));
		this.text.addEventListener("keydown", (e) => guard(() => this.undoKey(e)));
		this.text.bcvWheel = (e) => this.textWheel(e);
		// the middle button pans the graph, as over the frontend's own text boxes
		root.addEventListener("pointerdown", (e) => e.button === 1 && app.canvas?.processMouseDown(e));
		root.addEventListener("pointermove", (e) => e.buttons & 4 && app.canvas?.processMouseMove(e));
		root.addEventListener("pointerup", (e) => e.button === 1 && app.canvas?.processMouseUp(e));
		this.resize = new ResizeObserver(() => this.draw());
		this.resize.observe(c);
	}

	// the two bars, the lanes, the info line and a few lines of text, inside the widget's margins
	minHeight() {
		return 2 * 10 + 2 * (22 + 4) + this.lanes().height + 4 + 16 + 4 + 48;
	}

	dispose() {
		this.closeMenu();
		this.gallery?.close();
		clearTimeout(this.noticeTimer);
		this.thumbs.clear();
		this.view.player.unload();
		this.resize?.disconnect();
		clearTimeout(this.tokens.timer);
		clearTimeout(this.textTimer);
		if (this.frame) cancelAnimationFrame(this.frame);
	}

	// Puts this editor on screen in place of a removed one. An undo or a redo loads the graph again
	// (ChangeTracker.updateState -> app.loadGraphData), so the node and its editor are new objects; the
	// Vue nodes renderer keeps the node's element and its widget container (keyed by the node id), and
	// fills that container only when it mounts (frontend 1.53.6, WidgetDOM.vue: mountWidgetElement on
	// mount and on leaving linear mode). The removed editor would stay there, and its edits go nowhere.
	// The classic renderer mounts the new widget's element itself (DomWidgets.vue, keyed by widget id).
	mount() {
		if (this.root.isConnected || this.node.graph !== app.canvas?.graph) return;
		document.querySelector(`[data-node-id="${this.node.id}"] .bcv-tl`)?.replaceWith(this.root);
	}

	// ---- state -------------------------------------------------------------------------------

	// The generated frames' rate: the linked clock's audio_map_fps, else the last run's, else FRAME_RATE.
	frameRate() {
		const rate = Number(this.clock?.audio_map_fps ?? this.run?.frame_rate);
		return rate > 0 ? rate : FRAME_RATE;
	}

	unit() {
		return SNAP_FRAMES / this.frameRate();
	}

	snap(t) {
		const u = this.unit();
		return Math.round(t / u) * u;
	}

	// The timeline's length: with use_speech_length the speech's once a run has shown it (before
	// that, where the blocks end as stored), else the duration widget.
	total() {
		if (this.speechLength()) {
			const speech = Number(this.speech?.duration ?? this.run?.duration);
			if (speech > 0) return speech;
			if (this.blocks.length) return this.blocks[this.blocks.length - 1].end;
		}
		const d = Number(widget(this.node, "duration")?.value);
		return d > 0 ? d : 5;
	}

	speechLength() {
		return !!widget(this.node, "use_speech_length")?.value;
	}

	spans() {
		return spansOf(this.blocks, this.total());
	}

	// Where the drawing ends: the end line T, or the end of a block, of the speech or of a keyframe placed
	// past it.
	full() {
		const spans = this.spans();
		return Math.max(this.total(), spans[spans.length - 1].end, this.speech ? this.view.duration() : 0, ...this.keys.map((k) => this.keyTime(k)));
	}

	range() {
		return this.zoom ?? [0, this.full()];
	}

	// The first and last generated frame inside [start, end): frame n is shown at n / rate s; a time
	// within the stored resolution of a frame's time (a snapped edge, stored at 6 decimals) is on it. A span
	// that ends on the end line ends on the end frame, as a keyframe there does.
	frames(start, end) {
		const r = this.frameRate();
		const first = (t) => Math.ceil(t * r - r / STORED);
		return [first(start), Math.max(first(start), this.onEndLine(end) ? this.endFrame() : first(end) - 1)];
	}

	// The text the node encodes: the global prompt, then each kept block's text (trimmed, as the node
	// reads it) after a space.
	prompt() {
		const total = this.total();
		const parts = this.spans().filter((s) => s.start < total && s.text.trim()).map((s) => ` ${s.text.trim()}`);
		return String(widget(this.node, "global_prompt")?.value ?? "") + parts.join("");
	}

	// Called on every paint of the node, and on the events that change what it shows (graphChanged
	// among them, which every undo and redo dispatches): puts the editor on screen, reads the widget
	// value, the stored output and the widgets T depends on.
	sync() {
		this.mount();
		const timeline = widget(this.node, "timeline");
		if (timeline && !timeline.hidden) {
			timeline.hidden = true;
			this.node.setDirtyCanvas?.(true, true);
		}
		const value = String(timeline?.value ?? "");
		if (value !== this.value) {
			this.value = value;
			this.blocks = parseTimeline(value);
			this.keys = parseKeyframes(value);
			this.picked.clear();
			this.selected = Math.min(this.selected, this.spans().length - 1);
			if (!this.textMode) this.showSelected();
		}
		this.clock = linkedClock(this.node);
		const out = storedOutput(this.node);
		if (out !== this.output) {
			this.output = out;
			this.run = out?.bcv_timeline?.[0] ?? null;
			this.speech = out?.bcv_speech?.[0] ?? null;
			this.view.set(this.speech?.audio ? viewUrl(this.speech.audio) : null, this.speech);
			this.outputs++;
		}
		const state = `${value}|${this.total()}|${this.frameRate()}|${this.endFrame()}|${this.outputs}|${app.canvas?.ds?.scale}`;
		if (state !== this.state) {
			this.state = state;
			if (this.zoom) this.setZoom(this.zoom, false); // T may have moved under it
			this.draw();
		}
		this.askTokens();
	}

	setChunks(seconds) {
		this.chunks = Array.isArray(seconds) ? seconds.filter((t) => Number.isFinite(t)) : [];
		this.draw();
	}

	// Writes the blocks and the keyframes into the widget; a keyframe edit passes the blocks as they
	// are (the default's none stays none).
	commit(blocks = this.editable()) {
		const timeline = widget(this.node, "timeline");
		this.value = serializeTimeline(blocks, this.keys);
		if (timeline) {
			timeline.value = this.value;
			timeline.callback?.(this.value);
		}
		this.node.setDirtyCanvas?.(true, false);
		// an edit from a button, a menu or the gallery lands after the frontend's change tracker has
		// looked at the graph: ask it now, so the tab shows the edit (modified, an undo step of its own)
		changeTracker()?.captureCanvasState?.();
		this.askTokens();
		this.draw();
	}

	// The blocks as an editable copy: the default's one block made real, and the last block's end the
	// one it is drawn with when T has grown past it (spansOf): the edits work on the drawn spans, and
	// a block before it moved past its stored end would leave the ends out of order.
	editable() {
		if (!this.blocks.length) this.blocks = [{ end: this.total(), text: "" }];
		const last = this.blocks.length - 1;
		this.blocks[last].end = Math.max(this.blocks[last].end, this.spans()[last].end);
		return this.blocks;
	}

	select(i) {
		this.selected = i;
		if (!this.textMode) this.showSelected();
		this.draw();
	}

	showSelected() {
		const span = this.spans()[this.selected];
		if (span && this.text.value !== span.text) this.text.value = span.text;
		this.text.placeholder = "The selected block's prompt (empty: only the global prompt there)";
	}

	// ---- keyframes -----------------------------------------------------------------------------

	// Whether a time is on the end line T (to the stored resolution).
	onEndLine(t) {
		return Math.abs(t - this.total()) <= 1 / STORED;
	}

	// The frame a keyframe at t lands on (the node's rule, libs/av_timing.keyframe_frame): on the end line the
	// end frame, elsewhere the nearest multiple of SNAP_FRAMES.
	keyFrame(t) {
		return this.onEndLine(t) ? this.endFrame() : Math.round((t * this.frameRate()) / SNAP_FRAMES) * SNAP_FRAMES;
	}

	// The time a keyframe on `frame` is stored and drawn at: the end frame on the end line T, every other frame
	// at its own time; keyFrame maps it back to `frame`.
	frameTime(frame) {
		return frame === this.endFrame() ? this.total() : frame / this.frameRate();
	}

	// Where a keyframe is drawn: at the frame it lands on.
	keyTime(key) {
		return this.frameTime(this.keyFrame(key.time));
	}

	// The grid frame drawn nearest the pointer's time t (frameTime): the end frame nearest the end line, any
	// other at its own time. A drag or a drop on the end line lands on the end frame.
	frameAt(t) {
		const end = this.endFrame();
		const grid = Math.round((t * this.frameRate()) / SNAP_FRAMES) * SNAP_FRAMES;
		return grid >= end || Math.abs(t - this.total()) < Math.abs(t - grid / this.frameRate()) ? end : grid;
	}

	// The frame the video ends on: the linked clock's (clockEndFrame), else the run's (end_frame) when it ran
	// with this length, else estimated from T (the generated frames up to T, the last of them snapped up to
	// the latent grid).
	endFrame() {
		if (this.clock) return clockEndFrame(this.total(), this.clock);
		const run = this.run;
		if (run && Number.isFinite(Number(run.end_frame)) && Math.abs(Number(run.duration) - this.total()) < 1e-9) return Number(run.end_frame);
		const frames = Math.floor(+(this.total() * this.frameRate()).toFixed(6)) + 1;
		return Math.ceil((frames - 1) / SNAP_FRAMES) * SNAP_FRAMES;
	}

	// The frames the keyframes are on, but `except`'s (a keyframe on its way).
	otherFrames(except = null) {
		return this.keys.filter((k) => k !== except).map((k) => this.keyFrame(k.time));
	}

	// The keyframes off a valid frame (valid): placed before a clock or length change. Drawn red and counted
	// in the bar until they are dragged onto one; nothing moves them on its own.
	offRule() {
		const end = this.endFrame();
		return new Set(this.keys.filter((k) => !valid(this.keyFrame(k.time), this.otherFrames(k), end, this.gap)));
	}

	// Why a keyframe found no valid frame (valid), for the info line.
	spacing() {
		return `keyframes are ${this.gap} frames apart counting the start at 0, up to the end frame (${this.endFrame()})`;
	}

	// Adds keyframes of the image `names`, one after the other: each on the frame newKeyframeFrame gives,
	// or with `at` (a drop's time) on the valid frame nearest it; the images go on them in their order
	// from left to right. One with no valid frame left is not added (a notice says so). The new ones are
	// selected.
	addKeys(names, at = null) {
		const end = this.endFrame();
		const placed = this.otherFrames();
		const frames = [];
		for (let n = 0; n < names.length; n++) {
			const frame = at == null ? newKeyframeFrame(placed, end, this.gap) : nearestValidFrame(this.frameAt(at), placed, end, this.gap);
			if (frame == null) break;
			placed.push(frame);
			frames.push(frame);
		}
		frames.sort((a, b) => a - b);
		const added = frames.map((frame, i) => ({ image: names[i], time: this.frameTime(frame), enabled: true }));
		for (const key of added) this.thumbs.delete(thumbUrl(key.image)); // fetched again (thumbs)
		this.keys.push(...added);
		this.picked = new Set(added);
		if (added.length < names.length) this.flash(`No room for ${names.length - added.length} of ${names.length} image${names.length > 1 ? "s" : ""}: ${this.spacing()}`);
		if (added.length) this.commit(this.blocks);
		else this.draw();
	}

	replaceKey(key, name) {
		if (!this.keys.includes(key)) return;
		key.image = name;
		this.thumbs.delete(thumbUrl(name)); // fetched again (thumbs)
		this.picked = new Set([key]);
		this.commit(this.blocks);
	}

	// Disables the selected keyframes, or enables them when none of them is enabled.
	toggleKeys() {
		const keys = [...this.picked];
		const enabled = !keys.some((k) => k.enabled);
		for (const k of keys) k.enabled = enabled;
		if (keys.length) this.commit(this.blocks);
	}

	deleteKeys() {
		if (!this.picked.size) return;
		this.keys = this.keys.filter((k) => !this.picked.has(k));
		this.picked.clear();
		this.commit(this.blocks);
	}

	// A keyframe notice in the info line for NOTICE_MS.
	flash(text) {
		this.notice = text;
		clearTimeout(this.noticeTimer);
		this.noticeTimer = setTimeout(() => {
			this.notice = "";
			this.draw();
		}, NOTICE_MS);
		this.draw();
	}

	// The + Keyframe menu (key null) or a keyframe's Replace menu under the button `anchor`: the gallery
	// or the file chooser.
	openMenu(anchor, key) {
		const open = this.menu?.bcvAnchor === anchor;
		this.closeMenu();
		if (open) return;
		const menu = element("div", "bcv-tl-menu");
		const item = (text, title, action) => {
			const b = element("button", "", { textContent: text, title, type: "button" });
			b.addEventListener("click", () => guard(() => {
				this.closeMenu();
				action();
			}));
			menu.appendChild(b);
		};
		item("From outputs…", "Pick images of the output folder (or the input folder) in the gallery", () => this.pickImages(key));
		item("Upload…", `Upload image files into input/${UPLOAD_FOLDER}`, () => this.chooseFiles(key));
		const r = this.root.getBoundingClientRect();
		const a = anchor.getBoundingClientRect();
		const scale = r.width / (this.root.clientWidth || r.width); // the widget is drawn scaled with the graph
		menu.style.left = `${(a.left - r.left) / scale}px`;
		menu.style.top = `${(a.bottom - r.top) / scale + 2}px`;
		menu.bcvAnchor = anchor;
		this.root.appendChild(menu);
		this.menu = menu;
		// a press anywhere else closes it (one on its button toggles it)
		this.menuAway = (e) => !menu.contains(e.target) && e.target !== anchor && guard(() => this.closeMenu());
		document.addEventListener("pointerdown", this.menuAway, true);
	}

	closeMenu() {
		document.removeEventListener("pointerdown", this.menuAway, true);
		this.menu?.remove();
		this.menu = null;
	}

	// The gallery: several images added (key null), or one replacing `key`'s.
	pickImages(key) {
		this.gallery = openGallery({
			title: key ? `Replace ${shownName(key.image)}` : "Add keyframes",
			multiple: !key,
			action: key ? "Replace" : "Add",
			onPick: (names) => guard(() => (key ? this.replaceKey(key, names[0]) : this.addKeys(names))),
		});
	}

	// The file chooser: image files uploaded and added (key null), or one replacing `key`'s.
	chooseFiles(key) {
		const input = element("input", "", { type: "file", accept: IMAGE_TYPES.join(","), multiple: !key });
		input.onchange = () => guard(() => this.upload([...(input.files ?? [])], key, null));
		input.click();
	}

	// Uploads `files` (the image ones) into input/UPLOAD_FOLDER, then adds them (at `at`, a drop's time)
	// or puts the first in `key`'s place.
	async upload(files, key, at) {
		const images = files.filter((f) => IMAGE_TYPES.includes(f.type));
		if (images.length < files.length) this.flash(`${files.length - images.length} files are not PNG, JPEG or WebP images: left out`);
		const names = [];
		for (const file of key ? images.slice(0, 1) : images) {
			const name = await uploadInput(file, "Prompt Timeline", UPLOAD_FOLDER);
			if (name != null) names.push(name);
		}
		if (!names.length) return;
		if (key) this.replaceKey(key, names[0]);
		else this.addKeys(names, at);
	}

	// A drag over the canvas: image files, or an image of the queue / media assets panel (its data can
	// be read only on the drop), marked where it would land; null when it left.
	dragOver(e) {
		const types = e?.dataTransfer?.types;
		const takes = types?.includes?.("Files") || types?.includes?.(ASSET_INFO);
		const at = takes ? this.t(this.local(e)[0]) : null;
		if (takes) {
			e.preventDefault();
			e.stopPropagation();
			e.dataTransfer.dropEffect = "copy";
		}
		if (at !== this.dropAt) {
			this.dropAt = at;
			this.draw();
		}
	}

	drop(e) {
		const at = this.dropAt ?? this.t(this.local(e)[0]);
		this.dragOver(null);
		const files = [...(e.dataTransfer?.files ?? [])];
		const asset = files.length ? null : draggedAsset(e, { kind: "image" });
		if (!files.length && !asset) return; // not ours: the canvas takes it
		e.preventDefault();
		e.stopPropagation();
		if (asset) this.dropAsset(asset, at);
		else this.upload(files, null, at);
	}

	// An image dragged from the queue / media assets panel, added at `at` where it is (input/, "[output]"),
	// but a file of temp/ (a preview: core empties temp/ at startup), which is copied into input/UPLOAD_FOLDER
	// as an upload first.
	async dropAsset(asset, at) {
		if (asset.type !== "temp") return this.addKeys([assetValue(asset)], at);
		const resp = await fetch(viewUrl(asset));
		if (!resp.ok) return this.flash(`${asset.filename} could not be read from temp/ (${resp.status} ${resp.statusText}): not added`);
		const blob = await resp.blob();
		await this.upload([new File([blob], asset.filename, { type: blob.type })], null, at);
	}

	// The thumbnail of a keyframe's image: an <img> once loaded, "failed" for a missing or unreadable
	// file, null while it loads.
	thumbImage(name) {
		const url = thumbUrl(name);
		let image = this.thumbs.get(url);
		if (!image) {
			image = new Image();
			image.onload = () => this.draw();
			image.onerror = () => {
				image.bcvFailed = true;
				this.draw();
			};
			image.src = url;
			this.thumbs.set(url, image);
		}
		if (image.bcvFailed) return "failed";
		return image.complete && image.naturalWidth ? image : null;
	}

	// The keyframes by where they are drawn (keyTime), each with its box [x, width] in the lane (keyBoxes): its
	// thumbnail's width (the lane's height minus 4, at the image's aspect, 16 to 64 px; 28 while it loads) at most.
	boxedKeys() {
		const h = this.lanes().keys[1];
		const keys = [...this.keys].sort((a, b) => this.keyTime(a) - this.keyTime(b));
		const widths = keys.map((key) => {
			const image = this.thumbImage(key.image);
			return image?.naturalWidth ? Math.min(64, Math.max(16, ((h - 4) * image.naturalWidth) / image.naturalHeight)) : 28;
		});
		const boxes = keyBoxes(keys.map((key) => this.x(this.keyTime(key))), widths, PAD, PAD + this.width());
		return keys.map((key, i) => ({ key, box: boxes[i] }));
	}

	// The keyframe whose box is under x (within 2 px; the nearest), but `except`, or null.
	keyAt(x, except = null) {
		let best = null;
		for (const { key, box: [bx, bw] } of this.boxedKeys()) {
			const d = Math.max(bx - x, x - bx - bw, 0);
			if (key !== except && d <= 2 && (best == null || d < best.d)) best = { key, d };
		}
		return best?.key ?? null;
	}

	// Where a keyframe dragged to x lands: {swap: the keyframe} over another keyframe's box, else {frame:
	// the valid frame nearest the pointer}; null when there is none.
	keyTarget(key, x) {
		const other = this.keyAt(x, key);
		if (other) return { swap: other };
		const frame = nearestValidFrame(this.frameAt(this.t(x)), this.otherFrames(key), this.endFrame(), this.gap);
		return frame == null ? null : { frame };
	}

	// Moves a dragged keyframe to its target (keyTarget): another keyframe's time, which takes its own, or
	// the target frame.
	dropKey(key, to) {
		if (to?.swap) [key.time, to.swap.time] = [to.swap.time, key.time];
		else if (to) key.time = this.frameTime(to.frame);
		else return;
		this.commit(this.blocks);
	}

	// ---- edits ---------------------------------------------------------------------------------

	// Splits block i at t (snapped, both parts at least one snap step); false when it is too short.
	splitAt(i, t) {
		const span = this.spans()[i];
		const u = this.unit();
		if (!span || span.end - span.start < 2 * u - 1e-9) return false;
		const at = Math.min(Math.max(this.snap(t), span.start + u), span.end - u);
		const blocks = this.editable();
		blocks.splice(i + 1, 0, { end: span.end, text: "" });
		blocks[i].end = at;
		this.mark = null;
		this.select(i + 1);
		this.commit();
		this.text.focus();
		this.untouched = true;
		return true;
	}

	// The last block that starts before T.
	lastKept() {
		const total = this.total();
		const spans = this.spans();
		let i = spans.length - 1;
		while (i > 0 && spans[i].start >= total) i--;
		return i;
	}

	add() {
		const i = this.lastKept();
		const span = this.spans()[i];
		this.splitAt(i, (span.start + Math.min(span.end, this.total())) / 2);
	}

	split() {
		const span = this.spans()[this.selected];
		if (!span) return;
		const inside = this.mark != null && this.mark > span.start && this.mark < span.end;
		this.splitAt(this.selected, inside ? this.mark : (span.start + span.end) / 2);
	}

	remove() {
		const spans = this.spans();
		const i = this.selected;
		if (spans.length < 2) return;
		const blocks = this.editable();
		if (i > 0) blocks[i - 1].end = blocks[i].end;
		blocks.splice(i, 1);
		this.mark = null;
		this.select(Math.max(0, i - 1));
		this.commit();
	}

	equalize() {
		const total = this.total();
		const n = this.lastKept() + 1;
		if (n < 2) return;
		const snapping = total / n >= this.unit();
		const blocks = this.editable();
		for (let k = 0; k < n - 1; k++) {
			const end = (total * (k + 1)) / n;
			blocks[k].end = snapping ? this.snap(end) : end;
		}
		// the last kept block ends at T; a block past T keeps its own end, which is past T
		blocks[n - 1].end = total;
		this.mark = null;
		this.commit();
	}

	// The block boundary nearest x, 0 (before the first block) to the number of blocks (after the last):
	// where a block dragged there goes.
	boundaryAt(x) {
		const spans = this.spans();
		const bounds = [...spans.map((s) => s.start), spans[spans.length - 1].end];
		let best = 0;
		bounds.forEach((t, i) => {
			if (Math.abs(this.x(t) - x) < Math.abs(this.x(bounds[best]) - x)) best = i;
		});
		return best;
	}

	// Moves block `from`, its prompt and its length, to the boundary `to` (boundaryAt): the blocks stay
	// contiguous from 0, in their new order.
	moveBlock(from, to) {
		if (to == null || to === from || to === from + 1) return;
		const blocks = this.editable();
		const items = blocks.map((b, i) => ({ length: b.end - (i ? blocks[i - 1].end : 0), text: b.text }));
		const [item] = items.splice(from, 1);
		const at = to > from ? to - 1 : to;
		items.splice(at, 0, item);
		let end = 0;
		this.blocks = items.map((it) => ({ end: round((end += it.length)), text: it.text }));
		this.mark = null;
		this.select(at);
		this.commit();
	}

	// Moves the edge after block i to t (snapped, each side at least one snap step).
	moveEdge(i, t) {
		const spans = this.spans();
		const u = this.unit();
		const lo = spans[i].start + u;
		const hi = spans[i + 1].end - u;
		if (hi < lo) return;
		this.editable()[i].end = Math.min(Math.max(this.snap(t), lo), hi);
		this.draw();
	}

	toggleText() {
		if (this.textMode) {
			clearTimeout(this.textTimer);
			if (!this.readText()) return; // stays until the lines read
			this.textMode = false;
			this.showSelected();
		} else {
			this.textMode = true;
			this.text.value = timelineText(this.spans());
			this.text.placeholder = "0-2.5: a man walks in\n2.5-6: he sits down";
			this.textError = "";
		}
		this.textButton.classList.toggle("on", this.textMode);
		this.draw();
	}

	// Text mode's lines into the blocks; false (and the error shown) when they do not read.
	readText() {
		const parsed = parseTimelineText(this.text.value, this.unit());
		this.textError = parsed.error ?? "";
		if (parsed.error) {
			this.draw();
			return false;
		}
		this.blocks = parsed.blocks;
		this.selected = Math.min(this.selected, this.blocks.length - 1);
		this.commit();
		return true;
	}

	typed() {
		this.untouched = false;
		if (this.textMode) {
			clearTimeout(this.textTimer);
			this.textTimer = setTimeout(() => guard(() => this.readText()), TEXT_DELAY);
			return;
		}
		this.editable()[this.selected].text = this.text.value;
		this.commit();
	}

	// Cmd/Ctrl+Z, Cmd/Ctrl+Shift+Z and Ctrl+Y in the prompt box a split focused, before anything is typed in
	// it, are the graph's undo and redo, so the first one undoes the split. The frontend leaves those keys to a
	// focused text box for its own text undo, unless an auto queue on change runs (frontend 1.53.6,
	// changeTracker.ts: its keydown handler reads the focused element as the key is pressed and returns for an
	// INPUT or a textarea; blurring the box here would come after that read), so the box asks the change
	// tracker itself, whose undoRedo reads the key as that handler does.
	undoKey(e) {
		const key = e.key?.toUpperCase();
		const undoRedo = (e.ctrlKey || e.metaKey) && !e.altKey && (key === "Z" || (key === "Y" && !e.shiftKey));
		const queueOnChange = app.ui?.autoQueueEnabled && app.ui.autoQueueMode !== "instant"; // the frontend takes it
		if (!this.untouched || !undoRedo || e.repeat || queueOnChange) return;
		e.preventDefault();
		changeTracker()?.undoRedo(e);
	}

	// ---- view ----------------------------------------------------------------------------------

	// Shows [from, to] (null: everything), kept inside the timeline and at least MIN_VIEW wide.
	setZoom(range, draw = true) {
		const full = this.full();
		if (range) {
			const span = Math.min(Math.max(range[1] - range[0], Math.min(MIN_VIEW, full)), full);
			const from = Math.min(Math.max(range[0], 0), full - span);
			range = span >= full - 1e-9 ? null : [from, from + span];
		}
		this.zoom = range;
		if (draw) this.draw();
	}

	zoomAt(t, factor) {
		const [from, to] = this.range();
		const span = (to - from) * factor;
		this.setZoom([t - (t - from) * factor, t - (t - from) * factor + span]);
	}

	scrollBy(dt) {
		const [from, to] = this.range();
		this.setZoom([from + dt, to + dt]);
	}

	// ---- playback ------------------------------------------------------------------------------

	togglePlay() {
		this.view.player.toggle();
		this.draw();
	}

	seek(t) {
		this.view.player.seek(Math.min(Math.max(t, 0), this.view.duration()));
		this.draw();
	}

	// ---- geometry ------------------------------------------------------------------------------

	lanes() {
		let y = 0;
		const lane = (h) => {
			const at = [y, h];
			y += h + GAP;
			return at;
		};
		const lanes = { ruler: lane(RULER_H), keys: lane(KEY_H) };
		lanes.blocks = lane(BLOCK_H);
		if (this.speech) lanes.speech = lane(SPEECH_H);
		if (this.chunks.length) lanes.chunks = lane(CHUNK_H);
		if (this.zoom) lanes.scroll = lane(SCROLL_H);
		lanes.height = y - GAP;
		return lanes;
	}

	width() {
		return Math.max(1, this.canvas.clientWidth - 2 * PAD);
	}

	x(t) {
		const [from, to] = this.range();
		return PAD + ((t - from) / (to - from)) * this.width();
	}

	t(x) {
		const [from, to] = this.range();
		return from + ((x - PAD) / this.width()) * (to - from);
	}

	laneAt(y) {
		const lanes = this.lanes();
		return ["ruler", "keys", "blocks", "speech", "chunks", "scroll"].find((name) => lanes[name] && y >= lanes[name][0] - 1 && y < lanes[name][0] + lanes[name][1] + 2) ?? null;
	}

	// The edge after block i within EDGE px of x, or null (the last block's end is T: not an edge).
	edgeAt(x) {
		const spans = this.spans();
		let best = null;
		for (let i = 0; i < spans.length - 1; i++) {
			const d = Math.abs(this.x(spans[i].end) - x);
			if (d <= EDGE && (best == null || d < best.d)) best = { i, d };
		}
		return best?.i ?? null;
	}

	spanAt(t) {
		const spans = this.spans();
		const i = spans.findIndex((s) => t < s.end);
		return i < 0 ? spans.length - 1 : i;
	}

	thumb() {
		const [from, to] = this.range();
		const full = this.full();
		const w = this.width();
		return [PAD + (from / full) * w, Math.max(16, ((to - from) / full) * w)];
	}

	// ---- pointer -------------------------------------------------------------------------------

	local(e) {
		const r = this.canvas.getBoundingClientRect();
		// the widget is drawn scaled with the graph: back to its own pixels
		return [((e.clientX - r.left) * this.canvas.clientWidth) / r.width, ((e.clientY - r.top) * this.canvas.clientHeight) / r.height];
	}

	down(e) {
		if (e.button !== 0) return;
		const [x, y] = this.local(e);
		const lane = this.laneAt(y);
		if (!lane) return;
		e.preventDefault();
		this.canvas.setPointerCapture(e.pointerId);
		const t = this.t(x);
		if (lane === "scroll") {
			const [tx, tw] = this.thumb();
			const grab = x >= tx && x <= tx + tw ? x - tx : tw / 2;
			this.drag = { kind: "scroll", grab };
			this.dragScroll(x);
		} else if (lane === "ruler") {
			this.drag = { kind: "ruler", x0: x, range: this.range(), moved: false };
		} else if (lane === "keys") {
			const key = this.keyAt(x);
			if (e.shiftKey || e.ctrlKey || e.metaKey) {
				// adds the keyframe to the selection, or takes it out
				if (key && !this.picked.delete(key)) this.picked.add(key);
			} else if (!key) this.picked.clear();
			else {
				// a keyframe of a selection stays in it until the press ends as a click
				if (!this.picked.has(key)) this.picked = new Set([key]);
				this.drag = { kind: "key", key, x0: x, moved: false, to: null };
			}
		} else if (lane === "blocks") {
			this.picked.clear();
			const edge = this.edgeAt(x);
			if (edge != null) this.drag = { kind: "edge", index: edge };
			else {
				const i = this.spanAt(t);
				this.mark = this.snap(t);
				this.select(i);
				// text mode edits the blocks as lines, as it does Add, Split, Delete and Equalize
				if (!this.textMode) this.drag = { kind: "block", index: i, x0: x, moved: false, to: null };
			}
		} else if (lane === "speech") {
			const line = this.view.lineAt(t);
			if (line && this.view.player.clip()) this.view.playLine(line);
			else {
				this.drag = { kind: "seek" };
				this.seek(t);
			}
		} else if (lane === "chunks") {
			this.drag = { kind: "seek" };
			this.seek(t);
		}
		this.draw();
	}

	move(e) {
		const [x, y] = this.local(e);
		const d = this.drag;
		if (d?.kind === "edge") this.moveEdge(d.index, this.t(x));
		else if (d?.kind === "key" && (d.moved || Math.abs(x - d.x0) > DRAG_PX)) {
			d.moved = true;
			this.picked = new Set([d.key]);
			d.to = this.keyTarget(d.key, x);
		} else if (d?.kind === "block" && (d.moved || Math.abs(x - d.x0) > DRAG_PX)) {
			d.moved = true;
			d.to = this.boundaryAt(x);
		}
		else if (d?.kind === "seek") this.seek(this.t(x));
		else if (d?.kind === "scroll") this.dragScroll(x);
		else if (d?.kind === "ruler" && (d.moved || Math.abs(x - d.x0) > 3)) {
			d.moved = true;
			const [from, to] = d.range;
			const dt = ((d.x0 - x) / this.width()) * (to - from);
			this.setZoom([from + dt, to + dt]);
		}
		this.hover(x, y);
	}

	up(e) {
		const d = this.drag;
		if (!d) return;
		this.drag = null;
		if (this.canvas.hasPointerCapture?.(e.pointerId)) this.canvas.releasePointerCapture(e.pointerId);
		if (d.kind === "edge") {
			this.commit();
			if (!this.textMode) this.showSelected();
		} else if (d.kind === "key") {
			if (!d.moved) this.picked = new Set([d.key]);
			else if (e.type === "pointerup") this.dropKey(d.key, d.to);
		} else if (d.kind === "block") {
			if (d.moved && e.type === "pointerup") this.moveBlock(d.index, d.to);
		} else if (d.kind === "ruler" && !d.moved && e.type === "pointerup") this.seek(this.t(this.local(e)[0]));
		this.draw();
	}

	dragScroll(x) {
		const [from, to] = this.range();
		const full = this.full();
		const start = ((x - this.drag.grab - PAD) / this.width()) * full;
		this.setZoom([start, start + (to - from)]);
	}

	doubleClick(e) {
		const [x, y] = this.local(e);
		if (this.laneAt(y) !== "blocks" || this.edgeAt(x) != null) return;
		const t = this.t(x);
		this.splitAt(this.spanAt(t), t);
	}

	hover(x, y) {
		this.hoverX = x;
		let cursor = "default";
		let title = "";
		if (x != null) {
			const lane = this.laneAt(y);
			// the tooltip over the start image's box
			const key = lane === "keys" && !this.drag ? this.keyAt(x) : null;
			if (key && this.keyFrame(key.time) === 0) title = `${shownName(key.image)}: ${START_ROLE}`;
			if (this.drag?.kind === "edge" || (lane === "blocks" && this.edgeAt(x) != null)) cursor = "col-resize";
			else if (["block", "key"].includes(this.drag?.kind) && this.drag.moved) cursor = "grabbing";
			else if (lane === "blocks" || (lane === "keys" && this.keyAt(x)) || (lane === "speech" && this.view.lineAt(this.t(x)))) cursor = "pointer";
			else if (lane === "ruler" || lane === "scroll") cursor = this.drag ? "grabbing" : "grab";
		}
		this.canvas.style.cursor = cursor;
		if (this.canvas.title !== title) this.canvas.title = title;
		this.draw();
	}

	// The wheel over the lanes (editorWheel): a pinch or ctrl + wheel zooms the graph, the rest the timeline.
	wheel(e) {
		e.preventDefault();
		e.stopPropagation();
		if (e.ctrlKey || e.metaKey) {
			app.canvas?.processMouseWheel(e);
			return;
		}
		const scale = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
		const [from, to] = this.range();
		const sideways = e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY);
		if (sideways) this.scrollBy((((e.shiftKey ? e.deltaY || e.deltaX : e.deltaX) * scale) / this.width()) * (to - from));
		else this.zoomAt(this.t(this.local(e)[0]), Math.exp(e.deltaY * scale * 0.0015));
	}

	// The wheel over the text box (editorWheel): it scrolls itself when it can (the browser's own scroll, the
	// event stopped on its way to the graph), else the wheel goes to the graph (the frontend's own text boxes do
	// the same).
	textWheel(e) {
		const t = this.text;
		if (!e.ctrlKey && !e.metaKey && Math.abs(e.deltaY) >= Math.abs(e.deltaX) && t.scrollHeight > t.clientHeight) {
			e.stopPropagation();
			return;
		}
		e.preventDefault();
		e.stopPropagation();
		app.canvas?.processMouseWheel(e);
	}

	// ---- tokens --------------------------------------------------------------------------------

	askTokens() {
		const text = this.prompt();
		if (text === this.tokens.asked) return;
		this.tokens.asked = text;
		clearTimeout(this.tokens.timer);
		this.tokens.timer = setTimeout(() => guard(() => this.countTokens(text)), TOKEN_DELAY);
	}

	async countTokens(text) {
		let shown = { text: "no count", over: false, title: "" };
		try {
			const resp = await api.fetchApi(TOKENS_ROUTE, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
			if (resp.ok) {
				const { count, limit, reason } = await resp.json();
				if (count === null) shown.title = reason;
				else shown = { text: `${count} / ${limit} tokens`, over: count > limit, title: count > limit ? `Over ${limit} tokens: the text encoder cuts the prompt there` : "Tokens of the prompt the node encodes (the global prompt and the blocks' texts)" };
			} else shown.title = `${resp.status}: ${await resp.text()}`;
		} catch (e) {
			shown.title = String(e);
		}
		if (text !== this.tokens.asked) return; // a newer count is on its way
		Object.assign(this.tokens, shown);
		this.draw();
	}

	// ---- paint ---------------------------------------------------------------------------------

	draw() {
		if (this.frame) return;
		this.frame = requestAnimationFrame(() => {
			this.frame = null;
			guard(() => this.paint());
		});
	}

	paint() {
		this.paintControls();
		const c = this.canvas;
		const lanes = this.lanes();
		const cssW = c.clientWidth;
		if (!cssW) return;
		if (c.style.height !== `${lanes.height}px`) {
			c.style.height = `${lanes.height}px`;
			this.node.setDirtyCanvas?.(true, true); // the editor's minimum height changed
		}
		const scale = (window.devicePixelRatio || 1) * Math.min(4, Math.max(1, app.canvas?.ds?.scale ?? 1));
		const bw = Math.round(cssW * scale);
		const bh = Math.round(lanes.height * scale);
		if (c.width !== bw || c.height !== bh) {
			c.width = bw;
			c.height = bh;
		}
		const ctx = c.getContext("2d");
		ctx.setTransform(scale, 0, 0, scale, 0, 0);
		ctx.clearRect(0, 0, cssW, lanes.height);
		this.paintRuler(ctx, lanes.ruler);
		if (lanes.keys) this.paintKeys(ctx, lanes.keys);
		this.paintBlocks(ctx, lanes.blocks);
		if (lanes.speech) this.paintSpeech(ctx, lanes.speech);
		if (lanes.chunks) this.paintChunks(ctx, lanes.chunks);
		this.paintPast(ctx, lanes);
		this.paintPlayhead(ctx, lanes);
		this.paintHover(ctx, lanes.ruler);
		if (lanes.scroll) this.paintScroll(ctx, lanes.scroll);
	}

	paintControls() {
		const spans = this.spans();
		const total = this.total();
		const u = this.unit();
		const kept = spans[this.lastKept()];
		const selected = spans[this.selected];
		const speech = !!this.view.url;
		const playing = this.view.playing();
		this.playButton.disabled = !speech || !this.view.player.clip();
		this.playButton.textContent = playing ? "❚❚" : "▶";
		this.playButton.title = speech ? "Play / pause the speech" : "Run the workflow with a speech connected to hear it here";
		this.addButton.disabled = this.textMode || !kept || Math.min(kept.end, total) - kept.start < 2 * u - 1e-9;
		this.splitButton.disabled = this.textMode || !selected || selected.end - selected.start < 2 * u - 1e-9;
		this.deleteButton.disabled = this.textMode || spans.length < 2;
		this.equalizeButton.disabled = this.textMode || this.lastKept() < 1;
		this.fitButton.disabled = !this.zoom;
		const picked = [...this.picked];
		this.enableKeyButton.disabled = !picked.length;
		this.enableKeyButton.textContent = picked.length && !picked.some((k) => k.enabled) ? "Enable" : "Disable";
		this.replaceKeyButton.disabled = picked.length !== 1;
		this.deleteKeyButton.disabled = !picked.length;
		const off = this.keys.filter((k) => !k.enabled).length;
		const moving = this.offRule().size;
		const count = this.keys.length ? `${this.keys.length} keyframe${this.keys.length > 1 ? "s" : ""}${off ? ` · ${off} disabled` : ""}` : "";
		this.keyCount.textContent = moving ? `${moving} keyframe${moving > 1 ? "s need" : " needs"} moving · ${count}` : count;
		this.keyCount.title = moving ? `Drawn red: drag them onto a valid frame (${this.spacing()})` : "";
		this.keyCount.classList.toggle("over", !!moving);

		const rate = shortNumber(this.frameRate());
		const length = `${shortNumber(total)} s${this.speechLength() ? (this.speech ? " (speech)" : " (speech: after a run)") : ""}`;
		this.time.textContent = speech ? `${this.view.time().toFixed(2)} / ${length} · ${rate} fps` : `${length} · ${rate} fps`;
		const source = this.clock ? "the linked AV Clock" : Number(this.run?.frame_rate) > 0 ? "the last run's clock" : "no AV Clock found: the default clock";
		this.time.title = `Generated frames at ${rate} fps (${source}); block edges and keyframes snap to ${SNAP_FRAMES} frames (${shortNumber(u)} s)`;

		this.info.classList.toggle("error", this.textMode ? !!this.textError : (this.drag?.kind === "key" && this.drag.moved && !this.drag.to) || !!this.notice);
		this.info.title = "";
		const held = this.drag?.kind === "key" && this.drag.moved ? this.drag : null;
		if (this.textMode) {
			this.info.textContent = this.textError || 'One line per block, "start-end: text" in seconds; a block lasts until the next one starts';
		} else if (held) {
			const [to, name] = [held.to, shownName(held.key.image)];
			if (!to) this.info.textContent = `No valid frame: ${this.spacing()}`;
			else if (to.swap) this.info.textContent = `${name} and ${shownName(to.swap.image)} change places: frames ${this.keyFrame(held.key.time)} ⇄ ${this.keyFrame(to.swap.time)}`;
			else this.info.textContent = `${name} → frame ${to.frame}`;
		} else if (this.notice) {
			this.info.textContent = this.notice;
		} else if (picked.length === 1) {
			const [key] = picked;
			const frame = this.keyFrame(key.time);
			const end = this.endFrame();
			// a keyframe placed before a clock or length change can be off the rule: shown, to drag it back on
			const where = frame > end ? ` · past the end (frame ${end}): the run refuses it` : !valid(frame, this.otherFrames(key), end, this.gap) ? ` · closer than ${this.gap} frames to another keyframe or the start: drag it` : frame === end ? " · on the end: the video ends on it" : frame === 0 ? ` · ${START_ROLE}` : "";
			const missing = this.thumbImage(key.image) === "failed" ? " · missing or unreadable: replace it" : "";
			this.info.textContent = `${shownName(key.image)} · ${shortNumber(key.time)} s · frame ${frame}${key.enabled ? "" : " · disabled: skipped at run time"}${where}${missing}`;
			this.info.title = frame === 0 ? `${key.image}: ${START_ROLE}` : key.image;
		} else if (picked.length) {
			const disabled = picked.filter((k) => !k.enabled).length;
			this.info.textContent = `${picked.length} keyframes selected${disabled ? ` · ${disabled} disabled` : ""}`;
		} else if (selected) {
			const [first, last] = this.frames(selected.start, selected.end);
			const past = selected.start >= total ? " · past the duration: not generated" : selected.end > total ? ` · cut at ${shortNumber(total)} s` : "";
			this.info.textContent = `Block ${this.selected + 1} of ${spans.length} · ${shortNumber(selected.start)}–${shortNumber(selected.end)} s · frames ${first}–${last}${past}`;
		}
		this.meter.textContent = this.tokens.text;
		this.meter.title = this.tokens.title;
		this.meter.classList.toggle("over", this.tokens.over);
	}

	paintRuler(ctx, [y, h]) {
		const [from, to] = this.range();
		const w = this.width();
		const perSecond = w / (to - from);
		const step = STEPS.find((s) => s * perSecond >= 56) ?? STEPS[STEPS.length - 1];
		const u = this.unit();
		ctx.fillStyle = "#1d1d1d";
		ctx.fillRect(0, y, this.canvas.clientWidth, h);
		// the snap grid when it is wide enough to see, else fifths of the label step
		const minor = u * perSecond >= 6 ? u : (step / 5) * perSecond >= 5 ? step / 5 : null;
		ctx.fillStyle = "#3a3a3a";
		if (minor) for (let k = Math.ceil(from / minor); k * minor <= to; k++) ctx.fillRect(Math.round(this.x(k * minor)), y + h - 4, 1, 4);
		ctx.font = "10px sans-serif";
		ctx.textBaseline = "middle";
		ctx.textAlign = "left";
		for (let k = Math.ceil(from / step - 1e-9); k * step <= to + 1e-9; k++) {
			const x = Math.round(this.x(k * step));
			ctx.fillStyle = "#666";
			ctx.fillRect(x, y + h - 8, 1, 8);
			// a label that would run off the lane's end (a tick on it) is left out: the end mark is there
			const label = clock(k * step, step);
			if (x + 3 + ctx.measureText(label).width > PAD + w) continue;
			ctx.fillStyle = "#999";
			ctx.fillText(label, x + 3, y + h / 2 - 1);
		}
	}

	// Where the pointer is, over the ruler at y, h high: its time and frame at the ruler's end, over the end mark.
	paintHover(ctx, [y, h]) {
		const w = this.width();
		if (this.hoverX != null && this.hoverX >= PAD && this.hoverX <= PAD + w) {
			const t = this.t(this.hoverX);
			// the generated frame on screen at t
			const label = `${t.toFixed(2)} s · frame ${Math.max(0, Math.floor(t * this.frameRate() + 1e-6))}`;
			ctx.font = "bold 10px sans-serif";
			ctx.textBaseline = "middle";
			ctx.textAlign = "right";
			const lw = ctx.measureText(label).width + 8;
			ctx.fillStyle = "rgba(29,29,29,.95)";
			ctx.fillRect(PAD + w - lw, y, lw, h);
			ctx.fillStyle = "#ddd";
			ctx.fillText(label, PAD + w - 4, y + h / 2);
			ctx.fillStyle = "rgba(255,255,255,.25)";
			ctx.fillRect(Math.round(this.hoverX), y, 1, h);
		}
	}

	paintKeys(ctx, [y, h]) {
		ctx.fillStyle = "#1b1b1b";
		ctx.fillRect(PAD, y, this.width(), h);
		const end = this.endFrame();
		const off = this.offRule();
		ctx.save();
		ctx.beginPath();
		ctx.rect(PAD, y, this.width(), h);
		ctx.clip();
		ctx.font = "bold 9px sans-serif";
		ctx.textBaseline = "bottom";
		ctx.textAlign = "center";
		if (!this.keys.length && this.dropAt == null) {
			ctx.font = "italic 11px sans-serif";
			ctx.textBaseline = "middle";
			ctx.fillStyle = "#777";
			ctx.fillText(fitText(ctx, "Keyframes: + Keyframe, or drop images here (the first goes to 0 s: the start image)", this.width() - 8), PAD + this.width() / 2, y + h / 2);
		}
		const held = this.drag?.kind === "key" && this.drag.moved ? this.drag : null;
		const boxed = this.boxedKeys();
		// numbered in time order after the start image's, which is labelled START_LABEL
		const counted = boxed.length && this.keyFrame(boxed[0].key.time) === 0 ? 0 : 1;
		boxed.forEach(({ key, box: [bx, bw] }, i) => {
			const image = this.thumbImage(key.image);
			const picked = this.picked.has(key);
			const start = this.keyFrame(key.time) === 0;
			// a missing or unreadable file, or a keyframe off a valid frame (offRule)
			const red = image === "failed" || off.has(key);
			ctx.globalAlpha = key.enabled ? 1 : 0.35;
			ctx.fillStyle = off.has(key) ? "#ff6b6b" : "#e0c050";
			ctx.fillRect(Math.round(this.x(this.keyTime(key))) - 1, y, 2, h);
			if (image && image !== "failed") {
				// the image inside the box, its aspect kept
				const scale = Math.min(bw / image.naturalWidth, (h - 4) / image.naturalHeight);
				const [iw, ih] = [image.naturalWidth * scale, image.naturalHeight * scale];
				ctx.drawImage(image, bx + (bw - iw) / 2, y + 2 + (h - 4 - ih) / 2, iw, ih);
			} else {
				ctx.fillStyle = image === "failed" ? "#5a1f1f" : "#333";
				ctx.fillRect(bx, y + 2, bw, h - 4);
			}
			ctx.globalAlpha = 1;
			// the state in the outline, readable at any width: red a missing file or a keyframe that needs moving,
			// white selected (inside the red one when both), grey disabled, else yellow; dashed disabled
			ctx.strokeStyle = red ? "#ff6b6b" : picked ? "#fff" : key.enabled ? "#e0c050" : "#999";
			const line = picked || red ? 2 : 1;
			ctx.lineWidth = line;
			ctx.setLineDash(key.enabled ? [] : [3, 2]);
			ctx.strokeRect(bx + line / 2, y + 2 + line / 2, bw - line, h - 4 - line);
			ctx.setLineDash([]);
			if (red && picked && bw > 8) {
				ctx.strokeStyle = "#fff";
				ctx.lineWidth = 1;
				ctx.strokeRect(bx + 3.5, y + 5.5, bw - 7, h - 11);
			}
			if (start) {
				// the start image: a corner flag in its own colour
				ctx.fillStyle = START_COLOR;
				ctx.beginPath();
				ctx.moveTo(bx, y + 2);
				ctx.lineTo(bx + 10, y + 2);
				ctx.lineTo(bx, y + 12);
				ctx.closePath();
				ctx.fill();
			}
			if (bw >= 18) {
				ctx.fillStyle = "rgba(0,0,0,.7)";
				ctx.fillRect(bx + 1, y + h - 14, bw - 2, 11);
				ctx.fillStyle = start ? START_COLOR : "#fff";
				ctx.fillText(fitText(ctx, start ? START_LABEL : `#${i + counted}`, bw - 2), bx + bw / 2, y + h - 3);
			}
			if (held?.key === key) heldOutline(ctx, bx, y, bw, h, held.to ? "#4a90e2" : "#ff6b6b");
			else if (held?.to?.swap === key) heldOutline(ctx, bx, y, bw, h, "#4a90e2");
		});
		// where the keyframe in the hand lands: the frame, or the place of the keyframe it changes places with
		const to = held?.to;
		if (to && (to.swap || to.frame !== this.keyFrame(held.key.time))) this.landing(ctx, to.swap ? this.keyTime(to.swap) : this.frameTime(to.frame), y, h);
		// where a dragged image would land
		if (this.dropAt != null) {
			const frame = nearestValidFrame(this.frameAt(this.dropAt), this.otherFrames(), end, this.gap);
			if (frame != null) this.landing(ctx, this.frameTime(frame), y, h);
		}
		ctx.restore();
	}

	paintBlocks(ctx, [y, h]) {
		const spans = this.spans();
		const total = this.total();
		const [from, to] = this.range();
		const active = this.view.playing() ? this.spanAt(this.view.time()) : -1;
		ctx.save();
		ctx.beginPath();
		ctx.rect(PAD, y, this.width(), h);
		ctx.clip();
		spans.forEach((s, i) => {
			if (s.end <= from || s.start >= to) return;
			const x0 = this.x(s.start) + 1;
			const x1 = this.x(s.end) - 1;
			const w = x1 - x0;
			if (w <= 0) return;
			const past = s.start >= total;
			const empty = !s.text.trim();
			const color = empty ? "#5a5a5a" : BLOCK_COLORS[i % BLOCK_COLORS.length];
			ctx.fillStyle = rgba(color, past ? 0.3 : i === this.selected ? 0.95 : i === active ? 0.85 : 0.62);
			ctx.beginPath();
			ctx.roundRect(x0, y + 1, w, h - 2, 3);
			ctx.fill();
			if (empty) hatch(ctx, x0, y + 1, w, h - 2, "rgba(255,255,255,.07)");
			if (i === active) {
				ctx.fillStyle = "rgba(255,255,255,.85)";
				ctx.fillRect(x0, y + 1, w, 3);
			}
			if (i === this.selected) {
				ctx.strokeStyle = "#fff";
				ctx.lineWidth = 2;
				ctx.beginPath();
				ctx.roundRect(x0 + 1, y + 2, w - 2, h - 4, 3);
				ctx.stroke();
			}
			// the label: number and frames, then the text
			const tx = Math.max(x0, PAD) + 5;
			const room = x1 - tx - 4;
			if (room < 12) return;
			const [first, last] = this.frames(s.start, s.end);
			ctx.textAlign = "left";
			ctx.textBaseline = "top";
			ctx.font = "bold 10px sans-serif";
			ctx.fillStyle = past ? "#888" : "#fff";
			ctx.fillText(fitText(ctx, `#${i + 1}  ${first}–${last}`, room), tx, y + 6);
			ctx.font = empty ? "italic 11px sans-serif" : "11px sans-serif";
			ctx.fillStyle = past ? "#777" : empty ? "#aaa" : "#f2f2f2";
			ctx.fillText(fitText(ctx, empty ? "global prompt only" : s.text.trim().replace(/\s+/g, " "), room), tx, y + 22);
		});
		// the split mark
		const sel = spans[this.selected];
		if (!this.textMode && this.mark != null && sel && this.mark > sel.start && this.mark < sel.end) {
			const x = Math.round(this.x(this.mark)) + 0.5;
			ctx.strokeStyle = "rgba(255,255,255,.9)";
			ctx.lineWidth = 1;
			ctx.setLineDash([3, 3]);
			ctx.beginPath();
			ctx.moveTo(x, y + 2);
			ctx.lineTo(x, y + h - 2);
			ctx.stroke();
			ctx.setLineDash([]);
		}
		// the keyframes, faint (fainter when disabled)
		for (const key of this.keys) {
			ctx.fillStyle = key.enabled ? "rgba(224,192,80,.55)" : "rgba(224,192,80,.2)";
			ctx.fillRect(Math.round(this.x(this.keyTime(key))), y, 1, h);
		}
		// the chunk seams, faint
		ctx.strokeStyle = "rgba(255,255,255,.35)";
		ctx.setLineDash([2, 3]);
		for (const t of this.chunks) {
			const x = Math.round(this.x(t)) + 0.5;
			ctx.beginPath();
			ctx.moveTo(x, y);
			ctx.lineTo(x, y + h);
			ctx.stroke();
		}
		ctx.setLineDash([]);
		// a block in the hand: it, and the boundary it would land on
		if (this.drag?.kind === "block" && this.drag.moved) {
			const held = spans[this.drag.index];
			const x0 = this.x(held.start) + 1;
			heldOutline(ctx, x0, y, this.x(held.end) - 1 - x0, h, "#4a90e2");
			const to = this.drag.to;
			if (to != null && to !== this.drag.index && to !== this.drag.index + 1) this.landing(ctx, to < spans.length ? spans[to].start : spans[spans.length - 1].end, y, h);
		}
		// the edge under the pointer or in the hand
		const edge = this.drag?.kind === "edge" ? this.drag.index : this.hoverX != null && !this.drag ? this.edgeAt(this.hoverX) : null;
		if (edge != null) {
			ctx.fillStyle = "#fff";
			ctx.fillRect(Math.round(this.x(spans[edge].end)) - 1, y, 2, h);
		}
		ctx.restore();
	}

	// Where a block or a keyframe in the hand, or a dragged image, lands at time t: a line with a notch at
	// its top over the lane at y, h high, kept inside the lane (also at its ends).
	landing(ctx, t, y, h) {
		const x = Math.min(Math.max(Math.round(this.x(t)), PAD + 6), PAD + this.width() - 6);
		ctx.fillStyle = "#4a90e2";
		ctx.fillRect(x - 2, y, 4, h);
		ctx.beginPath();
		ctx.moveTo(x - 6, y);
		ctx.lineTo(x + 6, y);
		ctx.lineTo(x, y + 7);
		ctx.closePath();
		ctx.fill();
	}

	paintSpeech(ctx, [y, h]) {
		const [from, to] = this.range();
		const w = this.width();
		ctx.fillStyle = "#1b1b1b";
		ctx.fillRect(PAD, y, w, h);
		const t = this.hoverX != null ? this.t(this.hoverX) : null;
		this.view.draw(ctx, [PAD, y, w, h], { from, to, compact: true, hover: t != null ? this.view.lineAt(t) : null });
	}

	paintChunks(ctx, [y, h]) {
		const total = this.full();
		const bounds = [0, ...this.chunks.filter((t) => t > 0), total];
		ctx.font = "9px sans-serif";
		ctx.textBaseline = "middle";
		ctx.textAlign = "left";
		for (let k = 0; k + 1 < bounds.length; k++) {
			const x0 = this.x(bounds[k]);
			const x1 = this.x(bounds[k + 1]);
			if (x1 < PAD || x0 > PAD + this.width()) continue;
			ctx.fillStyle = k % 2 ? "#2a2a2a" : "#333";
			ctx.fillRect(Math.max(x0, PAD), y, Math.min(x1, PAD + this.width()) - Math.max(x0, PAD), h);
			ctx.fillStyle = "#4a90e2";
			ctx.fillRect(Math.round(x0), y, 1, h);
			if (x1 - Math.max(x0, PAD) > 26) {
				ctx.fillStyle = "#9ab";
				ctx.fillText(`chunk ${k + 1}`, Math.max(x0, PAD) + 4, y + h / 2);
			}
		}
	}

	// The end line T over every lane, marked "end" on the ruler; past it, dimmed and hatched.
	paintPast(ctx, lanes) {
		const x = this.x(this.total());
		const right = PAD + this.width();
		if (x > right + 0.5) return;
		const top = (lanes.keys ?? lanes.blocks)[0];
		const bottom = lanes.height - (lanes.scroll ? SCROLL_H + GAP : 0);
		if (x < right - 0.5) {
			const x0 = Math.max(x, PAD);
			ctx.fillStyle = "rgba(0,0,0,.45)";
			ctx.fillRect(x0, top, right - x0, bottom - top);
			hatch(ctx, x0, top, right - x0, bottom - top, "rgba(255,255,255,.06)");
		}
		if (x >= PAD) {
			ctx.fillStyle = "#e0a050";
			ctx.fillRect(Math.round(x) - 1, 0, 2, bottom);
			ctx.font = "bold 10px sans-serif";
			ctx.textBaseline = "middle";
			ctx.textAlign = "left";
			// on the ruler's colour, over the label of a tick at T or just before it: right of the line, or left of
			// it where the line is at the lane's end (Fit ends there)
			const w = ctx.measureText("end").width + 6;
			const lx = right - x > 34 ? Math.round(x) + 1 : Math.round(x) - 1 - w;
			ctx.fillStyle = "#1d1d1d";
			ctx.fillRect(lx, lanes.ruler[0], w, RULER_H);
			ctx.fillStyle = "#e0a050";
			ctx.fillText("end", lx + 3, lanes.ruler[0] + RULER_H / 2 - 1);
		}
	}

	paintPlayhead(ctx, lanes) {
		const v = this.view;
		if (!v.player.clip() || !(v.playing() || v.time() > 0)) return;
		const x = this.x(v.time());
		if (x < PAD || x > PAD + this.width()) return;
		ctx.fillStyle = "#fff";
		ctx.fillRect(Math.round(x) - 1, 0, 2, lanes.height - (lanes.scroll ? SCROLL_H + GAP : 0));
	}

	paintScroll(ctx, [y, h]) {
		ctx.fillStyle = "#222";
		ctx.fillRect(PAD, y, this.width(), h);
		const [tx, tw] = this.thumb();
		ctx.fillStyle = this.drag?.kind === "scroll" ? "#888" : "#555";
		ctx.beginPath();
		ctx.roundRect(tx, y + 1, tw, h - 2, 3);
		ctx.fill();
	}
}

// A block or a keyframe in the hand: its box from x, w wide, in the lane at y, h high, outlined dashed.
function heldOutline(ctx, x, y, w, h, color) {
	ctx.strokeStyle = color;
	ctx.lineWidth = 2;
	ctx.setLineDash([4, 3]);
	ctx.strokeRect(x + 1, y + 2, w - 2, h - 4);
	ctx.setLineDash([]);
}

function hatch(ctx, x, y, w, h, color) {
	ctx.save();
	ctx.beginPath();
	ctx.rect(x, y, w, h);
	ctx.clip();
	ctx.strokeStyle = color;
	ctx.lineWidth = 1;
	ctx.beginPath();
	for (let k = x - h; k < x + w; k += 7) {
		ctx.moveTo(k, y + h);
		ctx.lineTo(k + h, y);
	}
	ctx.stroke();
	ctx.restore();
}

// `w`'s callback, and `then` after it (guarded): a widget edit an editor follows at once.
function afterChange(w, then) {
	if (!w) return;
	const callback = w.callback;
	w.callback = (...a) => {
		const out = callback?.apply(w, a);
		guard(then);
		return out;
	};
}

// A wheel over an editor's lanes or text box goes to the editor (the element's bcvWheel: TimelineEditor.wheel,
// textWheel), caught on the document before any element sees it. The Vue nodes' layer forwards every wheel over
// a node to the graph in its capture phase (frontend 1.53.6, GraphView: the TransformPane's onWheelCapture,
// useCanvasInteractions().forwardEventToCanvas, which stops it there); it keeps a wheel only inside a
// [data-capture-wheel="true"] element holding the focus, and even there forwards a sideways one
// (isCanvasGestureWheel), which the timeline scrolls on.
function editorWheel(e) {
	const handle = e.target?.bcvWheel;
	if (handle) guard(() => handle(e));
}

// Every editor in the graph reads its node again (TimelineEditor.sync).
function syncEditors() {
	for (const graph of graphs()) {
		for (const node of graph?.nodes ?? []) if (node.bcvTimeline) guard(() => node.bcvTimeline.sync());
	}
}

app.registerExtension({
	name: "BCVideoNodes.PromptTimeline",
	setup() {
		api.addEventListener(CHUNKS_EVENT, ({ detail }) => guard(() => nodeByExecutionId(detail?.node)?.bcvTimeline?.setChunks(detail?.seconds)));
		// an edit anywhere in the workflow (an AV Clock's widget, a link to `clock`), an undo or a redo: the
		// editors read their clock again and go on screen (mount), also where no canvas paint follows (the Vue nodes)
		api.addEventListener("graphChanged", () => syncEditors());
		document.addEventListener("wheel", editorWheel, { capture: true, passive: false });
	},
	// the stored outputs replaced (a tab switch, a history click): the editors read theirs, also
	// where no canvas paint follows (the Vue nodes)
	onNodeOutputsUpdated() {
		syncEditors();
	},
	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData?.name === CLOCK_NODE) {
			// an AV Clock's widget edited: the editors read their clock at once (graphChanged comes later, or
			// not at all, after a Vue node's edit)
			const onNodeCreated = nodeType.prototype.onNodeCreated;
			nodeType.prototype.onNodeCreated = function (...args) {
				const r = onNodeCreated?.apply(this, args);
				for (const w of this.widgets ?? []) afterChange(w, syncEditors);
				return r;
			};
		}
		if (nodeData?.name !== NODE) return;
		const gap = nodeData.input?.required?.timeline?.[1]?.[GAP_OPTION];
		if (!(gap > 0)) throw new Error(`Prompt Timeline: the node definition has no keyframe gap (${GAP_OPTION}): restart ComfyUI and reload the page`);

		const onNodeCreated = nodeType.prototype.onNodeCreated;
		nodeType.prototype.onNodeCreated = function (...args) {
			const r = onNodeCreated?.apply(this, args);
			const editor = new TimelineEditor(this, gap);
			this.bcvTimeline = editor;
			const w = this.addDOMWidget("timeline_editor", "BCV_TIMELINE", editor.root, {
				serialize: false,
				getMinHeight: () => editor.minHeight(),
				onDraw: () => guard(() => editor.sync()),
			});
			w.serialize = false;
			// the global prompt keeps a few lines; the rest of the node goes to the editor
			const global = widget(this, "global_prompt");
			if (global?.options && !global.options.getMaxHeight) global.options.getMaxHeight = () => 110;
			// T follows these at once (the paint follows too, but not in every renderer)
			for (const name of ["duration", "use_speech_length", "global_prompt"]) afterChange(widget(this, name), () => editor.sync());
			this.setSize([Math.max(this.size[0], 560), Math.max(this.size[1], 640)]);
			guard(() => editor.sync());
			return r;
		};

		for (const hook of ["onConfigure", "onExecuted"]) {
			const original = nodeType.prototype[hook];
			nodeType.prototype[hook] = function (...args) {
				const r = original?.apply(this, args);
				// the stored output is written around onExecuted: read it once that is done
				queueMicrotask(() => guard(() => this.bcvTimeline?.sync()));
				return r;
			};
		}

		const onRemoved = nodeType.prototype.onRemoved;
		nodeType.prototype.onRemoved = function (...args) {
			guard(() => this.bcvTimeline?.dispose());
			return onRemoved?.apply(this, args);
		};
	},
});
