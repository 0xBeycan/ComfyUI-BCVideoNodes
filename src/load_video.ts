import type { IBaseWidget, LGraphNode, TWidgetType, TWidgetValue } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import {
	PlayerWidget,
	changeTracker,
	drawMessage,
	drawTag,
	guard,
	installPlayer,
	isRecord,
	isViewFile,
	viewUrl,
	type PlayerNode,
	type Rect,
	type ViewFile,
} from "./player.js";

// Load Video: the resolution labels of the chosen model, the upload of a video into input/, a
// video dragged from the queue or the media assets panel, the preview of the source file as the
// loader will take it, and what an empty force_fps or frame_count stands for.
//
// A video dragged from the queue or the media assets panel is selected where it is, as the
// frontend's Load Image selects an image dragged from there: the widget gets core's annotated
// file path, "name [output]" for a file of output/, "name [temp]" for one of temp/ (a file of
// input/ keeps its bare name), which the loader, its validation and PLAN_ROUTE resolve inside that
// folder only. The node claims such a drag; without that the canvas takes the drop and opens the
// workflow the video carries.
//
// resolution offers the labels of the chosen model; the labels come with the node definition (the
// resolution input's "bcv_sizes": model -> label -> [width, height], portrait; null for source,
// the video's own pixels, cut and never resized).
//
// What the loader will load comes from the server (PLAN_ROUTE, nodes/video_input.py), which
// answers from the loader's own checks and frame selection without loading a frame: the loaded
// size and frame count, the source's frame rate, the frames an empty frame_count stands for, and
// the loader's error, word for word. The node asks when the file or a widget changes (after
// ASK_DELAY of quiet); the label and the error are shown only for an answer to the current
// values, so the preview never shows a count the loader would not load. Without an answer (no
// route, a failed request) there is no label.
//
// frame_count and the seconds slider follow each other (FrameSync, below). A count is always one
// of the model's frame rule, at most what an empty frame_count loads (the plan answer's
// frame_range): typed, it is set to the nearest such count once the field is left or Enter is
// pressed; from the slider, the nearest count for its duration. The slider spans one frame to that
// maximum; at its right end frame_count is empty (the whole clip). A workflow's frame_count is
// never changed when it loads: only a later change of the file, model, force_fps, fps_mode or start_frame
// sets it into the new range. The loader ignores the slider's value. What a plan answer sets is no
// edit of its own: it goes into the state the change tracker holds (answerWrite), so it never makes
// an undo step, clears the redo history or marks a workflow just opened as modified.
//
// The preview plays the source file. At a loaded rate other than the source's (force_fps as fps_mode
// makes it, the plan answer's loaded_fps) the picture is sampled at that rate (the frame
// under the playhead at each tick); playback loops over the loaded frames' time span; the part the
// crop to the model's size cuts away is dimmed. The browser's frame at a tick can differ by one
// from the loader's.

const NODE = "BCVLoadVideo";
const PLAN_ROUTE = "/bcvideonodes/load_video/plan";
// the widgets the route is asked with: Load Video's inputs, in order
const PLAN_PARAMS = [
	"video",
	"model",
	"resolution",
	"orientation",
	"force_fps",
	"start_frame",
	"frame_count",
	"precision",
	"fps_mode",
];
// the slider that shows frame_count as a duration (the input after precision; the loader ignores it)
const SECONDS = "seconds";
// the drag data of an item of the queue or the media assets panel: JSON {filename, subfolder,
// type, media_kind, ...}, as the frontend's own nodes read it
const ASSET_INFO = "application/x-comfy-asset-info";
// the folders a widget value may name (core's folder_paths.annotated_filepath)
const FOLDERS = ["input", "output", "temp"];
// ms without a widget change before the route is asked
const ASK_DELAY = 120;

// bcv_sizes (libs/video_sizes.py MODELS): model -> label -> [width, height], null for source. It comes with the
// node definition, so its shape is checked (isSizes).
type Sizes = Record<string, Record<string, [number, number] | null>>;

// The plan route's answer (pipelines/video_input.py LoadPreview), the parts this file reads. It comes from the
// server, so its shape is checked (isAnswer).
type FrameRange = { fps: number; step: number; maximum: number };
type Info = {
	source_width: number;
	source_height: number;
	source_fps: number;
	loaded_width: number;
	loaded_height: number;
	loaded_fps: number;
	loaded_frame_count: number;
	loaded_duration: number;
};
type Answer = {
	source?: { fps: number; audio: boolean } | null;
	info?: Info | null;
	available?: number | null;
	frame_range?: FrameRange | null;
	error?: string | null;
};

// A Load Video node: its player (installPlayer), its FrameSync, and whether it has the pack's upload button.
type LoadVideoNode = PlayerNode & { bcvFrames?: FrameSync; bcvUpload?: boolean };

// The node hooks chained here, as function properties on a LoadVideoNode: each original is read apart from its
// object and called on it with apply.
type Hook<F> = F extends (...args: infer A) => infer R ? (this: LoadVideoNode, ...args: A) => R : never;
type Hooks = { [K in "onNodeCreated" | "onConfigure" | "onDragOver" | "onDragDrop"]?: Hook<LGraphNode[K]> };

// A widget, its callback a function property (after() and the model's callback read it apart from the widget).
type Widget = Omit<IBaseWidget, "callback"> & { callback?: IBaseWidget["callback"] };

function isSizes(value: unknown): value is Sizes {
	return (
		isRecord(value) &&
		Object.values(value).every(
			(labels) =>
				isRecord(labels) &&
				Object.values(labels).every(
					(size) =>
						size === null || (Array.isArray(size) && size.length === 2 && size.every((n) => typeof n === "number")),
				),
		)
	);
}

// Whether `value` is an object whose `keys` are numbers.
function numbers(value: unknown, keys: string[]) {
	return isRecord(value) && keys.every((key) => typeof value[key] === "number");
}

function isAnswer(value: unknown): value is Answer {
	if (!isRecord(value)) return false;
	const { source, info, available, frame_range, error } = value;
	return (
		(source == null || (isRecord(source) && typeof source.fps === "number" && typeof source.audio === "boolean")) &&
		(info == null ||
			numbers(info, [
				"source_width",
				"source_height",
				"source_fps",
				"loaded_width",
				"loaded_height",
				"loaded_fps",
				"loaded_frame_count",
				"loaded_duration",
			])) &&
		(available == null || typeof available === "number") &&
		(frame_range == null || numbers(frame_range, ["fps", "step", "maximum"])) &&
		(error == null || typeof error === "string")
	);
}

function widget(node: LGraphNode, name: string): Widget | undefined {
	return node.widgets?.find((w) => w.name === name);
}

// A widget's value as text, as String() reads it. A saved workflow sets the value, so its shape is checked: a
// string, a number or a boolean is read as it is; another value (an object) is read as empty.
function valueText(value: unknown) {
	return typeof value === "string" || typeof value === "number" || typeof value === "boolean" ? String(value) : "";
}

// ---- resolution by model -------------------------------------------------------------------

// The labels of `model` that have a size (source has none).
function sized(sizes: Sizes, model: TWidgetValue): TWidgetValue[] {
	return Object.entries(sizes[valueText(model)] ?? {})
		.filter(([, size]) => size)
		.map(([label]) => label);
}

// Narrows resolution to the model's labels. On a model change the label stays when the new model
// has it (720p, source), else it keeps its place among the sized labels (480p <-> 512p, 720p <->
// 704p, 1080p -> the largest); a loaded workflow keeps its value.
function applyModel(node: LGraphNode, sizes: Sizes, previousModel?: TWidgetValue) {
	const model = widget(node, "model")?.value;
	const resolution = widget(node, "resolution");
	const labels: TWidgetValue[] = Object.keys(sizes[valueText(model)] ?? {});
	if (!resolution || !labels.length) return;
	resolution.options = { ...resolution.options, values: labels }; // through the setter: the Vue renderer reads only that (setPlaceholder)
	if (previousModel !== undefined && previousModel !== model && !labels.includes(resolution.value)) {
		const place = sized(sizes, previousModel).indexOf(resolution.value);
		const next = sized(sizes, model);
		resolution.value = next.length ? next[Math.min(Math.max(place, 0), next.length - 1)] : labels[0];
	}
	node.setDirtyCanvas(true, false);
}

// ---- upload --------------------------------------------------------------------------------

function notify(summary: string, detail: string) {
	app.extensionManager.toast.error(summary, { description: detail, duration: 6000 });
}

// Adds `value` to the video widget's choices when it is not one of them and selects it.
function select(node: LoadVideoNode, value: string) {
	const video = widget(node, "video");
	if (!video || !Array.isArray(video.options.values)) throw new Error("Load Video: the node has no video list");
	const values: unknown[] = video.options.values;
	// through the setter: the Vue renderer reads only that (setPlaceholder)
	if (!values.includes(value)) video.options = { ...video.options, values: [...values, value] };
	video.value = value;
	video.callback?.(value);
	// the preview's repaint: the Vue renderer repaints a widget's own canvas only when asked, as it
	// does after a value set in the node
	node.bcvPlayer?.redraw();
}

// Uploads `file` into input/ (the endpoint the frontend's own uploads use) and selects it.
async function upload(node: LoadVideoNode, file: File) {
	const body = new FormData();
	body.append("image", file);
	body.append("type", "input");
	const resp = await api.fetchApi("/upload/image", { method: "POST", body });
	if (resp.status !== 200) {
		notify("Load Video: upload failed", `${file.name}: ${resp.status} ${resp.statusText}`);
		return false;
	}
	const uploaded: unknown = await resp.json();
	if (!isRecord(uploaded) || typeof uploaded.name !== "string" || typeof uploaded.subfolder !== "string")
		throw new Error(`Load Video: /upload/image answered ${JSON.stringify(uploaded)}, not { name, subfolder }`);
	const { name, subfolder } = uploaded;
	select(node, subfolder ? `${subfolder}/${name}` : name);
	return true;
}

// The asset info of a video dragged from the queue or the media assets panel, or null.
function draggedVideo(event: DragEvent) {
	try {
		const asset: unknown = JSON.parse(event.dataTransfer?.getData(ASSET_INFO) || "null");
		return isRecord(asset) &&
			isViewFile(asset) &&
			asset.filename &&
			asset.media_kind === "video" &&
			FOLDERS.includes(asset.type || "input")
			? asset
			: null;
	} catch {
		return null; // not JSON
	}
}

// The widget value of an asset: its path in its folder, annotated outside input/ (as the
// frontend writes it for Load Image).
function assetValue({ filename, subfolder, type }: ViewFile) {
	const path = subfolder ? `${subfolder}/${filename}` : filename;
	return type && type !== "input" ? `${path} [${type}]` : path;
}

function chooseFile(node: LoadVideoNode) {
	const input = document.createElement("input");
	input.type = "file";
	input.accept = "video/*";
	input.onchange = () => input.files?.[0] && upload(node, input.files[0]);
	input.click();
}

// ---- placeholders --------------------------------------------------------------------------

// An empty force_fps or frame_count shows, greyed, what empty stands for. The text sits in the
// widget's options.placeholder, never in its value, which stays "" (that is what the prompt and
// the saved workflow get). The Vue-nodes renderer binds a widget's options to its <input>, so it
// shows the text as the input's own placeholder; it reads the options from the widget store, which
// only the widget's options setter updates (frontend 1.59.15
// src/lib/litegraph/src/widgets/BaseWidget.ts, set options), so a new text is set as new options
// through it, never written into them. On the classic canvas a text widget draws
// `_displayValue` in `text_color`: while the value is empty, those give the placeholder in the
// theme's disabled text colour, so the frontend's own layout places and cuts it like a value.

function protoGetter(object: object, name: string): (() => unknown) | null {
	for (let p: unknown = Object.getPrototypeOf(object); p; p = Object.getPrototypeOf(p)) {
		// oxlint-disable-next-line typescript/unbound-method -- the getter is only called on the widget: value.call(w), color.call(w)
		const getter: (() => unknown) | undefined = Object.getOwnPropertyDescriptor(p, name)?.get;
		if (getter) return getter;
	}
	return null;
}

// `w`: a canvas widget is a BaseWidget, whose disabledTextColor IBaseWidget does not declare.
function installPlaceholder(w: (Widget & { disabledTextColor?: string }) | undefined) {
	const value = w && protoGetter(w, "_displayValue");
	const color = w && protoGetter(w, "text_color");
	if (!value || !color) return; // another canvas widget: the Vue renderer still shows the placeholder
	const shown = () => !w.computedDisabled && valueText(w.value).trim() === "" && !!w.options?.placeholder;
	Object.defineProperty(w, "_displayValue", {
		configurable: true,
		get: () => (shown() ? String(w.options.placeholder) : value.call(w)),
	});
	Object.defineProperty(w, "text_color", {
		configurable: true,
		get: () => (shown() ? w.disabledTextColor : color.call(w)),
	});
}

function setPlaceholder(w: Widget | undefined, text: string | number | null | undefined) {
	const placeholder = text == null ? undefined : String(text);
	if (w?.options && w.options.placeholder !== placeholder) w.options = { ...w.options, placeholder };
}

// ---- frame_count and seconds ---------------------------------------------------------------

// the widgets a frame_range depends on (frame_count does not change it)
const RANGE_PARAMS = ["video", "model", "force_fps", "fps_mode", "start_frame"];

// The count of the frame rule (step * n + 1, n >= 0) nearest `count`, a tie to the smaller one.
function nearestValid(count: number, step: number) {
	const lower = Math.floor((Math.max(count, 1) - 1) / step) * step + 1;
	return count - lower <= lower + step - count ? lower : lower + step;
}

// `count` (any number, a duration's frames too) as a count frame_count can take for `range`: the
// nearest of the frame rule, at most range.maximum (which is on the rule).
function fitCount(count: number, range: FrameRange) {
	return Math.min(nearestValid(count, range.step), range.maximum);
}

function countToSeconds(count: number, range: FrameRange) {
	return count / range.fps;
}

function secondsToCount(seconds: number, range: FrameRange) {
	return fitCount(seconds * range.fps, range);
}

// frame_count's text as a count, as the loader reads it (a whole number of at least 1); null for
// empty and for a value the loader refuses (left as typed: the loader's error shows).
function typedCount(text: unknown) {
	const t = valueText(text).trim();
	return /^\+?\d+$/.test(t) && Number(t) >= 1 ? Number(t) : null;
}

// The values of RANGE_PARAMS as one key, from `get(name)`.
function rangeKey(get: (name: string) => unknown) {
	return RANGE_PARAMS.map((name) => valueText(get(name))).join("\n");
}

// Whether `value` is the change tracker's class, with the static member answerWrite reads (comfy.d.ts).
function isTrackerClass(value: unknown): value is ChangeTrackerClass {
	return typeof value === "function" && "graphEqual" in value && typeof value.graphEqual === "function";
}

// Whether the tracker loads a graph, or null when neither place has the flag: a getter of the tracker from frontend
// 1.61 (its own workflow's graph), a static member of its class up to 1.59 (comfy.d.ts).
function isLoadingGraph(tracker: object, Tracker: object): boolean | null {
	for (const owner of [tracker, Tracker]) {
		if ("isLoadingGraph" in owner && typeof owner.isLoadingGraph === "boolean") return owner.isLoadingGraph;
	}
	return null;
}

// Runs `write`, what a plan answer sets on `node` (frame_count fitted into a new range, the slider),
// as part of the state the frontend's change tracker holds (frontend 1.59.15,
// src/scripts/changeTracker.ts). On a mouseup or a key the tracker takes any difference between the
// graph and its current state as an edit: an undo step, the redo history cleared
// (captureCanvasState). An answer lands after the tracker took a state it then changes (the graph as
// opened, afterLoadNewGraph -> reset; a state an undo or a redo restored, updateState; a file
// picked, taken as the menu closed), so the next mouseup marked a workflow just opened as modified,
// and after an undo dropped the redo history. When the graph is the tracker's current state just
// before the writes, that state becomes the graph with them and the history stays as it is (through
// the tracker's own reset() while it is also the initial state: the workflow unmodified since it was
// opened or saved); else the graph holds an edit the tracker has yet to take, and the writes go into
// that step with it. While the tracker loads or restores a graph (isLoadingGraph, _restoringState)
// its current state is not the graph yet, and the writes wait for it.
function answerWrite(node: LGraphNode, write: () => void) {
	const tracker = changeTracker();
	if (!tracker) return write();
	const Tracker: unknown = tracker.constructor;
	const loading = isTrackerClass(Tracker) ? isLoadingGraph(tracker, Tracker) : null;
	if (!isTrackerClass(Tracker) || loading === null) {
		throw new Error("Load Video: the change tracker has no isLoadingGraph or graphEqual");
	}
	if (tracker._restoringState || loading) {
		requestAnimationFrame(() => guard(() => answerWrite(node, write)));
		return;
	}
	const graph = app.rootGraph;
	// The graph as the tracker takes it: the serialized graph through the tracker's own clone, a JSON round-trip that
	// drops undefined keys (src/scripts/changeTracker.ts:40-42), so graphEqual compares like with like (a state
	// loaded from a file has none). Typed as its states, as its captureCanvasState casts the same object (:517-519).
	const state = () => {
		// LGraph.serialize is deprecated for asSerialisable, which returns another schema version; the tracker's own
		// captureCanvasState (changeTracker.ts:518) makes the states graphEqual compares with serialize.
		const json: unknown = JSON.parse(JSON.stringify(graph.serialize())); // deprecated-kept: the tracker's states are serialize's
		return json as ComfyWorkflowJSON;
	};
	const before = node.graph?.rootGraph === graph ? state() : null;
	const held = !!before && Tracker.graphEqual(tracker.activeState, before);
	const opened = held && Tracker.graphEqual(tracker.initialState, before);
	write();
	if (!held) return;
	const after = state();
	if (Tracker.graphEqual(before, after)) return;
	if (opened) tracker.reset(after);
	else tracker.activeState = after;
	tracker.updateModified();
}

// Keeps frame_count and seconds in sync, with the frame_range of the last plan answer. Values are
// written straight into the widgets, never through their callbacks, so neither sets off the other.
class FrameSync {
	declare node: LoadVideoNode;
	declare range: FrameRange | null;
	declare key: string | null;
	declare pending: boolean;
	declare typing: HTMLInputElement | HTMLTextAreaElement | null;

	constructor(node: LoadVideoNode) {
		this.node = node;
		this.reset();
	}

	// A workflow (re)loaded: the next answer only shows its values, it sets nothing.
	reset() {
		this.range = null;
		this.key = null; // the RANGE_PARAMS of `range`'s answer; null before the first answer
		this.pending = false; // a count to set once an answer to the current values arrives
		this.typing = null; // the input whose leaving sets the typed count
	}

	widget(name: string) {
		return widget(this.node, name);
	}

	// The frame_range of the current file, model, force_fps, fps_mode and start_frame, or null.
	current() {
		return this.range && this.key === rangeKey((name) => this.widget(name)?.value) ? this.range : null;
	}

	// The route answered `query` with `answer` (SourceWidget.apply). Another file, model, force_fps,
	// fps_mode or start_frame than the last answer's sets frame_count into the new range; the first answer
	// after a load does not.
	answered(query: string | null, answer: Answer | null) {
		if (!query || !answer) return; // no answer (another file, a failed request)
		const params = new URLSearchParams(query);
		const key = rangeKey((name) => params.get(name));
		if (this.key !== null && key !== this.key) this.pending = true;
		this.key = key;
		this.range = answer.frame_range ?? null;
		answerWrite(this.node, () => {
			if (this.pending && this.current()) this.fit();
			else this.show();
		});
	}

	// frame_count's callback. The count is set once typing is over: right away when no input has
	// the focus (the canvas's prompt is closed by Enter), else when the focused input (the Vue
	// renderer's text box) is left or Enter is pressed in it.
	committed() {
		setTimeout(
			() =>
				guard(() => {
					const el = document.activeElement;
					const typing = (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) && el.isConnected;
					if (!typing) return this.commit();
					if (this.typing === el) return;
					this.typing = el;
					const done = (e: Event & { key?: string }) => {
						if (e.type === "keydown" && e.key !== "Enter") return;
						el.removeEventListener("focusout", done);
						el.removeEventListener("keydown", done);
						this.typing = null;
						guard(() => this.commit());
					};
					el.addEventListener("focusout", done);
					el.addEventListener("keydown", done);
				}),
			0,
		);
	}

	commit() {
		if (this.current()) this.fit();
		else this.pending = true; // the answer to the current values sets it
	}

	// frame_count set to a count of the current range (a value the loader refuses stays as typed).
	fit() {
		this.pending = false;
		const range = this.current();
		const frames = this.widget("frame_count");
		const count = typedCount(frames?.value);
		if (range && count !== null && frames) {
			const fitted = String(fitCount(count, range));
			if (frames.value !== fitted) frames.value = fitted;
		}
		this.show();
	}

	// The slider's span and position for frame_count (empty: the right end).
	show() {
		const range = this.current();
		const seconds = this.widget(SECONDS);
		if (!range || !seconds) return;
		const count = typedCount(this.widget("frame_count")?.value);
		// through the setter: the Vue renderer reads only that (setPlaceholder)
		seconds.options = { ...seconds.options, min: countToSeconds(1, range), max: countToSeconds(range.maximum, range) };
		seconds.value = countToSeconds(count === null ? range.maximum : Math.min(count, range.maximum), range);
		this.node.bcvPlayer?.redraw();
	}

	// The slider's callback: frame_count gets the nearest count for its duration, empty at the right
	// end; the slider sits on that count's duration.
	slid() {
		const range = this.current();
		const seconds = this.widget(SECONDS);
		const frames = this.widget("frame_count");
		if (!range || !seconds || !frames) return;
		const count = secondsToCount(Number(seconds.value), range);
		frames.value = count === range.maximum ? "" : String(count);
		seconds.value = countToSeconds(count, range);
		this.node.bcvPlayer?.redraw();
	}
}

// Calls `fn` after the widget's own callback.
function after(w: Widget | undefined, fn: () => void) {
	if (!w) return;
	const callback = w.callback;
	w.callback = function (...a) {
		const out = callback?.apply(this, a);
		guard(fn);
		return out;
	};
}

// ---- preview -------------------------------------------------------------------------------

// [the path inside its folder, the folder] of a widget value, read as core reads it
// (folder_paths.annotated_filepath: a value ending in "[output]", "[input]" or "[temp]" loses that
// and the character before it; input/ without one).
function folderOf(value: string): [string, string] {
	const type = FOLDERS.find((folder) => value.endsWith(`[${folder}]`));
	return type ? [value.slice(0, -(type.length + 3)), type] : [value, "input"];
}

function sourceUrl(value: unknown) {
	if (!value || typeof value !== "string") return null;
	const [path, type] = folderOf(value);
	const cut = path.lastIndexOf("/");
	return viewUrl({ filename: path.slice(cut + 1), subfolder: cut < 0 ? "" : path.slice(0, cut), type });
}

// The centred region of a width x height frame with the target's aspect; the cut side rounded,
// as the loader cuts it.
function cropBox(width: number, height: number, tw: number, th: number): Rect {
	const aspect = width / height;
	const target = tw / th;
	const [w, h]: [number, number] =
		aspect > target ? [Math.round(height * target), height] : [width, Math.round(width / target)];
	return [Math.floor((width - w) / 2), Math.floor((height - h) / 2), w, h];
}

// The region a resolution source load keeps, in a width x height picture of the source: the centred
// loaded_width x loaded_height of the source's pixels, as the loader cuts it (no resize).
function cutBox(width: number, height: number, info: Info): Rect {
	const sx = width / info.source_width;
	const sy = height / info.source_height;
	const x = Math.floor((info.source_width - info.loaded_width) / 2);
	const y = Math.floor((info.source_height - info.loaded_height) / 2);
	return [x * sx, y * sy, info.loaded_width * sx, info.loaded_height * sy];
}

function rate(fps: number) {
	return String(+fps.toFixed(3));
}

// `text` in ctx's current font, broken into lines of at most `width` pixels at the spaces.
function wrap(ctx: CanvasRenderingContext2D, text: string, width: number) {
	const lines: string[] = [];
	let line = "";
	for (const word of text.split(/\s+/)) {
		const next = line ? `${line} ${word}` : word;
		if (line && ctx.measureText(next).width > width) {
			lines.push(line);
			line = word;
		} else line = next;
	}
	if (line) lines.push(line);
	return lines;
}

// The loader's error over the top of the picture box, wrapped to its width, cut to its height.
function drawError(ctx: CanvasRenderingContext2D, text: string, [bx, by, bw, bh]: Rect) {
	const lineH = 15;
	ctx.save();
	ctx.beginPath();
	ctx.rect(bx, by, bw, bh);
	ctx.clip();
	ctx.font = "12px sans-serif";
	const lines = wrap(ctx, text, bw - 24).slice(0, Math.max(1, Math.floor((bh - 22) / lineH)));
	ctx.fillStyle = "rgba(0,0,0,.75)";
	ctx.fillRect(bx + 6, by + 6, bw - 12, lines.length * lineH + 10);
	ctx.fillStyle = "#e0b060";
	ctx.textAlign = "left";
	ctx.textBaseline = "top";
	lines.forEach((line, i) => ctx.fillText(line, bx + 12, by + 11 + i * lineH));
	ctx.restore();
}

class SourceWidget extends PlayerWidget {
	declare node: LoadVideoNode;
	declare sizes: Sizes;
	declare asked: string | null;
	declare timer: number | undefined;
	declare answer: Answer | null;
	declare answered: string | null;

	constructor(node: LoadVideoNode, sizes: Sizes) {
		super(node, "preview");
		this.sizes = sizes; // bcv_sizes: a null size is source, which cuts instead of resizing
		this.asked = null; // the query of the widget values last asked about ("" without a file)
		this.timer = undefined;
		this.answer = null; // the route's answer to `answered`, or null
		this.answered = null;
	}

	// The widget values as the route's query; "" when no file is chosen.
	query() {
		if (!widget(this.node, "video")?.value) return "";
		return new URLSearchParams(PLAN_PARAMS.map((name) => [name, valueText(widget(this.node, name)?.value)])).toString();
	}

	// Called on every paint: loads the chosen file and, when the values changed, asks the route
	// once they stay unchanged for ASK_DELAY. Another file drops the last answer at once.
	sync() {
		const video = widget(this.node, "video")?.value;
		const url = sourceUrl(video);
		if (url !== this.player.url) this.apply(null, null);
		this.player.load(url);
		const query = this.query();
		if (query === this.asked) return;
		this.asked = query;
		clearTimeout(this.timer);
		if (query) this.timer = setTimeout(() => guard(() => this.ask(query)), ASK_DELAY);
	}

	async ask(query: string) {
		let answer: Answer | null = null;
		try {
			const resp = await api.fetchApi(`${PLAN_ROUTE}?${query}`);
			const json: unknown = resp.ok ? await resp.json() : null;
			if (!resp.ok)
				console.warn(`[BCVideoNodes] Load Video: ${PLAN_ROUTE} answered ${resp.status}: ${await resp.text()}`);
			else if (isAnswer(json)) answer = json;
			else console.warn(`[BCVideoNodes] Load Video: ${PLAN_ROUTE} answered ${JSON.stringify(json)}, not a plan`);
		} catch (e) {
			console.warn(`[BCVideoNodes] Load Video: ${PLAN_ROUTE} failed:`, e);
		}
		if (query === this.asked) guard(() => this.apply(query, answer)); // else a newer question is on its way
	}

	// Takes `answer` (to `query`): the playback range and sampling, the placeholders.
	apply(query: string | null, answer: Answer | null) {
		this.answer = answer;
		this.answered = query;
		const info = answer?.info;
		const p = this.player;
		// the picture is sampled only when the loader keeps frames on another grid than the source's
		p.setStep(info && info.loaded_fps !== info.source_fps ? info.loaded_fps : null);
		// the loaded frames' time span, as the loader cuts the audio
		const start = info ? (Number(new URLSearchParams(String(query)).get("start_frame")) - 1) / info.loaded_fps : 0;
		p.setRange(info ? [start, start + info.loaded_duration] : null);
		setPlaceholder(widget(this.node, "force_fps"), answer?.source ? rate(answer.source.fps) : null);
		setPlaceholder(widget(this.node, "frame_count"), answer?.available);
		this.node.bcvFrames?.answered(query, answer);
		this.redraw();
	}

	// The answer to the current widget values, or null while a newer one is pending.
	current() {
		return this.answered === this.asked ? this.answer : null;
	}

	controls() {
		return { audio: !!this.answer?.source?.audio };
	}

	// The rate the loader loads at: force_fps as fps_mode makes it, else the source's.
	fps() {
		return this.answer?.info?.loaded_fps ?? null;
	}

	paint(ctx: CanvasRenderingContext2D, box: Rect) {
		const rect = this.fit(box);
		if (rect) return this.drawPicture(ctx, rect, box);
		const current = this.current();
		if (current?.error) return drawError(ctx, current.error, box);
		const empty = !widget(this.node, "video")?.value;
		drawMessage(
			ctx,
			this.player.failed ? "the browser cannot play this file" : empty ? "choose a video" : "loading…",
			box,
		);
		// what the browser cannot play, the loader loads: its label stays beside the message
		if (this.player.failed && current?.info) this.drawLabel(ctx, current.info, box);
	}

	// The size and frames the loader loads, at the top left of `box`: the size of `info`, the frames and rate of
	// the answer to the current values only.
	drawLabel(ctx: CanvasRenderingContext2D, info: Info, box: Rect) {
		const current = this.current();
		const size = `${info.loaded_width}x${info.loaded_height}`;
		const label = current?.info
			? ` · ${current.info.loaded_frame_count} frames @ ${rate(current.info.loaded_fps)} fps`
			: "";
		drawTag(ctx, size + label, box[0] + 8, box[1] + 8, "left", box[2] - 16);
	}

	// The source in `rect`, then over `box` the loader's error, or the crop: what it cuts away dimmed,
	// what it keeps outlined, the size and frames it loads.
	drawPicture(ctx: CanvasRenderingContext2D, rect: Rect, box: Rect) {
		const p = this.player;
		const [sw, sh] = p.size();
		const current = this.current();
		const picture = p.picture();
		if (!picture) return; // never without one: paint and the viewer call drawPicture only with a picture
		ctx.drawImage(picture, ...rect);
		if (current?.error) {
			drawError(ctx, current.error, box);
			return;
		}
		// the crop of the last answer while a newer one is pending (same file: another file drops it)
		const info = this.answer?.info;
		if (!info) return;
		// dim what the crop cuts away, outline what it keeps
		const asked = new URLSearchParams(this.answered ?? "");
		const cut = this.sizes[String(asked.get("model"))]?.[String(asked.get("resolution"))] === null;
		const [cx, cy, cw, ch] = cut ? cutBox(sw, sh, info) : cropBox(sw, sh, info.loaded_width, info.loaded_height);
		const s = rect[2] / sw;
		const [kx, ky, kw, kh]: Rect = [rect[0] + cx * s, rect[1] + cy * s, cw * s, ch * s];
		ctx.fillStyle = "rgba(0,0,0,.55)";
		ctx.fillRect(rect[0], rect[1], rect[2], ky - rect[1]);
		ctx.fillRect(rect[0], ky + kh, rect[2], rect[1] + rect[3] - ky - kh);
		ctx.fillRect(rect[0], ky, kx - rect[0], kh);
		ctx.fillRect(kx + kw, ky, rect[0] + rect[2] - kx - kw, kh);
		ctx.strokeStyle = "rgba(255,255,255,.8)";
		ctx.lineWidth = 1;
		ctx.strokeRect(kx + 0.5, ky + 0.5, kw - 1, kh - 1);
		this.drawLabel(ctx, info, box);
	}
}

app.registerExtension({
	name: "BCVideoNodes.LoadVideo",
	beforeRegisterNodeDef(nodeType: { prototype: Hooks }, nodeData) {
		if (nodeData.name !== NODE) return;
		const bcvSizes = nodeData.input?.required?.resolution?.[1]?.bcv_sizes;
		if (!isSizes(bcvSizes))
			throw new Error("Load Video: resolution's bcv_sizes is not { model: { label: [width, height] | null } }");
		const sizes = bcvSizes;

		const onNodeCreated = nodeType.prototype.onNodeCreated;
		nodeType.prototype.onNodeCreated = function (...args) {
			const r = onNodeCreated?.apply(this, args);
			const model = widget(this, "model");
			if (model) {
				let previous = model.value;
				const callback = model.callback;
				model.callback = (...a) => {
					const out = callback?.apply(model, a);
					guard(() => applyModel(this, sizes, previous));
					previous = model.value;
					return out;
				};
			}
			guard(() => applyModel(this, sizes));
			guard(() => ["force_fps", "frame_count"].forEach((name) => installPlaceholder(widget(this, name))));
			const frames = (this.bcvFrames = new FrameSync(this));
			after(widget(this, "frame_count"), () => frames.committed());
			after(widget(this, SECONDS), () => frames.slid());
			// The upload button after the inputs' widgets (so the saved widget values stay in input
			// order), unless the frontend added its own for this input.
			if (!widget(this, "upload")) {
				const button = this.addWidget<TWidgetType, null>(
					"button",
					"choose video to upload",
					null,
					() => chooseFile(this),
					{ serialize: false },
				);
				button.serialize = false;
				this.bcvUpload = true;
			}
			return r;
		};

		// wraps the onNodeCreated above, which runs first: the preview comes after the upload button
		// and spans the rest of the node
		installPlayer(nodeType, (node) => new SourceWidget(node, sizes), [320, 560]);

		const onConfigure = nodeType.prototype.onConfigure;
		nodeType.prototype.onConfigure = function (...args) {
			const r = onConfigure?.apply(this, args);
			guard(() => applyModel(this, sizes));
			this.bcvFrames?.reset();
			return r;
		};

		// A video file dropped on the node is uploaded and selected; a video dragged from the queue
		// or the media assets panel is selected where it is. The drag's data can be read only on the
		// drop: the node claims every file or asset drag, and a drop it does not take (not a
		// video) goes on to the canvas.
		const onDragOver = nodeType.prototype.onDragOver;
		nodeType.prototype.onDragOver = function (e, ...rest) {
			const types = e.dataTransfer?.types;
			if (this.bcvUpload && (types?.includes("Files") || types?.includes(ASSET_INFO))) return true;
			return onDragOver?.apply(this, [e, ...rest]) ?? false;
		};
		const onDragDrop = nodeType.prototype.onDragDrop;
		nodeType.prototype.onDragDrop = async function (e, ...rest) {
			if (this.bcvUpload) {
				const file = [...(e.dataTransfer?.files ?? [])].find((f) => f.type.startsWith("video/"));
				if (file) return await upload(this, file);
				const asset = draggedVideo(e);
				if (asset) {
					select(this, assetValue(asset));
					return true;
				}
			}
			return (await onDragDrop?.apply(this, [e, ...rest])) ?? false;
		};
	},
});
