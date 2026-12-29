import type { ComfyNodeDef, LGraphNode } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import {
	PlayerWidget,
	drawMessage,
	graphNodes,
	guard,
	installPlayer,
	isRecord,
	isViewFile,
	storedOutput,
	viewUrl,
	widget,
	type Rect,
	type ViewFile,
} from "./player.js";

// Save Video: the codec's widgets and the preview of the saved file.
//
// The values crf, preset and pix_fmt offer depend on the codec. The table lives in Python and
// comes with the node definition (the codec input's "bcv_codecs"); changing the codec narrows the
// three widgets to that codec's values and resets them to its defaults. A loaded workflow keeps
// its saved values. Refreshed node definitions (the R key, a model download) set every combo back to the
// definition's list, the union of all codecs' values, so the three are narrowed again after them.
//
// The preview plays the file the last run saved (the node's "bcv_video" output). Preview Video plays its temporary
// file with the same player; it has no codec widgets.

const NODE = "BCVSaveVideo";
const PREVIEW = "BCVPreviewVideo";
const UI_KEY = "bcv_video";

// One codec's row of the table (libs/video_encode.py widget_values).
type Choices = { values: string[]; default: string };
type CodecSpec = { crf: { min: number; max: number; default: number }; preset: Choices; pix_fmt: Choices };

// The saved file in the node's output (nodes/video_output.py _preview).
type SavedFile = ViewFile & { fps?: number; audio?: boolean };

// The node hooks chained here, typed as function properties rather than methods: each original is read apart from
// its object and called on it with apply, which the lint (unbound-method) cannot see for a method (the widget
// callback likewise: player.ts, Widget).
type Hooks = { [K in "onNodeCreated" | "onConfigure"]?: LGraphNode[K] };

function isChoices(value: unknown): value is Choices {
	return (
		isRecord(value) &&
		Array.isArray(value.values) &&
		value.values.every((v) => typeof v === "string") &&
		typeof value.default === "string"
	);
}

// `codec`'s row of the table, which comes with the node definition, so its shape is checked; null when the
// table has no row for it.
function codecSpec(table: unknown, codec: unknown): CodecSpec | null {
	const spec = isRecord(table) ? table[String(codec)] : undefined;
	if (!spec) return null;
	const crf = isRecord(spec) ? spec.crf : undefined;
	if (
		!isRecord(spec) ||
		!isRecord(crf) ||
		typeof crf.min !== "number" ||
		typeof crf.max !== "number" ||
		typeof crf.default !== "number" ||
		!isChoices(spec.preset) ||
		!isChoices(spec.pix_fmt)
	)
		throw new Error(`bcv_codecs: the ${String(codec)} row is not { crf: { min, max, default }, preset, pix_fmt }`);
	return { crf: { min: crf.min, max: crf.max, default: crf.default }, preset: spec.preset, pix_fmt: spec.pix_fmt };
}

// The table that comes with the node definition.
function codecTable(nodeData: ComfyNodeDef | undefined): unknown {
	return nodeData?.input?.required?.codec?.[1]?.bcv_codecs;
}

// The output's saved file, which comes from the server, so its shape is checked.
function isSavedFile(value: unknown): value is SavedFile {
	return (
		isViewFile(value) &&
		(value.fps === undefined || typeof value.fps === "number") &&
		(value.audio === undefined || typeof value.audio === "boolean")
	);
}

function applyCodec(node: LGraphNode, table: unknown, reset: boolean) {
	const spec = codecSpec(table, widget(node, "codec")?.value);
	if (!spec) return;
	// The options are set through the widget's options setter: the Vue renderer reads them from the widget store,
	// which only that setter updates (frontend 1.59.15 src/lib/litegraph/src/widgets/BaseWidget.ts, set options).
	const crf = widget(node, "crf");
	if (crf) {
		crf.options = { ...crf.options, min: spec.crf.min, max: spec.crf.max };
		if (reset) crf.value = spec.crf.default;
	}
	for (const name of ["preset", "pix_fmt"] satisfies (keyof CodecSpec)[]) {
		const w = widget(node, name);
		if (!w) continue;
		w.options = { ...w.options, values: [...spec[name].values] };
		if (reset) w.value = spec[name].default;
	}
	node.setDirtyCanvas(true, false);
}

class SavedVideoWidget extends PlayerWidget {
	declare seen: ReturnType<typeof storedOutput>;
	declare info: SavedFile | null;
	declare kept: boolean;

	// kept: Save Video's file stays as saved; Preview Video's temporary one is gone after a restart.
	constructor(node: LGraphNode, kept = true) {
		super(node, "preview");
		this.seen = undefined; // the stored output the preview was built from
		this.info = null;
		this.kept = kept;
	}

	// Follow the stored output: a new run, a tab switch, a history click, a fresh workflow.
	sync() {
		const out = storedOutput(this.node);
		if (out === this.seen) return;
		this.seen = out;
		const entries = out?.[UI_KEY];
		const info: unknown = Array.isArray(entries) ? entries[0] : undefined;
		if (info !== undefined && !isSavedFile(info))
			throw new Error(
				`${this.kept ? "Save Video" : "Preview Video"}: the output ${JSON.stringify(info)} is not a saved file`,
			);
		this.info = info ?? null;
		this.player.load(this.info ? viewUrl(this.info) : null);
	}

	controls() {
		return { audio: !!this.info?.audio };
	}

	fps() {
		return this.info?.fps ?? null;
	}

	paint(ctx: CanvasRenderingContext2D, box: Rect) {
		const p = this.player;
		const rect = this.fit(box);
		if (rect) this.drawPicture(ctx, rect, box);
		else if (p.failed)
			drawMessage(
				ctx,
				this.kept ? "the browser cannot play this file (it is saved)" : "the file is gone: run the workflow again",
				box,
			);
		else drawMessage(ctx, p.pending() ? "loading…" : "run the workflow to see the video", box);
	}
}

app.registerExtension({
	name: "BCVideoNodes.SaveVideo",
	beforeRegisterNodeDef(nodeType: { prototype: Hooks }, nodeData) {
		if (nodeData.name === PREVIEW) installPlayer(nodeType, (node) => new SavedVideoWidget(node, false), [320, 320]);
		if (nodeData.name !== NODE) return;
		const table = codecTable(nodeData);

		installPlayer(nodeType, (node) => new SavedVideoWidget(node), [320, 480]);

		const onNodeCreated = nodeType.prototype.onNodeCreated;
		nodeType.prototype.onNodeCreated = function (...args) {
			const r = onNodeCreated?.apply(this, args);
			const codec = widget(this, "codec");
			if (codec) {
				const callback = codec.callback;
				codec.callback = (...a) => {
					const out = callback?.apply(codec, a);
					guard(() => applyCodec(this, table, true));
					return out;
				};
			}
			guard(() => applyCodec(this, table, false));
			return r;
		};

		// A loaded workflow: narrow the widgets to its codec, keeping its values.
		const onConfigure = nodeType.prototype.onConfigure;
		nodeType.prototype.onConfigure = function (...args) {
			const r = onConfigure?.apply(this, args);
			guard(() => applyCodec(this, table, false));
			return r;
		};
	},
	// The node definitions fetched again: the frontend has set every combo's values back to its definition's list
	// (frontend 1.61.13 src/scripts/app.ts, reloadNodeDefs) and calls this after; a widget keeps its value.
	refreshComboInNodes(defs: Record<string, ComfyNodeDef>) {
		const table = codecTable(defs[NODE]);
		for (const node of graphNodes(NODE)) guard(() => applyCodec(node, table, false));
	},
});
