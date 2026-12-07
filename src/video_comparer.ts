import type { LGraphNode } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import {
	PlayerWidget,
	blit,
	drawMessage,
	drawTag,
	installPlayer,
	isRecord,
	isViewFile,
	storedOutput,
	viewUrl,
	type Rect,
	type Side,
	type ViewFile,
} from "./player.js";

// Video Comparer. B (the first input) fills the node; while the pointer is over the picture, A (the
// second input) is painted from the left edge up to the pointer, with a divider line and A/B tags.
// Leave it and B is shown alone. The player's fullscreen viewer splits the same way at every zoom,
// and its loupe at the pointer's source pixel: A to the left of it, B from it on.
//
// Both clips come in ONE file that holds A and B side by side (nodes/video_output.py writes them
// into a single video), each half painted into its own place: one decoder, one clock, nothing to
// keep in sync. Clips of different length were cut to the shorter one and a note says so.
//
// The file is VP9 lossless in RGB (webm) at quality lossless, which Chromium browsers play and
// others may not: a webm that fails says so too, beside the usual cause (a temp file gone).
//
// What is shown is the node's last output (the "bcv_video" entry). Nothing is saved into the
// workflow file: like Preview Image, the comparison lives with the run.

const NODE = "BCVVideoComparer";
const UI_KEY = "bcv_video";

// The comparison in the node's output (nodes/video_output.py _preview): the halves the file holds, each clip's
// frame count, their frame rate, whether there is sound.
type Comparison = ViewFile & { sides?: string[]; audio?: boolean; fps?: number; frames?: { A?: number; B?: number } };

function isCount(value: unknown) {
	return value === undefined || typeof value === "number";
}

// The output's comparison, which comes from the server, so its shape is checked.
function isComparison(value: unknown): value is Comparison {
	if (!isViewFile(value)) return false;
	const frames = value.frames;
	return (
		(value.sides === undefined || (Array.isArray(value.sides) && value.sides.every((s) => typeof s === "string"))) &&
		(value.audio === undefined || typeof value.audio === "boolean") &&
		(value.fps === undefined || typeof value.fps === "number") &&
		(frames === undefined || (isRecord(frames) && isCount(frames.A) && isCount(frames.B)))
	);
}

class ComparerWidget extends PlayerWidget {
	declare seen: ReturnType<typeof storedOutput>;
	declare sides: string[];
	declare audio: boolean;
	declare note: string;
	declare rate: number | null;
	declare lossless: boolean;
	declare hoverX: number | null;

	constructor(node: LGraphNode) {
		super(node, "comparer");
		this.seen = undefined; // the stored output the clip was built from
		this.sides = []; // which halves the file holds, left to right: ["A", "B"], ["A"] or ["B"]
		this.audio = false;
		this.note = "";
		this.rate = null; // the clips' frame rate
		this.lossless = false; // the file is quality lossless's webm
		this.hoverX = null; // local x while the pointer is over the picture
	}

	// Follow the stored output: a new run, a tab switch, a history click, a fresh workflow.
	sync() {
		const out = storedOutput(this.node);
		if (out === this.seen) return;
		this.seen = out;
		const entries = out?.[UI_KEY];
		const entry: unknown = Array.isArray(entries) ? entries[0] : undefined;
		if (entry !== undefined && !isComparison(entry))
			throw new Error(`Video Comparer: the output ${JSON.stringify(entry)} is not a comparison`);
		const info = entry;
		this.sides = info?.sides ?? [];
		this.audio = !!info?.audio;
		this.rate = info?.fps ?? null;
		this.lossless = /\.webm$/i.test(info?.filename ?? "");
		const f = info?.frames ?? {};
		this.note =
			this.sides.length === 2 && f.A !== f.B && f.A !== undefined && f.B !== undefined && info?.fps
				? `A ${(f.A / info.fps).toFixed(2)}s · B ${(f.B / info.fps).toFixed(2)}s — cut to the shorter clip`
				: "";
		this.player.load(info ? viewUrl(info) : null);
	}

	controls() {
		return { audio: this.audio, note: this.note };
	}

	fps() {
		return this.rate;
	}

	hover(x: number | null) {
		this.hoverX = x;
		this.redraw();
	}

	// The source rect of one side inside the clip.
	half(side: string): Side | null {
		const [w, h] = this.player.size();
		const i = this.sides.indexOf(side);
		if (!w || !h || i < 0) return null;
		const sw = w / this.sides.length;
		return { sx: i * sw, sw, sh: h };
	}

	// The halves have one size, the picture's.
	frameSize(): [number, number] {
		const h = this.half("B") ?? this.half("A");
		return h ? [h.sw, h.sh] : [0, 0];
	}

	paint(ctx: CanvasRenderingContext2D, box: Rect) {
		const rect = this.fit(box);
		if (rect) return this.drawPicture(ctx, rect, box, this.hoverX);
		const text = this.player.failed
			? "not available (run the workflow again)"
			: this.player.pending()
				? "loading…"
				: "run the workflow to compare";
		if (!this.player.failed || !this.lossless) return drawMessage(ctx, text, box);
		const [bx, by, bw, bh] = box;
		drawMessage(ctx, text, [bx, by - 9, bw, bh]);
		drawMessage(ctx, "or lossless needs Chromium: set quality to fast", [bx, by + 9, bw, bh]);
	}

	// B fills `rect`; with a split, A is drawn from the area's left edge up to it, with the divider
	// and the tags at the area's top corners. One side alone is drawn with its tag.
	drawPicture(ctx: CanvasRenderingContext2D, rect: Rect, [bx, by, bw, bh]: Rect, splitX?: number | null) {
		const pic = this.player.picture();
		if (!pic) return;
		const a = this.half("A");
		const b = this.half("B");
		const draw = (src: Side) => ctx.drawImage(pic, src.sx, 0, src.sw, src.sh, ...rect);
		if (!a || !b) {
			const side = a ?? b;
			if (!side) return;
			draw(side);
			drawTag(ctx, a ? "A" : "B", bx + bw - 8, by + 8, "right", bw - 16);
			return;
		}
		draw(b);
		if (splitX == null) return;
		const x = Math.min(Math.max(splitX, bx), bx + bw);
		ctx.save();
		ctx.beginPath();
		ctx.rect(bx, by, x - bx, bh);
		ctx.clip();
		draw(a);
		ctx.restore();
		ctx.fillStyle = "rgba(255,255,255,.9)";
		ctx.fillRect(x - 1, by, 2, bh);
		drawTag(ctx, "A", bx + 8, by + 8, "left", bw / 2 - 12);
		drawTag(ctx, "B", bx + bw - 8, by + 8, "right", bw / 2 - 12);
	}

	// The loupe follows the split: A left of the pointer's source pixel, B from it on, with the
	// tags and a notch at the split's ends.
	drawLoupe(ctx: CanvasRenderingContext2D, x0: number, y0: number, n: number, ratio: number) {
		const pic = this.player.picture();
		if (!pic) return;
		const a = this.half("A");
		const b = this.half("B");
		if (!a || !b) {
			const side = a ?? b;
			return side ? blit(ctx, pic, side, x0, y0, n, n, 0) : undefined;
		}
		const m = n / 2;
		blit(ctx, pic, a, x0, y0, m, n, 0);
		blit(ctx, pic, b, x0 + m, y0, n - m, n, m);
		const side = n / ratio;
		ctx.save();
		ctx.scale(ratio, ratio);
		ctx.fillStyle = "rgba(255,255,255,.9)";
		ctx.fillRect(side / 2 - 1, 0, 2, 6);
		ctx.fillRect(side / 2 - 1, side - 6, 2, 6);
		drawTag(ctx, "A", 8, 8, "left", side / 2 - 12);
		drawTag(ctx, "B", side - 8, 8, "right", side / 2 - 12);
		ctx.restore();
	}
}

app.registerExtension({
	name: "BCVideoNodes.VideoComparer",
	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData?.name === NODE) installPlayer(nodeType, (node) => new ComparerWidget(node), [320, 300]);
	},
});
