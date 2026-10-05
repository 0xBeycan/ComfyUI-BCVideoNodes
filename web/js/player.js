import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

// The pack's video player, drawn straight onto the node canvas so it moves with the node and
// never lags behind it. Used by the Save Video and Load Video previews and the Video Comparer.
// Under the Vue node renderer the widget gets a canvas of its own instead (PlayerWidget below):
// the player paints into whatever area its widget is given and takes the pointer in that area's
// coordinates, so the same code serves both renderers.
//
// One hidden <video> per node. Nothing plays until asked: the play button at the left of the top
// row or a click on the picture toggles playback, a press on the seek bar at the bottom pauses the
// clip, seeks there and scrubs while it is held (the knob follows the pointer), and on release the
// clip plays on if it was playing; the clip loops, a speaker button mutes it when it has sound.
// The seek bar stops short of the node's bottom resize corners, and a drag that began anywhere
// else never seeks. The picture is letterboxed inside the node; the node keeps whatever size the
// user gives it, and every text drawn on it is cut to fit it.
//
// One seek is in flight at a time. Setting currentTime while the <video> seeks aborts that seek and
// starts over from the previous keyframe, so a drag that seeks on every move would never land a
// frame; a target that comes during a seek waits for it to land instead, and only the newest one
// waits. A seeking <video> has no frame to draw (its readyState drops to HAVE_METADATA until the
// seek lands), so the frame shown before the seek stays on screen until the new one is decoded.
//
// Two options for Load Video: `range` loops playback inside [start, end] seconds (the seek bar
// then spans the range), and `step` samples the picture at that many frames per second: the frame
// under the playhead at each tick, as a loader that keeps or drops source frames would see it.

export const TOP_H = 22;
export const BAR_H = 22;
const KNOB_R = 5;
// A seek in a file without a picture (a speech FLAC) stops this many seconds short of its end:
// Chromium never lands a seek into a FLAC file's last frame once it has read up to the end before
// (the <video> stays seeking at HAVE_METADATA for good, and every later seek waits behind it), and
// FFmpeg's FLAC frames last at most about 105 ms.
const AUDIO_END_GAP = 0.11;
const TAG_FONT = "bold 12px sans-serif";

export function viewUrl(info) {
	const q = new URLSearchParams({ filename: info.filename, subfolder: info.subfolder ?? "", type: info.type ?? "temp" });
	return api.apiURL(`/view?${q}`);
}

// The node's widget called `name`, or undefined.
export function widget(node, name) {
	return node.widgets?.find((w) => w.name === name);
}

// A number as text: at most 3 decimals, no trailing zeros (2.5, 0.267, 15).
export function shortNumber(x) {
	return String(+x.toFixed(3));
}

// The active workflow's change tracker (the frontend's undo history).
export function changeTracker() {
	return app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
}

// The node's last output, keyed the way the frontend stores it: the node id at the root,
// "<subgraph id>:<node id>" inside a subgraph. Filled by the "executed" event, restored with the
// workflow tab and by a click in the queue history, empty after a restart.
export function storedOutput(node) {
	const g = node.graph;
	const key = !g || g === (g.rootGraph ?? g) ? String(node.id) : `${g.id}:${node.id}`;
	return app.nodeOutputs?.[key];
}

// Letterbox [w, h] into the box [x, y, bw, bh].
export function fitRect(w, h, x, y, bw, bh) {
	if (!w || !h) return null;
	const scale = Math.min(bw / w, bh / h);
	return [x + (bw - w * scale) / 2, y + (bh - h * scale) / 2, w * scale, h * scale];
}

// `text` in ctx's current font, cut with an ellipsis to at most `maxWidth` pixels ("" when not
// even the ellipsis fits).
export function fitText(ctx, text, maxWidth) {
	if (ctx.measureText(text).width <= maxWidth) return text;
	let n = text.length;
	while (n > 0 && ctx.measureText(`${text.slice(0, n)}…`).width > maxWidth) n--;
	return n > 0 ? `${text.slice(0, n)}…` : "";
}

// `text` in ctx's current font, broken into lines of at most `width` pixels at the spaces.
export function wrapText(ctx, text, width) {
	const lines = [];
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

// A label on a dark box, its box at most `maxWidth` wide: x is its left edge (align "left") or its
// right edge (align "right").
export function drawTag(ctx, text, x, y, align, maxWidth) {
	ctx.font = TAG_FONT;
	ctx.textBaseline = "top";
	ctx.textAlign = align;
	const fitted = fitText(ctx, text, maxWidth - 10);
	if (!fitted) return;
	const w = ctx.measureText(fitted).width + 10;
	ctx.fillStyle = "rgba(0,0,0,.6)";
	ctx.fillRect(align === "left" ? x - 2 : x - w + 2, y - 2, w, 17);
	ctx.fillStyle = "#fff";
	ctx.fillText(fitted, align === "left" ? x + 3 : x - 3, y);
}

export function drawMessage(ctx, text, [bx, by, bw, bh]) {
	ctx.fillStyle = "#666";
	ctx.font = "12px sans-serif";
	ctx.textAlign = "center";
	ctx.textBaseline = "middle";
	ctx.fillText(fitText(ctx, text, bw - 8), bx + bw / 2, by + bh / 2);
}

// An error over the top of a picture box, wrapped to its width, cut to its height.
export function drawError(ctx, text, [bx, by, bw, bh]) {
	const lineH = 15;
	ctx.save();
	ctx.beginPath();
	ctx.rect(bx, by, bw, bh);
	ctx.clip();
	ctx.font = "12px sans-serif";
	const lines = wrapText(ctx, text, bw - 24).slice(0, Math.max(1, Math.floor((bh - 22) / lineH)));
	ctx.fillStyle = "rgba(0,0,0,.75)";
	ctx.fillRect(bx + 6, by + 6, bw - 12, lines.length * lineH + 10);
	ctx.fillStyle = "#e0b060";
	ctx.textAlign = "left";
	ctx.textBaseline = "top";
	lines.forEach((line, i) => ctx.fillText(line, bx + 12, by + 11 + i * lineH));
	ctx.restore();
}

// Never let a widget problem escape into the canvas or graph teardown: an exception in onRemoved
// aborts LGraph.clear() half way and corrupts the next workflow.
export function guard(fn) {
	try {
		return fn();
	} catch (e) {
		console.error("[BCVideoNodes] player:", e);
	}
}

// Stops a <video> and frees its decoder and buffers.
function release(v) {
	if (!v) return;
	v.pause();
	v.removeAttribute("src");
	v.load();
}

export class Player {
	// `redraw()`: repaints whatever shows the player (by default the node canvas).
	constructor(node, redraw = () => node.setDirtyCanvas?.(true, false)) {
		this.node = node;
		this.redraw = redraw;
		this.el = null;
		this.url = null;
		this.failed = false;
		this.muted = false;
		this.raf = null;
		this.hits = [];
		this.range = null; // [start, end] seconds, or null for the whole clip
		this.step = null; // frames per second the picture is sampled at, or null for every frame
		this.still = null; // the sampled picture while step is set, else the frame held during a seek
		this.held = false; // the still holds the frame shown before the seek in flight
		this.tick = -1;
		this.scrub = null; // while a press that began on the seek bar is held: that bar's seek(x)
		this.target = null; // the newest seek target, waiting for the seek in flight to land
		this.resume = false; // the clip was playing at the press on the seek bar: it plays on after the scrub
		this.until = null; // while playSpan plays a span: the time it pauses at
	}

	dirty() {
		this.redraw();
	}

	// ---- source ---------------------------------------------------------------------------

	load(url) {
		if (url === this.url) return;
		this.unload();
		this.url = url ?? null;
		if (!url) return;
		const v = document.createElement("video");
		v.playsInline = true;
		v.preload = "auto";
		v.loop = true;
		v.muted = this.muted;
		v.addEventListener("loadeddata", () => this.resample());
		v.addEventListener("seeked", () => this.landed());
		v.addEventListener("error", () => {
			this.failed = true;
			this.dirty();
		});
		v.src = url;
		this.el = v;
	}

	// A source that failed to load (a temp file gone after a restart, typically) is drawn as
	// "not available" instead of loading forever; its element is released either way.
	unload() {
		this.stop();
		release(this.el);
		this.el = null;
		this.url = null;
		this.failed = false;
		this.still = null;
		this.held = false;
		this.tick = -1;
		this.target = null;
		this.resume = false;
	}

	// The <video> once it has metadata, else null.
	clip() {
		return this.el && this.el.readyState >= 1 ? this.el : null;
	}

	size() {
		const v = this.clip();
		return v ? [v.videoWidth, v.videoHeight] : [0, 0];
	}

	pending() {
		return !!this.url && !this.failed && !this.clip();
	}

	// ---- playback range and sampling --------------------------------------------------------

	setRange(range) {
		const same = range && this.range && range[0] === this.range[0] && range[1] === this.range[1];
		if (same || (!range && !this.range)) return;
		this.range = range;
		if (range) this.seek(range[0]);
		this.resample();
	}

	setStep(fps) {
		if (fps === this.step) return;
		this.step = fps || null;
		this.resample();
	}

	bounds() {
		const d = this.clip()?.duration || 0;
		if (!this.range) return [0, d];
		return [Math.min(this.range[0], d), Math.min(this.range[1], d)];
	}

	resample() {
		this.tick = -1;
		this.dirty();
	}

	// Called on every paint: keeps playback inside the range (not during a scrub, which may hold the
	// playhead at the range's end) and, with a step, takes the frame under the playhead into the
	// still when the playhead enters a new tick.
	update() {
		const v = this.clip();
		if (!v) return;
		const [start, end] = this.bounds();
		if (this.range && !this.scrub && end > start && (v.currentTime < start - 1e-3 || v.currentTime >= end)) {
			this.seek(start);
			return;
		}
		if (!this.step || v.readyState < 2) return;
		const tick = Math.floor((v.currentTime - start) * this.step + 1e-6);
		if (tick === this.tick && this.still) return;
		this.tick = tick;
		this.grab(v);
	}

	// Copies the <video>'s current frame into the still.
	grab(v) {
		this.still ??= document.createElement("canvas");
		if (this.still.width !== v.videoWidth || this.still.height !== v.videoHeight) {
			this.still.width = v.videoWidth;
			this.still.height = v.videoHeight;
		}
		this.still.getContext("2d").drawImage(v, 0, 0);
	}

	// What to paint: the still with a step (the last sampled frame, also while a seek is on its way);
	// else the <video>, or during a seek the frame it showed before; null while there is no frame.
	picture() {
		const v = this.clip();
		if (!v) return null;
		if (this.step) return this.still;
		return v.readyState >= 2 ? v : this.held ? this.still : null;
	}

	// ---- controls ------------------------------------------------------------------------

	// Top row: play / pause at the left, the time, the speaker when there is sound, a note at the
	// right.
	drawTopRow(ctx, y, width, { audio = false, note = "" } = {}) {
		this.hits = [];
		const v = this.clip();
		if (!v) return;
		const [start, end] = this.bounds();
		const t = Math.max(0, this.time(v) - start);
		const cy = y + TOP_H / 2;

		ctx.fillStyle = "#ddd";
		const cx = 18;
		if (!v.paused) {
			ctx.fillRect(cx - 5, cy - 6, 3, 12);
			ctx.fillRect(cx + 2, cy - 6, 3, 12);
		} else {
			ctx.beginPath();
			ctx.moveTo(cx - 5, cy - 6);
			ctx.lineTo(cx + 6, cy);
			ctx.lineTo(cx - 5, cy + 6);
			ctx.fill();
		}
		this.hits.push({ x: 4, y: y - 2, w: 30, h: TOP_H + 2, action: () => this.toggle() });

		ctx.font = "11px sans-serif";
		ctx.textBaseline = "middle";
		ctx.textAlign = "left";
		ctx.fillStyle = "#bbb";
		const time = `${t.toFixed(2)} / ${(end - start).toFixed(2)}`;
		ctx.fillText(time, 34, cy);

		// the note fits between the time (or the speaker) and the right edge
		let used = 34 + ctx.measureText(time).width;
		if (audio) {
			const sx = used + 12;
			this.drawSpeaker(ctx, sx, cy);
			this.hits.push({ x: sx - 4, y: y - 2, w: 24, h: TOP_H + 2, action: () => this.toggleMute() });
			used = sx + 16;
		}
		if (note) {
			ctx.textAlign = "right";
			ctx.fillStyle = "#e0b060";
			ctx.font = "10px sans-serif";
			ctx.fillText(fitText(ctx, note, width - 6 - used - 8), width - 6, cy);
		}
	}

	// A small speaker: body + cone, two arcs when sounding, a slash when muted.
	drawSpeaker(ctx, x, cy) {
		ctx.fillStyle = this.muted ? "#777" : "#ddd";
		ctx.strokeStyle = ctx.fillStyle;
		ctx.lineWidth = 1.5;
		ctx.beginPath();
		ctx.moveTo(x, cy - 3);
		ctx.lineTo(x + 3, cy - 3);
		ctx.lineTo(x + 7, cy - 6);
		ctx.lineTo(x + 7, cy + 6);
		ctx.lineTo(x + 3, cy + 3);
		ctx.lineTo(x, cy + 3);
		ctx.closePath();
		ctx.fill();
		if (this.muted) {
			ctx.beginPath();
			ctx.moveTo(x + 9, cy - 4);
			ctx.lineTo(x + 15, cy + 4);
			ctx.stroke();
		} else {
			for (const r of [4, 7]) {
				ctx.beginPath();
				ctx.arc(x + 7, cy, r, -Math.PI / 3, Math.PI / 3);
				ctx.stroke();
			}
		}
	}

	// Bottom: the seek bar alone, over the range, ending at `h`, between the two bottom resize
	// corners of a `w` wide node. The canvas renderer hands a press to the node before it checks
	// the corners, so a bar under a corner would take the press that should resize the node.
	drawSeekBar(ctx, w, h) {
		const v = this.clip();
		if (!v) return;
		const [start, end] = this.bounds();
		const d = end - start;
		const t = Math.min(Math.max(this.time(v) - start, 0), d);
		const top = h - BAR_H;
		const cy = top + BAR_H / 2;
		const corner = LiteGraph.LGraphNode.resizeHandleSize;
		const tx = corner + KNOB_R;
		const tw = w - 2 * tx;
		const px = tx + (d > 0 ? (tw * t) / d : 0);
		ctx.fillStyle = "#333";
		ctx.fillRect(tx, cy - 2, tw, 4);
		ctx.fillStyle = "#4a90e2";
		ctx.fillRect(tx, cy - 2, px - tx, 4);
		ctx.beginPath();
		ctx.arc(px, cy, KNOB_R, 0, Math.PI * 2);
		ctx.fillStyle = "#e6e6e6";
		ctx.fill();
		this.hits.push({ x: corner, y: top, w: w - 2 * corner, h: BAR_H, seek: (x) => this.seek(start + ((Math.min(Math.max(x, tx), tx + tw) - tx) / tw) * d) });
	}

	// ---- pointer ---------------------------------------------------------------------------

	hitAt(pos) {
		return this.hits.find((h) => pos[0] >= h.x && pos[0] <= h.x + h.w && pos[1] >= h.y && pos[1] <= h.y + h.h);
	}

	// A press on a control runs it, a press on the seek bar pauses the clip, seeks there and starts
	// a scrub that lasts until the button is released anywhere (then the clip plays on if it was
	// playing), a press on the picture (inPicture) toggles playback, like a video player. Returns
	// whether the press was taken.
	click(pos, inPicture) {
		const h = this.hitAt(pos);
		if (h?.seek) {
			const v = this.clip();
			this.resume ||= !!v && !v.paused;
			this.stop();
			this.scrub = h.seek;
			window.addEventListener("pointerup", () => {
				this.scrub = null;
				this.proceed();
			}, { once: true, capture: true });
			h.seek(pos[0]);
			return true;
		}
		if (h) {
			h.action?.();
			return true;
		}
		if (inPicture && this.clip()) {
			this.toggle();
			return true;
		}
		return false;
	}

	// A move with the button held scrubs only during a scrub a press on the seek bar started, along
	// that bar wherever the pointer is on the node: a drag that began elsewhere (a resize from a
	// corner, a move of the node) never seeks.
	drag(event, pos) {
		if (this.scrub && event.buttons & 1) this.scrub(pos[0]);
	}

	// ---- playback --------------------------------------------------------------------------

	toggle() {
		const v = this.clip();
		if (!v) return;
		if (!v.paused) return this.stop();
		this.resume = false;
		this.play();
	}

	play() {
		const v = this.clip();
		if (!v) return;
		this.until = null;
		v.loop = true;
		v.muted = this.muted;
		v.play().catch(() => {});
		// Repaint on every frame while it plays; a span pauses at its end.
		const step = () => {
			if (this.until != null && !v.seeking && this.target == null && v.currentTime >= this.until) this.stop();
			this.dirty();
			this.raf = v.paused || v !== this.el ? null : requestAnimationFrame(step);
		};
		if (this.raf) cancelAnimationFrame(this.raf);
		this.raf = requestAnimationFrame(step);
	}

	// Plays [start, end] seconds once (a speech line): seeks to start and pauses at end, or at the
	// clip's end, without looping. The next play() plays on as usual.
	playSpan(start, end) {
		const v = this.clip();
		if (!v) return;
		this.resume = false;
		this.seek(start);
		this.play();
		this.until = end;
		v.loop = false;
	}

	stop() {
		this.el?.pause();
		if (this.raf) cancelAnimationFrame(this.raf);
		this.raf = null;
		this.dirty();
	}

	// Seeks to t, or, while a seek is in flight, makes t the target that goes next. The frame on
	// screen is held in the still until the seek lands.
	seek(t) {
		const v = this.clip();
		if (!v) return;
		t = Math.max(0, v.videoWidth ? t : Math.min(t, v.duration - AUDIO_END_GAP));
		if (v.seeking) this.target = t;
		else if (t !== v.currentTime) {
			this.held = !this.step && v.readyState >= 2;
			if (this.held) this.grab(v);
			v.currentTime = t;
		}
		this.dirty();
	}

	// A seek landed: the target that waited for it goes next; when none did, a scrub that was let go
	// plays on.
	landed() {
		const t = this.target;
		this.target = null;
		this.held = false;
		if (t != null) this.seek(t);
		this.proceed();
		this.resample();
	}

	// Plays the clip on after a scrub, once the seek bar is let go and the last seek has landed, if
	// it was playing at the press.
	proceed() {
		const v = this.clip();
		if (!this.resume || this.scrub || !v || v.seeking || this.target != null) return;
		this.resume = false;
		this.play();
	}

	// Where the playhead is going: the target that waits, else the <video>'s own time (during a seek,
	// the seek's).
	time(v) {
		return this.target ?? v.currentTime;
	}

	toggleMute() {
		this.muted = !this.muted;
		if (this.el) this.el.muted = this.muted;
		this.dirty();
	}
}

// A canvas widget that spans the node below the node's other widgets. On the node canvas litegraph
// gives it a small row (computeSize), and `draw` paints from that row down to the node's bottom
// edge, so the preview scales with the node and never makes the node grow. The Vue node renderer
// paints it into a canvas of its own (WidgetLegacy) in a row that grows with the node, because the
// widget has a layout size (computeLayoutSize; the canvas renderer reads computeSize first); that
// canvas is stretched over the row and the player fills it. `paint(ctx, box)` draws the picture.
export class PlayerWidget {
	constructor(node, name) {
		this.type = "BCV_PLAYER";
		this.name = name;
		this.node = node;
		this.value = null;
		this.serialize = false; // not written to the workflow file
		this.options = { serialize: false }; // not sent in the prompt
		this.player = new Player(node, () => this.redraw());
		this.shown = null; // the picture box of the last paint, in the coordinates the pointer comes in
		this.queued = false; // a repaint of the widget's own canvas is due at the next frame
	}

	computeSize(width) {
		return [width, TOP_H];
	}

	computeLayoutSize() {
		return { minHeight: TOP_H + 20 + BAR_H, minWidth: 0 };
	}

	// Repaints the widget: on the node canvas with the node; the Vue renderer repaints the widget's
	// own canvas only through triggerDraw, at most once a frame and never inside a paint.
	redraw() {
		this.node.setDirtyCanvas?.(true, false);
		if (!this.triggerDraw || this.queued) return;
		this.queued = true;
		requestAnimationFrame(() => {
			this.queued = false;
			guard(() => this.triggerDraw?.());
		});
	}

	// The picture box: below the top row, above the seek bar that ends at `bottom`.
	box(y, width, bottom) {
		const top = y + TOP_H;
		return [4, top, width - 8, Math.max(20, bottom - BAR_H - top)];
	}

	inBox(pos) {
		const b = this.shown;
		return !!b && pos[0] >= b[0] && pos[0] <= b[0] + b[2] && pos[1] >= b[1] && pos[1] <= b[1] + b[3];
	}

	// The widget that paints and takes the pointer in this one's place: itself while its node is in a
	// graph. An undo or a redo loads the graph again (ChangeTracker.updateState -> app.loadGraphData), so
	// the node and this widget are replaced by new objects, and the removed node's graph is null. The Vue
	// nodes renderer keeps the node's element and this widget's canvas (WidgetLegacy, keyed by the node id
	// and the widget name) and binds that canvas to a widget only when it mounts, leaves linear mode or
	// shows another graph (frontend 1.53.6, WidgetLegacy.vue bindWidget): it goes on painting, and handing
	// the pointer to, the removed widget. So the removed widget passes both on to its successor, the
	// widget of its name on the node of its id in the canvas's graph (where WidgetLegacy looks it up),
	// and lends it the canvas's repaint (triggerDraw) for as long as the canvas stays bound to it. The
	// first paint after the undo is the one the removed widget's unload asks for (Player.stop). Null
	// when there is no successor (the node is gone).
	live() {
		if (this.node.graph) return this;
		const node = app.canvas?.graph?.getNodeById(this.node.id);
		const next = node && widget(node, this.name);
		if (next?.type !== this.type) return null; // not instanceof: addCustomWidget re-prototypes the widget
		next.triggerDraw ??= () => this.triggerDraw?.();
		return next;
	}

	draw(ctx, node, _width, y) {
		const w = this.live();
		if (w !== this) return w?.draw(ctx, w.node, _width, y);
		ctx.save();
		guard(() => {
			// On the node canvas the widget spans the node (not the width the Vue renderer leaves on
			// the widget, which would stick after switching back); in the Vue renderer its own canvas.
			const own = ctx.canvas !== app.canvas?.canvas;
			const [width, bottom] = own ? fill(ctx, this) : node.size;
			this.sync?.();
			this.player.update();
			this.player.drawTopRow(ctx, y, width, this.controls?.() ?? {});
			const box = this.box(y, width, bottom);
			this.shown = box;
			ctx.fillStyle = "#111";
			ctx.fillRect(...box);
			this.paint(ctx, box);
			this.player.drawSeekBar(ctx, width, bottom);
		});
		ctx.restore();
	}

	paint(ctx, box) {}

	// A press inside the widget: on the node canvas only one inside its own row (the rest come from
	// the node's onMouseDown), in the Vue renderer any on its canvas.
	mouse(event, pos) {
		const w = this.live();
		if (w !== this) return w?.mouse(event, pos) ?? false;
		if (event.type !== "pointerdown" && event.type !== "mousedown") return false;
		return this.player.click(pos, this.inBox(pos));
	}

	// The pointer moved over the player, the button held or not.
	move(event, pos) {
		this.hover?.(this.inBox(pos) ? pos[0] : null);
		this.player.drag(event, pos);
	}
}

// The Vue renderer's canvas of a widget: it sizes the canvas to the widget's computed height (the
// top row's) and to its width on screen, which is the zoomed width, while the canvas lies in the
// node unzoomed and the pointer comes in its unzoomed pixels. So the canvas is stretched over the
// row the node gives the widget and its bitmap sized to its own unzoomed size, at the renderer's
// pixel ratio. It hands the widget presses and drags but not a pointer that moves without a
// press: the widget listens for those itself (and passes them on, as the presses, after an undo:
// PlayerWidget.live). Returns the canvas's [width, height].
const fitted = new WeakSet();
function fill(ctx, widget) {
	const c = ctx.canvas;
	if (!fitted.has(c)) {
		fitted.add(c);
		c.style.height = "100%";
		c.addEventListener("pointermove", (e) => guard(() => widget.live()?.move(e, [e.offsetX, e.offsetY])));
		c.addEventListener("pointerleave", () => guard(() => widget.live()?.hover?.(null)));
	}
	const scale = ctx.getTransform().a || 1;
	const size = [c.clientWidth, c.clientHeight];
	const [pw, ph] = size.map((x) => Math.round(x * scale));
	if (c.width !== pw || c.height !== ph) {
		c.width = pw; // resets the context
		c.height = ph;
		ctx.setTransform(scale, 0, 0, scale, 0, 0);
	}
	return size;
}

// Wires a PlayerWidget into a node type: created with the node (at a minimum size for a new node;
// a loaded node keeps its saved size), clicks and drags routed from anywhere on the node, the
// clip stopped and released when the node is removed. `make(node)` returns the widget.
export function installPlayer(nodeType, make, minSize = [320, 300]) {
	const onNodeCreated = nodeType.prototype.onNodeCreated;
	nodeType.prototype.onNodeCreated = function (...args) {
		const r = onNodeCreated?.apply(this, args);
		this.bcvPlayer = make(this);
		this.addCustomWidget(this.bcvPlayer);
		this.setSize([Math.max(this.size[0], minSize[0]), Math.max(this.size[1], minSize[1])]);
		return r;
	};

	const onMouseDown = nodeType.prototype.onMouseDown;
	nodeType.prototype.onMouseDown = function (event, pos, ...rest) {
		const w = this.bcvPlayer;
		if (w && guard(() => w.player.click(pos, w.inBox(pos)))) return true;
		return onMouseDown?.apply(this, [event, pos, ...rest]);
	};

	const onMouseMove = nodeType.prototype.onMouseMove;
	nodeType.prototype.onMouseMove = function (event, pos, ...rest) {
		const r = onMouseMove?.apply(this, [event, pos, ...rest]);
		const w = this.bcvPlayer;
		if (w) guard(() => w.move(event, pos));
		return r;
	};

	const onMouseEnter = nodeType.prototype.onMouseEnter;
	nodeType.prototype.onMouseEnter = function (event, pos, ...rest) {
		const r = onMouseEnter?.apply(this, [event, pos, ...rest]);
		const w = this.bcvPlayer;
		if (w && pos) guard(() => w.hover?.(w.inBox(pos) ? pos[0] : null));
		return r;
	};

	const onMouseLeave = nodeType.prototype.onMouseLeave;
	nodeType.prototype.onMouseLeave = function (...args) {
		const r = onMouseLeave?.apply(this, args);
		guard(() => this.bcvPlayer?.hover?.(null));
		return r;
	};

	// A run's output: the Vue renderer repaints a widget's canvas only when asked, and the paint
	// follows the stored output.
	const onExecuted = nodeType.prototype.onExecuted;
	nodeType.prototype.onExecuted = function (...args) {
		const r = onExecuted?.apply(this, args);
		guard(() => this.bcvPlayer?.redraw());
		return r;
	};

	const onRemoved = nodeType.prototype.onRemoved;
	nodeType.prototype.onRemoved = function (...args) {
		guard(() => this.bcvPlayer?.player.unload());
		return onRemoved?.apply(this, args);
	};
}
