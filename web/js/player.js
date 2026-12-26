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
//
// The real pixels. The letterboxed picture shows a large clip scaled down, so two buttons at the
// right of the top row show its own pixels. The loupe (a magnifier, on until pressed again) shows,
// while the pointer is over the picture, a square beside the pointer with the source pixels around
// it at 1:1: one source pixel per device pixel (half a CSS pixel on a Retina screen), never
// smoothed. It is a page element of its own (Loupe below), so neither the graph's zoom nor the
// resolution of the canvas the node is drawn on changes it. The fullscreen button opens the viewer
// (Viewer below): the same <video> over the whole window, zoomed and panned from fit or 1:1, the
// smaller, up to MAX_ZOOM times 1:1 or fit, the larger. Each widget draws its picture for both
// (frameSize, drawPicture, drawLoupe), so the Video Comparer's split and Load Video's crop look the
// same there as in the node. Nothing of either is saved: both are views of the clip the node
// already plays. A clip without a picture (a speech file: frameSize 0) gets neither button.
export const TOP_H = 22;
export const BAR_H = 22;
const KNOB_R = 5;
// A seek in a file without a picture (a speech FLAC) stops this many seconds short of its end:
// Chromium never lands a seek into a FLAC file's last frame once it has read up to the end before
// (the <video> stays seeking at HAVE_METADATA for good, and every later seek waits behind it), and
// FFmpeg's FLAC frames last at most about 105 ms.
const AUDIO_END_GAP = 0.11;
const TAG_FONT = "bold 12px sans-serif";
// the loupe and fullscreen buttons at the right of the top row
const BUTTON_W = 26;
// the loupe's side in CSS pixels, and its distance from the pointer
const LOUPE = 200;
const LOUPE_GAP = 24;
// the viewer: its control bar's height, its largest zoom (times 1:1), the page layer it opens on
// (the loupe one above)
const VIEWER_BAR_H = 44;
const MAX_ZOOM = 8;
const LAYER = 10000;
// A node's output entry naming a file for /view: the fields viewUrl reads are checked, the entry's
// other fields are left to the caller to check.
export function isViewFile(value) {
    return (isRecord(value) &&
        typeof value.filename === "string" &&
        (value.subfolder === undefined || typeof value.subfolder === "string") &&
        (value.type === undefined || typeof value.type === "string"));
}
export function viewUrl(info) {
    const q = new URLSearchParams({
        filename: info.filename,
        subfolder: info.subfolder ?? "",
        type: info.type ?? "temp",
    });
    return api.apiURL(`/view?${q}`);
}
// The node's widget called `name`, or undefined.
export function widget(node, name) {
    return node.widgets?.find((w) => w.name === name);
}
// The nodes of `type` in the open workflow: the root graph's and every subgraph's.
export function graphNodes(type) {
    const graph = app.rootGraph;
    return [graph, ...graph.subgraphs.values()].flatMap((g) => g.nodes.filter((node) => node.type === type));
}
// A number as text: at most 3 decimals, no trailing zeros (2.5, 0.267, 15).
export function shortNumber(x) {
    return String(+x.toFixed(3));
}
// The active workflow's change tracker (the frontend's undo history).
export function changeTracker() {
    return app.extensionManager.workflow.activeWorkflow?.changeTracker;
}
// The node's last output, keyed the way the frontend stores it: the node id at the root,
// "<subgraph id>:<node id>" inside a subgraph. Filled by the "executed" event, restored with the
// workflow tab and by a click in the queue history, empty after a restart.
export function storedOutput(node) {
    const g = node.graph;
    const key = !g || g === g.rootGraph ? String(node.id) : `${g.id}:${node.id}`;
    return app.nodeOutputs[key];
}
// Letterbox [w, h] into the box [x, y, bw, bh].
export function fitRect(w, h, x, y, bw, bh) {
    if (!w || !h)
        return null;
    const scale = Math.min(bw / w, bh / h);
    return [x + (bw - w * scale) / 2, y + (bh - h * scale) / 2, w * scale, h * scale];
}
// `text` in ctx's current font, cut with an ellipsis to at most `maxWidth` pixels ("" when not
// even the ellipsis fits).
export function fitText(ctx, text, maxWidth) {
    if (ctx.measureText(text).width <= maxWidth)
        return text;
    let n = text.length;
    while (n > 0 && ctx.measureText(`${text.slice(0, n)}…`).width > maxWidth)
        n--;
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
        }
        else
            line = next;
    }
    if (line)
        lines.push(line);
    return lines;
}
// A label on a dark box, its box at most `maxWidth` wide: x is its left edge (align "left") or its
// right edge (align "right").
export function drawTag(ctx, text, x, y, align, maxWidth) {
    ctx.font = TAG_FONT;
    ctx.textBaseline = "top";
    ctx.textAlign = align;
    const fitted = fitText(ctx, text, maxWidth - 10);
    if (!fitted)
        return;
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
// Copies the source pixels [x0, x0 + w) x [y0, y0 + h) of one side of the picture (`side`: { sx, sw,
// sh }, its left edge in the picture and its size) to (dx, 0) of `ctx`, one to one; what lies
// outside the side is left as it is.
export function blit(ctx, pic, side, x0, y0, w, h, dx) {
    const left = Math.max(x0, 0);
    const top = Math.max(y0, 0);
    const right = Math.min(x0 + w, side.sw);
    const bottom = Math.min(y0 + h, side.sh);
    if (right <= left || bottom <= top)
        return;
    ctx.drawImage(pic, side.sx + left, top, right - left, bottom - top, dx + left - x0, top - y0, right - left, bottom - top);
}
// Never let a widget problem escape into the canvas or graph teardown: an exception in onRemoved
// aborts LGraph.clear() half way and corrupts the next workflow.
export function guard(fn) {
    try {
        return fn();
    }
    catch (e) {
        console.error("[BCVideoNodes] player:", e);
    }
}
// A JSON object: the check that narrows what the server sends (a node's output, a route's answer, the
// node definition) before its fields are read.
export function isRecord(value) {
    return typeof value === "object" && value !== null;
}
// Stops a <video> and frees its decoder and buffers.
function release(v) {
    if (!v)
        return;
    v.pause();
    v.removeAttribute("src");
    v.load();
}
// ⛶: four corner brackets around (cx, cy).
function drawFullscreenIcon(ctx, cx, cy) {
    const r = 6;
    const k = 3.5;
    ctx.strokeStyle = "#ddd";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (const [sx, sy] of [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, 1],
    ]) {
        ctx.moveTo(cx + sx * r, cy + sy * (r - k));
        ctx.lineTo(cx + sx * r, cy + sy * r);
        ctx.lineTo(cx + sx * (r - k), cy + sy * r);
    }
    ctx.stroke();
}
// A magnifier, a lens and its handle, on a blue key while the loupe is on.
function drawLoupeIcon(ctx, cx, cy, on) {
    if (on) {
        ctx.fillStyle = "#4a90e2";
        ctx.beginPath();
        ctx.roundRect(cx - 11, cy - 9, 22, 18, 4);
        ctx.fill();
    }
    ctx.strokeStyle = on ? "#fff" : "#ddd";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx - 1.5, cy - 1.5, 4.5, 0, Math.PI * 2);
    ctx.moveTo(cx + 1.8, cy + 1.8);
    ctx.lineTo(cx + 6, cy + 6);
    ctx.stroke();
}
export class Player {
    // `redraw()`: repaints whatever shows the player (by default the node canvas).
    constructor(node, redraw = () => node.setDirtyCanvas(true, false)) {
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
        this.audioOnly = false; // the clips have no picture by design (speech files: speech_view.ts)
    }
    dirty() {
        this.redraw();
    }
    // ---- source ---------------------------------------------------------------------------
    load(url) {
        if (url === this.url)
            return;
        this.unload();
        this.url = url ?? null;
        if (!url)
            return;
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
        // A source with no picture fails as an error does: in a file with sound and a video codec the browser cannot
        // decode (HEVC in Chromium), the browser plays the sound, reports a 0 x 0 video and never an error. Its
        // element is released (no top row, no sound); the url stays, so the same file is not loaded again. A player
        // of sound alone (audioOnly: the speech files) has no picture to fail.
        v.addEventListener("loadedmetadata", () => {
            if (v.videoWidth || this.audioOnly || v !== this.el)
                return;
            release(v);
            this.el = null;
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
        if (same || (!range && !this.range))
            return;
        this.range = range;
        if (range)
            this.seek(range[0]);
        this.resample();
    }
    setStep(fps) {
        if (fps === this.step)
            return;
        this.step = fps || null;
        this.resample();
    }
    bounds() {
        const d = this.clip()?.duration || 0;
        if (!this.range)
            return [0, d];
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
        if (!v)
            return;
        const [start, end] = this.bounds();
        if (this.range && !this.scrub && end > start && (v.currentTime < start - 1e-3 || v.currentTime >= end)) {
            this.seek(start);
            return;
        }
        if (!this.step || v.readyState < 2)
            return;
        const tick = Math.floor((v.currentTime - start) * this.step + 1e-6);
        if (tick === this.tick && this.still)
            return;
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
        this.still.getContext("2d")?.drawImage(v, 0, 0);
    }
    // What to paint: the still with a step (the last sampled frame, also while a seek is on its way);
    // else the <video>, or during a seek the frame it showed before; null while there is no frame.
    picture() {
        const v = this.clip();
        if (!v)
            return null;
        if (this.step)
            return this.still;
        return v.readyState >= 2 ? v : this.held ? this.still : null;
    }
    // ---- controls ------------------------------------------------------------------------
    // Top row: play / pause at the left, the time, the speaker when there is sound, a note, and at
    // the right the loupe toggle (`loupe`: { on, toggle }) and the fullscreen button (`fullscreen`:
    // its action) when given, mirroring the play button's place.
    drawTopRow(ctx, y, width, { audio = false, note = "", loupe = null, fullscreen = null } = {}) {
        this.hits = [];
        const v = this.clip();
        if (!v)
            return;
        const [start, end] = this.bounds();
        const t = Math.max(0, this.time(v) - start);
        const cy = y + TOP_H / 2;
        ctx.fillStyle = "#ddd";
        const cx = 18;
        if (!v.paused) {
            ctx.fillRect(cx - 5, cy - 6, 3, 12);
            ctx.fillRect(cx + 2, cy - 6, 3, 12);
        }
        else {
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
        // the note fits between the time (or the speaker) and the buttons
        let used = 34 + ctx.measureText(time).width;
        if (audio) {
            const sx = used + 12;
            this.drawSpeaker(ctx, sx, cy);
            this.hits.push({ x: sx - 4, y: y - 2, w: 24, h: TOP_H + 2, action: () => this.toggleMute() });
            used = sx + 16;
        }
        let right = width - 4;
        const button = (draw, action) => {
            right -= BUTTON_W;
            draw(right + BUTTON_W / 2);
            this.hits.push({ x: right, y: y - 2, w: BUTTON_W, h: TOP_H + 2, action });
        };
        if (fullscreen)
            button((x) => drawFullscreenIcon(ctx, x, cy), fullscreen);
        if (loupe)
            button((x) => drawLoupeIcon(ctx, x, cy, loupe.on), loupe.toggle);
        if (note) {
            ctx.textAlign = "right";
            ctx.fillStyle = "#e0b060";
            ctx.font = "10px sans-serif";
            ctx.fillText(fitText(ctx, note, right - 2 - used - 8), right - 2, cy);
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
        }
        else {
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
        if (!v)
            return;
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
        this.hits.push({
            x: corner,
            y: top,
            w: w - 2 * corner,
            h: BAR_H,
            seek: (x) => this.seek(start + ((Math.min(Math.max(x, tx), tx + tw) - tx) / tw) * d),
        });
    }
    // ---- pointer ---------------------------------------------------------------------------
    hitAt(pos) {
        return this.hits.find((h) => pos[0] >= h.x && pos[0] <= h.x + h.w && pos[1] >= h.y && pos[1] <= h.y + h.h);
    }
    // A press on a control runs it, a press on the seek bar starts a scrub along it, a press on the
    // picture (inPicture) toggles playback, like a video player. Returns whether the press was taken.
    click(pos, inPicture) {
        const h = this.hitAt(pos);
        if (h?.seek) {
            this.scrubWith(h.seek);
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
    // A scrub along a seek bar whose `seek(x)` seeks to the bar's point x: the clip pauses, the scrub
    // lasts until the button is released anywhere, then the clip plays on if it was playing.
    scrubWith(seek) {
        const v = this.clip();
        this.resume ||= !!v && !v.paused;
        this.stop();
        this.scrub = seek;
        window.addEventListener("pointerup", () => {
            this.scrub = null;
            this.proceed();
        }, { once: true, capture: true });
    }
    // A move with the button held scrubs only during a scrub a press on the seek bar started, along
    // that bar wherever the pointer is on the node: a drag that began elsewhere (a resize from a
    // corner, a move of the node) never seeks.
    drag(event, pos) {
        if (this.scrub && event.buttons & 1)
            this.scrub(pos[0]);
    }
    // ---- playback --------------------------------------------------------------------------
    toggle() {
        const v = this.clip();
        if (!v)
            return;
        if (!v.paused)
            return this.stop();
        this.resume = false;
        this.play();
    }
    play() {
        const v = this.clip();
        if (!v)
            return;
        this.until = null;
        v.loop = true;
        v.muted = this.muted;
        // A play cut short by a pause or a new source (AbortError) is no error, nor one of a source the browser cannot
        // play (NotSupportedError), which the element's error event reports in the node.
        v.play().catch((e) => {
            if (!(e instanceof DOMException && (e.name === "AbortError" || e.name === "NotSupportedError")))
                console.error("[BCVideoNodes] player:", e);
        });
        // Repaint on every frame while it plays; a span pauses at its end.
        const step = () => {
            if (this.until != null && !v.seeking && this.target == null && v.currentTime >= this.until)
                this.stop();
            this.dirty();
            this.raf = v.paused || v !== this.el ? null : requestAnimationFrame(step);
        };
        if (this.raf)
            cancelAnimationFrame(this.raf);
        this.raf = requestAnimationFrame(step);
    }
    // Plays [start, end] seconds once (a speech line): seeks to start and pauses at end, or at the
    // clip's end, without looping. The next play() plays on as usual.
    playSpan(start, end) {
        const v = this.clip();
        if (!v)
            return;
        this.resume = false;
        this.seek(start);
        this.play();
        this.until = end;
        v.loop = false;
    }
    stop() {
        this.el?.pause();
        if (this.raf)
            cancelAnimationFrame(this.raf);
        this.raf = null;
        this.dirty();
    }
    // Seeks to t, or, while a seek is in flight, makes t the target that goes next. The frame on
    // screen is held in the still until the seek lands.
    seek(t) {
        const v = this.clip();
        if (!v)
            return;
        t = Math.max(0, v.videoWidth ? t : Math.min(t, v.duration - AUDIO_END_GAP));
        if (v.seeking)
            this.target = t;
        else if (t !== v.currentTime) {
            this.held = !this.step && v.readyState >= 2;
            if (this.held)
                this.grab(v);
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
        if (t != null)
            this.seek(t);
        this.proceed();
        this.resample();
    }
    // Plays the clip on after a scrub, once the seek bar is let go and the last seek has landed, if
    // it was playing at the press.
    proceed() {
        const v = this.clip();
        if (!this.resume || this.scrub || !v || v.seeking || this.target != null)
            return;
        this.resume = false;
        this.play();
    }
    // Where the playhead is going: the target that waits, else the <video>'s own time (during a seek,
    // the seek's).
    time(v) {
        return this.target ?? v.currentTime;
    }
    // [the frame under the playhead counted from the range's start, the frames in the range], at
    // `fps`; null without a clip or a frame rate.
    frame(fps) {
        const v = this.clip();
        if (!v || !fps)
            return null;
        const [start, end] = this.bounds();
        const count = Math.max(1, Math.round((end - start) * fps));
        return [Math.min(Math.max(Math.floor((this.time(v) - start) * fps + 1e-6), 0), count - 1), count];
    }
    // Pauses and shows the frame `by` frames from the one under the playhead, inside the range. The
    // seek goes to the middle of the frame's time: a container's timestamps are rounded (WebM's to
    // the millisecond), and a seek to a frame's exact start can land on the frame before it.
    stepFrame(by, fps) {
        const f = this.frame(fps);
        if (!f || !fps)
            return;
        this.resume = false;
        this.stop();
        const n = Math.min(Math.max(f[0] + by, 0), f[1] - 1);
        this.seek(this.bounds()[0] + (n + 0.5) / fps);
    }
    toggleMute() {
        this.muted = !this.muted;
        if (this.el)
            this.el.muted = this.muted;
        this.dirty();
    }
}
// Whether the frontend is `major`.`minor` or newer, from the version it sets on the window (App.vue); false when it
// sets none.
function frontendFrom(major, minor) {
    const version = Reflect.get(window, "__COMFYUI_FRONTEND_VERSION__");
    if (typeof version !== "string")
        return false;
    const [ma = 0, mi = 0] = version.split(".").map(Number);
    return ma > major || (ma === major && mi >= minor);
}
// A canvas widget that spans the node below the node's other widgets. On the node canvas litegraph
// gives it a small row (computeSize), and `draw` paints from that row down to the node's bottom
// edge, so the preview scales with the node and never makes the node grow. The Vue node renderer
// paints it into a canvas of its own (WidgetLegacy) in a row that grows with the node, because the
// widget has a layout size (computeLayoutSize; the canvas renderer reads computeSize first); that
// canvas is stretched over the row and the player fills it.
//
// A subclass draws its picture: `paint(ctx, box)` in the node (the picture, or a message without
// one), through `fit(box)` and `drawPicture(ctx, rect, area, splitX)`, which the viewer calls too
// with a zoomed rect; `frameSize()` is the picture's size in source pixels, `drawLoupe` its pixels
// for the loupe, `fps()` its frame rate for the viewer's frame steps.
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
        this.rect = null; // the picture's rect in that box at the last paint, null without a picture
        this.queued = false; // a repaint of the widget's own canvas is due at the next frame
        this.magnify = false; // the loupe is on
        this.pointer = null; // while the pointer is over the picture box: its point there and on the page
        this.moved = null; // the last pointer event move() got
        this.surface = null; // the canvas of the last paint: the node canvas, or the Vue renderer's own
    }
    // deprecated-kept: the node canvas reads computeSize before computeLayoutSize for the widget's small row (above).
    // Under Vue nodes from frontend 1.61 there is none: 1.61 takes a widget with computeSize as a fixed row, drawn and
    // pressed only within its height (the top row), and one with computeLayoutSize alone as a row that grows. Up to
    // 1.59 the Vue renderer reads computeLayoutSize first, and litegraph places a press in the row computeSize gives.
    get computeSize() {
        if (LiteGraph.vueNodesMode && frontendFrom(1, 61))
            return undefined;
        return (width) => [width, TOP_H];
    }
    computeLayoutSize() {
        return { minHeight: TOP_H + 20 + BAR_H, minWidth: 0 };
    }
    // Repaints the widget: on the node canvas with the node; the Vue renderer repaints the widget's
    // own canvas only through triggerDraw, at most once a frame and never inside a paint. An open
    // viewer of this widget draws the change too.
    redraw() {
        this.node.setDirtyCanvas(true, false);
        if (viewer?.widget === this)
            viewer.drawn = "";
        if (!this.triggerDraw || this.queued)
            return;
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
    // shows another graph (WidgetLegacy.vue bindWidget): it goes on painting, and handing the pointer to,
    // the removed widget. So the removed widget passes both on to its successor, the widget of its name
    // on the node of its id in the canvas's graph (where WidgetLegacy looks it up), and lends it the
    // canvas's repaint (triggerDraw) for as long as the canvas stays bound to it. The first paint after
    // the undo is the one the removed widget's unload asks for (Player.stop). Null when there is no
    // successor (the node is gone).
    live() {
        if (this.node.graph)
            return this;
        const node = app.canvas.graph?.getNodeById(this.node.id);
        const next = node ? widget(node, this.name) : undefined;
        if (!isPlayerWidget(next, this.type))
            return null; // not instanceof: addCustomWidget re-prototypes the widget
        next.triggerDraw ??= () => this.triggerDraw?.();
        return next;
    }
    draw(ctx, node, _width, y) {
        const w = this.live();
        if (w !== this)
            return w?.draw(ctx, w.node, _width, y);
        ctx.save();
        guard(() => {
            // On the node canvas the widget spans the node (not the width the Vue renderer leaves on
            // the widget, which would stick after switching back); in the Vue renderer its own canvas.
            const own = ctx.canvas !== app.canvas.canvas;
            const [width, bottom] = own ? fill(ctx, this) : node.size;
            // On its own canvas the widget paints from its top (fill sets the transform): frontend 1.61 hands a
            // grown row the y the node canvas would give it, with a translation fill drops.
            const top = own ? 1 : y;
            // the pointer's point is in the last canvas's coordinates: on another canvas (the renderer
            // switched, the Vue canvas remounted) the widget starts without it, until a move there
            if (this.surface && ctx.canvas !== this.surface)
                this.leave();
            this.surface = ctx.canvas;
            this.sync?.();
            this.player.update();
            // the loupe and the viewer show the picture: a clip without one (a speech file) gets neither
            const views = this.frameSize()[0]
                ? {
                    loupe: { on: this.magnify, toggle: () => this.toggleLoupe() },
                    fullscreen: () => openViewer(this),
                }
                : {};
            this.player.drawTopRow(ctx, top, width, { ...this.controls?.(), ...views });
            const box = this.box(top, width, bottom);
            this.shown = box;
            this.rect = null;
            ctx.fillStyle = "#111";
            ctx.fillRect(...box);
            this.paint(ctx, box);
            this.player.drawSeekBar(ctx, width, bottom);
            this.magnifier();
        });
        ctx.restore();
    }
    paint(_ctx, _box) { }
    // The picture letterboxed into `box`, kept for the loupe; null while there is no picture.
    fit(box) {
        this.rect = this.player.picture() ? fitRect(...this.frameSize(), ...box) : null;
        return this.rect;
    }
    // The picture's size in source pixels.
    frameSize() {
        return this.player.size();
    }
    // Draws the picture into `rect` (which may reach past `area`, the part on screen); `splitX` is the
    // pointer's x, for a picture that follows it.
    drawPicture(ctx, rect, _area, _splitX) {
        const pic = this.player.picture();
        if (pic)
            ctx.drawImage(pic, ...rect);
    }
    // The loupe's pixels: the n x n source pixels from (x0, y0) of the picture, one per pixel of `ctx`
    // (device pixels, `ratio` to a CSS pixel).
    drawLoupe(ctx, x0, y0, n, _ratio) {
        const [sw, sh] = this.frameSize();
        const pic = this.player.picture();
        if (pic)
            blit(ctx, pic, { sx: 0, sw, sh }, x0, y0, n, n, 0);
    }
    // The frame rate the viewer steps frames at, or null.
    fps() {
        return null;
    }
    toggleLoupe() {
        this.magnify = !this.magnify;
        this.redraw();
    }
    // A press inside the widget: on the node canvas only one inside its own row (the rest come from
    // the node's onMouseDown), in the Vue renderer any on its canvas.
    mouse(event, pos) {
        const w = this.live();
        if (w !== this)
            return w?.mouse(event, pos) ?? false;
        if (event.type !== "pointerdown")
            return false;
        return this.player.click(pos, this.inBox(pos));
    }
    // The pointer moved over the player, the button held or not.
    move(event, pos) {
        this.moved = event;
        const inside = this.inBox(pos);
        this.hover?.(inside ? pos[0] : null);
        this.pointer = inside ? { pos: [pos[0], pos[1]], page: [event.clientX, event.clientY] } : null;
        this.magnifier();
        this.player.drag(event, pos);
    }
    // The pointer left the player.
    leave() {
        this.hover?.(null);
        this.pointer = null;
        this.magnifier();
    }
    // The loupe, shown at the pointer while it is on and the pointer is over the picture, else hidden.
    // Called on every move and every paint, so it follows playback.
    magnifier() {
        const p = this.pointer;
        const r = this.rect;
        const [x, y] = p?.pos ?? [NaN, NaN];
        if (!this.magnify || !r || !p || !(x >= r[0] && x < r[0] + r[2] && y >= r[1] && y < r[1] + r[3]))
            return loupe.hide(this);
        const [w, h] = this.frameSize();
        loupe.show(this, this, ((x - r[0]) * w) / r[2], ((y - r[1]) * h) / r[3], ...p.page);
    }
    // Whether the pointer left this widget without a leave (Loupe.watch): `latest`, the page's last
    // pointer move, did not reach it (the pointer is elsewhere); its node is not in the graph on
    // screen (Escape out of a subgraph sets the canvas's graph without a leave for the node under
    // the pointer); or the canvas it paints on is gone (the Vue renderer unmounted it).
    stale(latest) {
        return (!!latest && latest !== this.moved) || this.node.graph !== app.canvas.graph || !this.surface?.isConnected;
    }
}
// A widget of a PlayerWidget's type is one (PlayerWidget.live).
function isPlayerWidget(w, type) {
    return w?.type === type;
}
// The Vue renderer's canvas of a widget: it sizes the canvas to the widget's computed height (the
// top row's) and to its width on screen, which is the zoomed width, while the canvas lies in the
// node unzoomed and the pointer comes in its unzoomed pixels. So the canvas is stretched over the
// row the node gives the widget and its bitmap sized to its own unzoomed size, at the renderer's
// pixel ratio (WidgetLegacy's fixed 2: a Retina screen's own at 100% zoom). It hands the widget
// presses and drags but not a pointer that moves without a press: the widget listens for those
// itself (and passes them on, as the presses, after an undo: PlayerWidget.live). Returns the
// canvas's [width, height].
const fitted = new WeakSet();
function fill(ctx, widget) {
    const c = ctx.canvas;
    if (!fitted.has(c)) {
        fitted.add(c);
        c.style.height = "100%";
        c.addEventListener("pointermove", (e) => guard(() => widget.live()?.move(e, [e.offsetX, e.offsetY])));
        c.addEventListener("pointerleave", () => guard(() => widget.live()?.leave()));
    }
    const scale = ctx.getTransform().a || 1;
    const size = [c.clientWidth, c.clientHeight];
    const [pw, ph] = size.map((x) => Math.round(x * scale));
    if (pw === undefined || ph === undefined)
        return size;
    if (c.width !== pw || c.height !== ph) {
        c.width = pw; // resets the context
        c.height = ph;
    }
    // the scale alone: frontend 1.61 also translates the context to a grown row's node-canvas y, which this canvas
    // does not use (PlayerWidget.draw paints from its top)
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    return size;
}
// ---- loupe -----------------------------------------------------------------------------------
// The loupe's page element, one for the page, shown for one owner at a time (a widget, or the
// viewer). It holds LOUPE x LOUPE CSS pixels, an even number of device pixels, each one source
// pixel: the pointer's source pixel is the first of its right half. It sits beside the pointer,
// above and to the right, flipped to stay inside the window, on whole device pixels so the page
// never resamples it.
class Loupe {
    constructor() {
        this.canvas = null;
        this.owner = null;
        this.watched = null; // the widget whose loupe is being watched (watch)
    }
    // `widget`'s source pixels around its picture's point (sx, sy), beside the page point (cx, cy).
    show(owner, widget, sx, sy, cx, cy) {
        if (!Number.isFinite(cx) || !Number.isFinite(cy))
            return;
        const r = window.devicePixelRatio || 1;
        const n = 2 * Math.round((LOUPE * r) / 2);
        const side = n / r;
        this.owner = owner;
        const c = (this.canvas ??= this.create());
        if (c.width !== n || c.height !== n) {
            c.width = c.height = n;
            c.style.width = c.style.height = `${side}px`;
        }
        let x = cx + LOUPE_GAP;
        let y = cy - LOUPE_GAP - side;
        if (x + side > window.innerWidth)
            x = cx - LOUPE_GAP - side;
        if (y < 0)
            y = cy + LOUPE_GAP;
        c.style.left = `${Math.round(x * r) / r}px`;
        c.style.top = `${Math.round(y * r) / r}px`;
        const ctx = c.getContext("2d");
        if (!ctx)
            return;
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.imageSmoothingEnabled = false;
        ctx.fillStyle = "#000";
        ctx.fillRect(0, 0, n, n);
        widget.drawLoupe(ctx, Math.floor(sx) - n / 2, Math.floor(sy) - n / 2, n, r);
        this.watch();
    }
    // A widget's loupe is hidden only by the widget (a move off the picture, a leave, a paint, the
    // node's removal), so one the widget stops hearing from would stay on the page: while a widget
    // shows it, each frame asks the widget whether the pointer left it without a leave
    // (PlayerWidget.stale) and, if so, gives the widget that leave. The viewer hides its own.
    watch() {
        const owner = this.owner;
        if (this.watched === owner || !owner?.stale)
            return;
        this.watched = owner;
        let latest = null;
        const seen = (e) => (latest = e);
        window.addEventListener("pointermove", seen, true);
        const check = () => {
            if (this.owner === owner && guard(() => owner.stale(latest))) {
                guard(() => owner.leave());
                this.hide(owner);
            }
            if (this.owner === owner)
                return requestAnimationFrame(check);
            window.removeEventListener("pointermove", seen, true);
            if (this.watched === owner)
                this.watched = null;
        };
        requestAnimationFrame(check);
    }
    hide(owner) {
        if (owner !== this.owner)
            return;
        this.canvas?.remove();
        this.canvas = null;
        this.owner = null;
    }
    create() {
        const c = document.createElement("canvas");
        Object.assign(c.style, {
            position: "fixed",
            zIndex: String(LAYER + 1),
            pointerEvents: "none",
            background: "#000",
            boxShadow: "0 0 0 1px rgba(255,255,255,.85), 0 4px 18px rgba(0,0,0,.6)",
        });
        document.body.append(c);
        return c;
    }
}
const loupe = new Loupe();
// ---- fullscreen viewer ---------------------------------------------------------------------
// The viewer: a page layer over the whole window, the picture on a canvas above a control bar. The
// canvas has one pixel per device pixel: its bitmap takes the device-pixel box a ResizeObserver
// reports (Chromium), the size the compositor shows it at, so it is never rescaled and 1:1 stays
// 1:1; else, or when that box disagrees with the pixel ratio by more than a pixel (a ratio emulated
// in DevTools reports CSS pixels there), its CSS size times the ratio, rounded. It plays the node's
// own <video> (no second decoder) and draws through the widget, so the Video Comparer's split (B
// fills, A from the left up to the pointer) and Load Video's crop look as in the node, at every
// zoom.
//
// It opens at fit, and stays at fit when the window changes size. The wheel zooms around the
// pointer from fit or 1:1, the smaller, up to MAX_ZOOM times 1:1 or fit, the larger (a clip smaller
// than the window: from 1:1), stopping at 1:1 on the way; a drag pans, a double-click toggles fit
// and 1:1. 1:1 is one source pixel per device pixel. At or above 1:1 the picture lies on whole
// device pixels and is drawn without smoothing, so at 1:1 the canvas holds the decoded pixels
// exactly; below, with high-quality smoothing. Keys: 1 = 1:1, 0 = fit, M = loupe, Space = play /
// pause, Left / Right = one frame back / forward (at the clip's frame rate), Esc = close. No key
// reaches the graph while it is open, and neither does a copy, cut or paste; the keys whose action
// the graph would have taken in the browser's place (Tab, the app's shortcuts: save, open, select
// all, ...) do nothing, while the browser keeps its zoom, reload and developer tools (browserKey).
// The bar holds the player's controls (play, the time, a seek bar that scrubs as the node's does,
// mute when there is sound), the frame while paused, the zoom, the loupe and the close button.
// Closing removes the layer and ends a scrub on its seek bar; the node plays on, or stays paused,
// as the viewer left it.
let viewer = null; // the open viewer: one at a time
function openViewer(widget) {
    viewer?.close();
    viewer = new Viewer(widget);
}
const ICONS = {
    play: '<path d="M4 2.5L13.5 8L4 13.5Z" fill="currentColor"/>',
    pause: '<path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z" fill="currentColor"/>',
    sound: '<path d="M2 6h3l4-3v10l-4-3H2z" fill="currentColor"/><path d="M11 5.5a3.5 3.5 0 0 1 0 5M12.5 3.5a6 6 0 0 1 0 9" fill="none" stroke="currentColor" stroke-width="1.3"/>',
    muted: '<path d="M2 6h3l4-3v10l-4-3H2z" fill="currentColor"/><path d="M11 6l4 4M15 6l-4 4" stroke="currentColor" stroke-width="1.3"/>',
    loupe: '<circle cx="6.5" cy="6.5" r="4.5" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M10 10L14 14" stroke="currentColor" stroke-width="1.8"/>',
    close: '<path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" stroke-width="1.8"/>',
};
// An element with inline style, appended to `parent`.
function element(tag, style, parent) {
    const e = document.createElement(tag);
    Object.assign(e.style, style);
    parent?.append(e);
    return e;
}
// The keys with a modifier (or Tab) that keep their browser action while the viewer is open: the
// zoom (Ctrl / Cmd with + - = 0), reload (R), the developer tools (Ctrl / Cmd with Alt) and Alt
// alone. Every other one is an app shortcut the graph would have taken (Ctrl / Cmd + S saves the
// workflow, not the page) or Tab, which would move the focus behind the viewer.
function browserKey(e) {
    if (e.key === "Tab")
        return false;
    if (!e.ctrlKey && !e.metaKey)
        return true;
    return e.altKey || ["+", "=", "-", "_", "0", "r", "R"].includes(e.key);
}
function setText(e, text) {
    if (e.textContent !== text)
        e.textContent = text;
}
function setIcon(button, name) {
    if (button.dataset.icon === name)
        return;
    button.dataset.icon = name;
    button.innerHTML = `<svg viewBox="0 0 16 16" width="16" height="16">${ICONS[name]}</svg>`;
}
class Viewer {
    constructor(widget) {
        this.widget = widget;
        this.player = widget.player;
        this.magnify = widget.magnify; // the loupe, at first as the node has it
        this.fit = true; // the view follows the window at fit
        this.scale = 1; // CSS pixels per source pixel
        this.x = 0; // the picture's top left in the canvas, CSS pixels
        this.y = 0;
        this.area = [0, 0]; // the canvas's CSS size
        this.size = [0, 0]; // the picture's size in source pixels, [0, 0] without a picture
        this.pointer = null; // while the pointer is over the canvas: { x, y } there, { cx, cy } on the page
        this.device = null; // the canvas's device-pixel box, when the browser reports it
        this.pan = null; // during a drag: the view and the pointer at the press
        this.scrub = null; // the seek bar's seek(x) of the last scrub this viewer started
        this.drawn = ""; // what the last frame drew; "" draws the next one
        this.build();
        this.listen();
        this.frame();
    }
    build() {
        this.root = element("div", {
            position: "fixed",
            inset: "0",
            zIndex: String(LAYER),
            display: "flex",
            flexDirection: "column",
            background: "#0c0c0c",
            userSelect: "none",
        }, document.body);
        // A modal dialog to the frontend: its change tracker takes undo and redo keys in a window listener added
        // before this one, so stopPropagation in key() cannot stop it, and it skips them while a modal is open
        // (frontend 1.59.15 src/scripts/changeTracker.ts:684, src/utils/modalUtil.ts isModalOpen).
        this.root.setAttribute("role", "dialog");
        this.root.setAttribute("aria-modal", "true");
        this.root.setAttribute("aria-label", "Video viewer");
        const stage = element("div", { position: "relative", flex: "1", minHeight: "0", overflow: "hidden" }, this.root);
        this.canvas = element("canvas", { position: "absolute", inset: "0", width: "100%", height: "100%", cursor: "grab", touchAction: "none" }, stage);
        const bar = element("div", {
            height: `${VIEWER_BAR_H}px`,
            flex: "none",
            display: "flex",
            alignItems: "center",
            gap: "10px",
            padding: "0 10px",
            background: "#181818",
            borderTop: "1px solid #2a2a2a",
            color: "#bbb",
            font: "12px sans-serif",
            whiteSpace: "nowrap",
        }, this.root);
        this.playButton = this.button(bar, "Play / pause (Space)", () => this.player.toggle());
        this.time = element("span", { fontVariantNumeric: "tabular-nums" }, bar);
        this.seekBar(bar);
        this.frameText = element("span", { fontVariantNumeric: "tabular-nums" }, bar);
        this.zoomText = element("span", { minWidth: "96px", textAlign: "right", fontVariantNumeric: "tabular-nums" }, bar);
        this.zoomText.title = "Wheel: zoom at the pointer · drag: pan · double-click or 1 / 0: 1:1 / fit · ← →: one frame";
        this.loupeButton = this.button(bar, "Loupe: the pixels at the pointer at 1:1 (M)", () => this.toggleLoupe(), "loupe");
        this.muteButton = this.button(bar, "Mute", () => this.player.toggleMute());
        this.button(bar, "Close (Esc)", () => this.close(), "close");
    }
    button(parent, title, action, icon) {
        const b = element("button", {
            width: "30px",
            height: "30px",
            flex: "none",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: "0",
            border: "none",
            borderRadius: "4px",
            background: "transparent",
            color: "#ddd",
            cursor: "pointer",
        }, parent);
        b.title = title;
        b.tabIndex = -1;
        if (icon)
            setIcon(b, icon);
        b.addEventListener("mousedown", (e) => e.preventDefault()); // keeps the focus off the button, so Space never presses it
        b.addEventListener("click", () => guard(action));
        return b;
    }
    // The seek bar: the node's colours; a press seeks and scrubs (Player.scrubWith), as the node's.
    seekBar(bar) {
        const track = element("div", { position: "relative", flex: "1", minWidth: "60px", height: "24px", cursor: "pointer" }, bar);
        element("div", { position: "absolute", left: "0", right: "0", top: "10px", height: "4px", background: "#333" }, track);
        this.fillBar = element("div", { position: "absolute", left: "0", top: "10px", height: "4px", background: "#4a90e2" }, track);
        this.knob = element("div", {
            position: "absolute",
            top: "7px",
            width: "10px",
            height: "10px",
            marginLeft: "-5px",
            borderRadius: "50%",
            background: "#e6e6e6",
        }, track);
        track.addEventListener("pointerdown", (e) => guard(() => {
            if (e.button !== 0)
                return;
            const seek = (x) => {
                const r = track.getBoundingClientRect();
                const [start, end] = this.player.bounds();
                this.player.seek(start + Math.min(Math.max((x - r.left) / r.width, 0), 1) * (end - start));
            };
            this.scrub = seek;
            this.player.scrubWith(seek);
            seek(e.clientX);
        }));
    }
    listen() {
        this.off = new AbortController();
        const on = (target, type, fn, options = {}) => target.addEventListener(type, (e) => guard(() => fn(e)), { ...options, signal: this.off.signal });
        const c = this.canvas;
        on(window, "keydown", (e) => this.key(e), { capture: true });
        for (const type of ["copy", "cut", "paste"]) {
            on(window, type, (e) => {
                e.stopPropagation(); // the graph's own handlers would paste nodes behind the viewer
                e.preventDefault();
            }, { capture: true });
        }
        on(window, "pointermove", (e) => this.player.drag(e, [e.clientX, e.clientY]));
        on(c, "pointerdown", (e) => this.press(e));
        on(c, "pointermove", (e) => this.move(e));
        on(c, "pointerup", () => this.release());
        on(c, "pointercancel", () => this.release());
        on(c, "pointerleave", () => {
            if (!this.pan)
                this.pointer = null;
        });
        on(c, "wheel", (e) => this.wheel(e), { passive: false });
        on(c, "dblclick", (e) => this.toggleZoom(this.at(e)));
        this.observer = new ResizeObserver(([entry]) => guard(() => {
            const box = entry?.devicePixelContentBoxSize?.[0];
            this.device = box ? [box.inlineSize, box.blockSize] : null;
            this.drawn = "";
        }));
        try {
            this.observer.observe(c, { box: "device-pixel-content-box" });
        }
        catch {
            this.observer = null; // a browser without the device-pixel box
        }
    }
    key(e) {
        e.stopPropagation(); // nothing reaches the graph while the viewer is open
        if (e.ctrlKey || e.metaKey || e.altKey || e.key === "Tab") {
            if (!browserKey(e))
                e.preventDefault();
            return;
        }
        const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
        const fps = this.widget.fps();
        const acts = {
            Escape: () => this.close(),
            " ": () => e.repeat || this.player.toggle(),
            ArrowLeft: () => this.player.stepFrame(-1, fps),
            ArrowRight: () => this.player.stepFrame(1, fps),
            1: () => this.zoomTo(this.one(), this.anchor()),
            0: () => (this.fit = true),
            m: () => this.toggleLoupe(),
        };
        const act = acts[key];
        if (!act)
            return;
        e.preventDefault();
        act();
    }
    // ---- view ------------------------------------------------------------------------------
    // CSS pixels per source pixel at 1:1 (one source pixel per device pixel).
    one() {
        return 1 / (window.devicePixelRatio || 1);
    }
    fitScale() {
        const [vw, vh] = this.area;
        const [fw, fh] = this.size;
        return Math.min(vw / fw, vh / fh);
    }
    // The pointer's point on the canvas, or the canvas's centre.
    anchor() {
        return this.pointer ? [this.pointer.x, this.pointer.y] : [this.area[0] / 2, this.area[1] / 2];
    }
    at(e) {
        const r = this.canvas.getBoundingClientRect();
        return [e.clientX - r.left, e.clientY - r.top];
    }
    // Zooms to `scale` around the canvas point [px, py] (it stays over the same source pixel).
    zoomTo(scale, [px, py]) {
        if (!this.size[0])
            return;
        const fit = this.fitScale();
        const s = Math.min(Math.max(scale, Math.min(fit, this.one())), Math.max(MAX_ZOOM * this.one(), fit));
        this.x = px - ((px - this.x) * s) / this.scale;
        this.y = py - ((py - this.y) * s) / this.scale;
        this.scale = s;
        this.fit = s === fit;
    }
    toggleZoom(point) {
        if (!this.fit && this.scale === this.one())
            this.fit = true;
        else
            this.zoomTo(this.one(), point);
    }
    // Places the picture: at fit centred; else a picture smaller than the canvas centred and a larger
    // one covering it; at or above 1:1 on whole device pixels.
    layout() {
        const [vw, vh] = this.area;
        const [fw, fh] = this.size;
        if (this.fit)
            this.scale = this.fitScale();
        const w = fw * this.scale;
        const h = fh * this.scale;
        this.x = w <= vw ? (vw - w) / 2 : Math.min(Math.max(this.x, vw - w), 0);
        this.y = h <= vh ? (vh - h) / 2 : Math.min(Math.max(this.y, vh - h), 0);
        if (this.scale < this.one())
            return;
        const r = window.devicePixelRatio || 1;
        this.x = Math.round(this.x * r) / r;
        this.y = Math.round(this.y * r) / r;
    }
    toggleLoupe() {
        this.magnify = !this.magnify;
    }
    // ---- pointer ---------------------------------------------------------------------------
    press(e) {
        if (e.button !== 0)
            return;
        this.canvas.setPointerCapture(e.pointerId);
        this.pan = { x: this.x, y: this.y, cx: e.clientX, cy: e.clientY };
        this.canvas.style.cursor = "grabbing";
    }
    move(e) {
        const [x, y] = this.at(e);
        this.pointer = { x, y, cx: e.clientX, cy: e.clientY };
        if (!this.pan || !(e.buttons & 1))
            return;
        this.x = this.pan.x + e.clientX - this.pan.cx;
        this.y = this.pan.y + e.clientY - this.pan.cy;
    }
    release() {
        this.pan = null;
        this.canvas.style.cursor = "grab";
    }
    // A step that crosses 1:1, or comes toward it to where the zoom would read 100%, stops at 1:1
    // exactly: the label says 1:1 only there, and only there is the picture drawn unresampled. A step
    // away from 1:1 is never held back, so a slow trackpad scroll leaves it.
    wheel(e) {
        e.preventDefault();
        const d = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
        const one = this.one();
        let s = this.scale * Math.exp(-d * 0.002);
        const toward = Math.abs(s - one) < Math.abs(this.scale - one);
        if ((this.scale - one) * (s - one) < 0 || (toward && Math.round((s / one) * 100) === 100))
            s = one;
        this.zoomTo(s, this.at(e));
    }
    // ---- drawing ---------------------------------------------------------------------------
    frame() {
        this.raf = requestAnimationFrame(() => this.frame());
        guard(() => this.render());
    }
    // Draws a frame when something changed: the view, the pointer, the clip's frame, or the widget
    // (its redraw clears `drawn`). It follows the node's output and range as the node's paint does.
    render() {
        const w = this.widget;
        const p = this.player;
        w.sync?.();
        p.update();
        const c = this.canvas;
        const r = window.devicePixelRatio || 1;
        const box = c.getBoundingClientRect();
        this.area = [box.width, box.height];
        const [pw, ph] = this.area.map((x, i) => {
            const d = this.device?.[i];
            return d && Math.abs(d - x * r) <= 1 ? d : Math.round(x * r);
        });
        if (pw === undefined || ph === undefined)
            return;
        if (c.width !== pw || c.height !== ph) {
            c.width = pw;
            c.height = ph;
        }
        const [fw, fh] = p.picture() ? w.frameSize() : [0, 0];
        this.size = fw && fh ? [fw, fh] : [0, 0];
        if (fw && fh)
            this.layout();
        this.bar(r);
        const v = p.clip();
        const q = this.pointer;
        const key = [
            pw,
            ph,
            r,
            ...this.size,
            this.scale,
            this.x,
            this.y,
            q?.x,
            q?.y,
            this.magnify,
            v?.currentTime,
            v?.readyState,
            p.tick,
        ].join();
        if (key === this.drawn)
            return;
        this.drawn = key;
        const ctx = c.getContext("2d");
        if (!ctx)
            return;
        ctx.setTransform(r, 0, 0, r, 0, 0);
        ctx.fillStyle = "#0c0c0c";
        ctx.fillRect(0, 0, ...this.area);
        if (!this.size[0]) {
            drawMessage(ctx, p.failed ? "not available" : p.url ? "loading…" : "nothing to show", [0, 0, ...this.area]);
            loupe.hide(this);
            return;
        }
        ctx.imageSmoothingEnabled = this.scale < this.one();
        ctx.imageSmoothingQuality = "high";
        const split = q ? Math.round(q.x * r) / r : null; // on a device pixel's edge: A and B never blend
        w.drawPicture(ctx, [this.x, this.y, fw * this.scale, fh * this.scale], [0, 0, ...this.area], split);
        this.magnifier();
    }
    // The bar: play / pause, the time over the range, the seek bar, the frame while paused, the zoom
    // (in % of 1:1, marked 1:1 only at exactly 1:1), the loupe's state, mute when the clip has sound.
    bar(r) {
        const p = this.player;
        const v = p.clip();
        const [start, end] = p.bounds();
        const d = end - start;
        const t = v ? Math.min(Math.max(p.time(v) - start, 0), d) : 0;
        setIcon(this.playButton, v && !v.paused ? "pause" : "play");
        setText(this.time, `${t.toFixed(2)} / ${d.toFixed(2)}`);
        const at = `${d > 0 ? (100 * t) / d : 0}%`;
        this.fillBar.style.width = at;
        this.knob.style.left = at;
        const f = v?.paused ? p.frame(this.widget.fps()) : null;
        setText(this.frameText, f ? `frame ${f[0] + 1} / ${f[1]}` : "");
        const zoom = Math.round(this.scale * r * 100);
        setText(this.zoomText, this.size[0] ? `${this.fit ? "fit · " : ""}${zoom}%${this.scale === this.one() ? " (1:1)" : ""}` : "");
        this.loupeButton.style.background = this.magnify ? "#4a90e2" : "transparent";
        this.muteButton.style.display = this.widget.controls?.().audio ? "" : "none";
        setIcon(this.muteButton, p.muted ? "muted" : "sound");
    }
    // The loupe at the pointer while it is on and the pointer is over the picture.
    magnifier() {
        const q = this.pointer;
        const sx = q ? (q.x - this.x) / this.scale : NaN;
        const sy = q ? (q.y - this.y) / this.scale : NaN;
        const [fw, fh] = this.size;
        if (!this.magnify || !q || !(sx >= 0 && sx < fw && sy >= 0 && sy < fh))
            return loupe.hide(this);
        loupe.show(this, this.widget, sx, sy, q.cx, q.cy);
    }
    close() {
        // a scrub on the viewer's seek bar ends with it, as a release would end it
        if (this.scrub && this.player.scrub === this.scrub) {
            this.player.scrub = null;
            this.player.proceed();
        }
        cancelAnimationFrame(this.raf);
        this.off.abort();
        this.observer?.disconnect();
        loupe.hide(this);
        this.root.remove();
        if (viewer === this)
            viewer = null;
        this.widget.redraw();
    }
}
// Wires a PlayerWidget into a node type: created with the node (at a minimum size for a new node;
// a loaded node keeps its saved size), clicks and drags routed from anywhere on the node, the
// clip stopped and released when the node is removed (its viewer closed, its loupe hidden).
// `make(node)` returns the widget.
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
        if (w && guard(() => w.player.click(pos, w.inBox(pos))))
            return true;
        return onMouseDown?.apply(this, [event, pos, ...rest]);
    };
    const onMouseMove = nodeType.prototype.onMouseMove;
    nodeType.prototype.onMouseMove = function (event, pos, ...rest) {
        const r = onMouseMove?.apply(this, [event, pos, ...rest]);
        const w = this.bcvPlayer;
        if (w)
            guard(() => w.move(event, pos));
        return r;
    };
    const onMouseLeave = nodeType.prototype.onMouseLeave;
    nodeType.prototype.onMouseLeave = function (...args) {
        const r = onMouseLeave?.apply(this, args);
        guard(() => this.bcvPlayer?.leave());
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
        guard(() => {
            const w = this.bcvPlayer;
            if (viewer && viewer.widget === w)
                viewer.close();
            loupe.hide(w);
            w?.player.unload();
        });
        return onRemoved?.apply(this, args);
    };
}
