import { app } from "../../../scripts/app.js";
import { PlayerWidget, TOP_H, changeTracker, drawError, fitText, guard, installPlayer, isRecord, isViewFile, storedOutput, viewUrl, widget, } from "./player.js";
import { SpeechView, isSpeechLine, rgba } from "./speech_view.js";
// ZONOS3-Mini Speech Edit: the speech view (speech_view.ts) over the node, on the pack's player, where the edits are
// picked. Its last run's output (the "bcv_speech_edit" entry, pipelines' payload) holds the original speech, the
// output speech, one speech per take, each line's words timed in the original, and what each take did.
//
// On the original (A): each line's words as chips in a strip under the waveform. A click on a chip selects that word,
// a shift-click or a drag across chips extends the selection inside its line; a line without words takes a drag on
// the waveform inside it, a time span (a click there plays the line). When the press is let go a text box opens at
// the pointer, a page element of its own so both renderers show it: Enter writes the edit into the node's hidden
// `edits` widget (an empty box deletes the words; a span's box holds the line's whole new text), Escape or a click
// elsewhere drops it. The edits picked so far are drawn over the waveform with their new text: a click on one plays
// that range of the original once, its × removes it.
//
// After a run the edited regions are drawn in their own colour, with a badge where a fill reached its cap or ran far
// from its expected length; the top row's A / B switches the view between the original and the output. An edited line
// with more than one take has tabs under it: a click on tab k shows take k's speech, plays its edited range and
// writes k as that line's take in `edits` (the next run sends it out; the node keeps its takes, so nothing is
// generated again).
//
// `edits` holds {"version": 1, "lines": [...]}, one entry per line: {line_id, words: [[first, last, replacement]],
// heard, take} (word indexes into the run's words of the line, `heard` those words joined by spaces when they were
// picked, so a pick on another transcript is known), {line_id, spans: [[start, end]], text, take} (seconds from the
// line's start) or, for a line target_text edits, {line_id, take} (its take alone, written by its tabs); "" without
// any.
const UI_KEY = "bcv_speech_edit";
const EDITS = "edits";
const VERSION = 1;
const MAX_PER_LINE = 3; // the edit markers ZONOS3-Mini has (models/zonos3/text.EDIT_MARKERS)
const MIN_SPAN = 0.06; // s: a shorter drag on a line is a click (plays the line)
const NEAR_PX = 6; // a press this close to a chip picks it
const CHIP_H = 20;
const TAB_H = 18;
const MIN_VIEW_H = 40; // px the view keeps before the strips under it
const TAB_W = 16;
const BLUE = "#4a90e2";
const PENDING = "#e6a23c";
const EDITED = "#3fbf9f";
const RED = "#e05d5d";
const AMBER = "#e0b060";
const EMPTY = "run the workflow to see the speech and pick the words to edit";
// px target_text's box grows to at most on the node canvas, which gives a node's free height to its growing widgets
// (the text box), not to the player's fixed row: the rest is the view's
const TEXT_MAX_H = 80;
// ---- the payload and the edits, both read from outside, so checked ------------------------------
const isNumber = (v) => typeof v === "number" && Number.isFinite(v);
const isBool = (v) => typeof v === "boolean";
const isSpan = (v) => Array.isArray(v) && v.length === 2 && isNumber(v[0]) && isNumber(v[1]);
const isWord = (v) => isRecord(v) && typeof v.word === "string" && isNumber(v.start_s) && isNumber(v.end_s);
const isEditLine = (v) => isRecord(v) && typeof v.line_id === "number" && isSpeechLine(v);
const isWordPick = (v) => Array.isArray(v) && v.length === 3 && Number.isInteger(v[0]) && Number.isInteger(v[1]) && typeof v[2] === "string";
function listOf(v, item) {
    return Array.isArray(v) && v.every(item);
}
function isTakeResult(v) {
    return (isRecord(v) &&
        listOf(v.regions, isSpan) &&
        listOf(v.edited, isSpan) &&
        listOf(v.fill_seconds, isNumber) &&
        listOf(v.expected_seconds, isNumber) &&
        listOf(v.capped, isBool) &&
        listOf(v.off, isBool));
}
function isLineEdit(v) {
    return (isRecord(v) &&
        isNumber(v.line_id) &&
        isNumber(v.take) &&
        listOf(v.output_regions, isSpan) &&
        listOf(v.results, isTakeResult) &&
        v.results.length > 0);
}
function bad(what) {
    return new Error(`ZONOS3-Mini Speech Edit: the output's ${what} is not what the view reads`);
}
function speechOf(v, what) {
    if (!isRecord(v) || !isViewFile(v.audio) || !listOf(v.lines, isEditLine))
        throw bad(what);
    if (v.duration !== undefined && !isNumber(v.duration))
        throw bad(what);
    return { audio: v.audio, duration: v.duration, lines: v.lines };
}
function payloadOf(v) {
    if (!isRecord(v) || !Array.isArray(v.takes) || !isRecord(v.words) || !listOf(v.lines, isLineEdit))
        throw bad("entry");
    const words = new Map();
    for (const [key, list] of Object.entries(v.words)) {
        const id = Number(key);
        if (!Number.isInteger(id) || !listOf(list, isWord))
            throw bad(`words of line ${key}`);
        words.set(id, list);
    }
    const takes = v.takes.map((take, k) => speechOf(take, `take ${k + 1}`));
    return {
        original: speechOf(v.original, "original"),
        output: speechOf(v.output, "output"),
        takes,
        words,
        lines: v.lines,
    };
}
function entryOf(v) {
    if (!isRecord(v) || typeof v.line_id !== "number")
        return null;
    const take = typeof v.take === "number" ? v.take : 1;
    if (listOf(v.words, isWordPick) && typeof v.heard === "string") {
        return { line_id: v.line_id, words: v.words.map((p) => [p[0], p[1], p[2]]), heard: v.heard, take };
    }
    if (listOf(v.spans, isSpan) && typeof v.text === "string") {
        return { line_id: v.line_id, spans: v.spans.map((s) => [s[0], s[1]]), text: v.text, take };
    }
    if (v.words === undefined && v.spans === undefined && typeof v.take === "number")
        return { line_id: v.line_id, take };
    return null;
}
// The edits a value of the `edits` widget holds; an error (and none) for a value the view did not write.
function readEdits(value) {
    if (typeof value !== "string" || !value.trim())
        return { entries: [], error: "" };
    const refused = {
        entries: [],
        error: `edits holds a value the view does not read; clear it to pick again: ${value}`,
    };
    let doc;
    try {
        doc = JSON.parse(value);
    }
    catch {
        return refused;
    }
    if (!isRecord(doc) || doc.version !== VERSION || !Array.isArray(doc.lines))
        return refused;
    const entries = doc.lines.map(entryOf);
    return entries.every((e) => e !== null) ? { entries, error: "" } : refused;
}
function editsValue(entries) {
    const lines = [...entries]
        .sort((a, b) => a.line_id - b.line_id)
        .map((e) => "words" in e
        ? { line_id: e.line_id, words: e.words, heard: e.heard, take: e.take }
        : "spans" in e
            ? { line_id: e.line_id, spans: e.spans, text: e.text, take: e.take }
            : { line_id: e.line_id, take: e.take });
    return lines.length ? JSON.stringify({ version: VERSION, lines }) : "";
}
const heardOf = (words) => words.map((w) => w.word).join(" ");
const round3 = (x) => Math.round(x * 1000) / 1000;
const ordered = (a, b) => (a <= b ? [a, b] : [b, a]);
function badgeOf(result, i) {
    if (result.capped[i])
        return { text: "cap", color: RED };
    if (!result.off[i])
        return null;
    return { text: (result.fill_seconds[i] ?? 0) > (result.expected_seconds[i] ?? 0) ? "long" : "short", color: AMBER };
}
// ---- the text box ----------------------------------------------------------------------------
// Whether Shift was held at the last press anywhere on the page (the player hands a press on without its event).
let shiftHeld = false;
window.addEventListener("pointerdown", (e) => {
    shiftHeld = e.shiftKey;
}, true);
// The one text box on the page: a page element at (x, y) in client pixels, `value` selected in it. Enter calls
// `commit` with its text, Escape or leaving it calls `cancel`; either way it goes.
let textBox = null;
function closeBox() {
    const el = textBox;
    textBox = null;
    el?.remove();
}
function openBox(x, y, value, placeholder, commit, cancel) {
    closeBox();
    const el = document.createElement("input");
    el.type = "text";
    el.value = value;
    el.placeholder = placeholder;
    Object.assign(el.style, {
        position: "fixed",
        left: `${Math.max(4, Math.min(x, window.innerWidth - 324))}px`,
        top: `${Math.max(4, Math.min(y + 14, window.innerHeight - 34))}px`,
        width: "320px",
        zIndex: "10001",
        font: "12px sans-serif",
        padding: "4px 6px",
        color: "#eee",
        background: "#1e1e1e",
        border: `1px solid ${PENDING}`,
        borderRadius: "3px",
        outline: "none",
    });
    let done = false;
    const finish = (keep) => {
        if (done)
            return;
        done = true;
        const text = el.value;
        if (textBox === el)
            closeBox();
        guard(() => (keep ? commit(text) : cancel()));
    };
    // the keys stay in the box: none reaches the canvas's shortcuts
    el.addEventListener("keydown", (e) => {
        e.stopPropagation();
        if (e.key === "Enter")
            finish(true);
        else if (e.key === "Escape")
            finish(false);
    });
    el.addEventListener("keyup", (e) => e.stopPropagation());
    el.addEventListener("blur", () => finish(false));
    textBox = el;
    document.body.append(el);
    el.focus();
    el.select();
}
// ---- the widget ------------------------------------------------------------------------------
class EditWidget extends PlayerWidget {
    constructor(node) {
        super(node, "preview");
        this.view = new SpeechView(this.player, { empty: EMPTY, onChange: () => this.redraw() });
        this.seen = undefined; // the stored output the payload was read from
        this.edit = null;
        this.side = "original";
        this.pick = null;
        this.dragging = false; // a press on the chips or a line is held
        this.hoverX = null;
        this.error = ""; // what the last action could not do, drawn over the view until the next one
        this.audition = null; // a range to play once the file it is in has loaded
        this.scale = { x: 0, w: 1, d: 0 }; // the last paint's time axis: x of 0 s, the width, the duration
        this.editsSeen = undefined;
        this.parsed = { entries: [], error: "" };
    }
    // The edits the `edits` widget holds now.
    edits() {
        const value = widget(this.node, EDITS)?.value;
        if (value !== this.editsSeen) {
            this.editsSeen = value;
            this.parsed = readEdits(value);
        }
        return this.parsed;
    }
    shownSpeech() {
        const edit = this.edit;
        if (!edit)
            return null;
        if (this.side === "output")
            return edit.output;
        if (typeof this.side === "number")
            return edit.takes[this.side - 1] ?? edit.original;
        return edit.original;
    }
    // Follow the stored output (a new run, a tab switch, a history click) and what the view shows.
    sync() {
        const out = storedOutput(this.node);
        if (out !== this.seen) {
            this.seen = out;
            const entries = out?.[UI_KEY];
            const raw = Array.isArray(entries) ? entries[0] : undefined;
            this.edit = raw === undefined ? null : payloadOf(raw);
            this.pick = null;
            this.audition = null;
            if (typeof this.side === "number" && !this.edit?.takes[this.side - 1])
                this.side = "original";
        }
        const speech = this.shownSpeech();
        this.view.set(speech ? viewUrl(speech.audio) : null, speech);
        const a = this.audition;
        if (a && this.view.url === a.url && this.player.clip()) {
            this.audition = null;
            this.player.playSpan(a.start, a.end);
        }
    }
    controls() {
        return { audio: !!this.view.url };
    }
    hover(x) {
        this.hoverX = x;
        this.redraw();
    }
    time(px) {
        const { x, w, d } = this.scale;
        return Math.min(Math.max(((px - x) / w) * d, 0), d);
    }
    px(t) {
        const { x, w, d } = this.scale;
        return x + (t / d) * w;
    }
    // The take a line's output takes: its entry's in `edits`, else the run's.
    chosenTake(line) {
        return this.edits().entries.find((e) => e.line_id === line.line_id)?.take ?? line.take;
    }
    // The edited regions on what the view shows, each with its badge.
    regions() {
        const out = [];
        for (const line of this.edit?.lines ?? []) {
            const take = typeof this.side === "number" ? this.side : this.side === "output" ? line.take : this.chosenTake(line);
            const result = line.results[take - 1] ?? line.results[0];
            if (!result)
                continue;
            const spans = this.side === "output" ? line.output_regions : typeof this.side === "number" ? result.edited : result.regions;
            spans.forEach((span, i) => out.push({ span, badge: badgeOf(result, i) }));
        }
        return out;
    }
    // The edits in `edits` placed on the original, and how many cannot be placed (their words are not the run's).
    marks(entries) {
        const marks = [];
        let stale = 0;
        for (const entry of entries) {
            const line = this.edit?.original.lines.find((l) => l.line_id === entry.line_id);
            if (!line) {
                stale++;
                continue;
            }
            if ("words" in entry) {
                const words = this.edit?.words.get(entry.line_id);
                if (!words || heardOf(words) !== entry.heard) {
                    stale += entry.words.length;
                    continue;
                }
                entry.words.forEach(([first, last, replacement], i) => {
                    const a = words[first];
                    const b = words[last];
                    if (!a || !b) {
                        stale++;
                        return;
                    }
                    marks.push({
                        span: [a.start_s, b.end_s],
                        label: replacement ? `→ ${replacement}` : "delete",
                        remove: () => this.removeAt(entry.line_id, i),
                    });
                });
            }
            else if ("spans" in entry) {
                entry.spans.forEach(([start, end], i) => marks.push({
                    span: [line.start_s + start, line.start_s + end],
                    label: i === 0 ? `→ ${entry.text}` : "→",
                    remove: () => this.removeAt(entry.line_id, i),
                }));
            }
        }
        return { marks, stale };
    }
    paint(ctx, area) {
        const [bx, by, bw, bh] = area;
        const edit = this.edit;
        const original = this.side === "original";
        // the strips under the view, as far as a node this short leaves the view MIN_VIEW_H: the tabs go first
        const chipsH = original && edit?.words.size && bh - CHIP_H >= MIN_VIEW_H ? CHIP_H : 0;
        const tabsH = edit?.lines.some((l) => l.results.length > 1) && bh - chipsH - TAB_H >= MIN_VIEW_H ? TAB_H : 0;
        const viewBox = [bx, by, bw, bh - chipsH - tabsH];
        const d = this.view.duration();
        this.scale = { x: bx, w: bw, d };
        const hover = this.hoverX != null && d > 0 ? this.view.lineAt(this.time(this.hoverX)) : null;
        this.view.draw(ctx, viewBox, { hover });
        const { entries, error } = this.edits();
        const shown = this.shownSpeech();
        if (edit && shown && this.player.clip() && d > 0) {
            const wave = this.view.waveRect(viewBox);
            const { marks, stale } = original ? this.marks(entries) : { marks: [], stale: 0 };
            this.drawSwitch(ctx, bx, by, bw, marks.length, stale);
            this.drawRegions(ctx, wave);
            if (original) {
                this.drawMarks(ctx, wave, marks);
                this.drawPick(ctx, wave);
            }
            if (tabsH)
                this.drawTabs(ctx, shown, by + viewBox[3] + chipsH, edit);
            if (chipsH)
                this.drawChips(ctx, [bx, by + viewBox[3], bw, chipsH], edit, marks);
            this.lineHits(shown, viewBox, original);
        }
        if (this.player.clip() && d > 0) {
            this.player.hits.push({ x: bx, y: by, w: bw, h: bh, seek: (x) => this.player.seek(this.time(x)) });
        }
        if (this.error || error)
            drawError(ctx, this.error || error, viewBox);
    }
    // A / B (and the take shown) at the right of the top row, and what is picked left of them.
    drawSwitch(ctx, bx, by, bw, picked, stale) {
        const cy = by - TOP_H / 2;
        let right = bx + bw - 2;
        ctx.save();
        ctx.font = "10px sans-serif";
        ctx.textBaseline = "middle";
        ctx.textAlign = "center";
        const buttons = [];
        if (this.edit?.lines.length) {
            if (typeof this.side === "number")
                buttons.push({ label: `take ${this.side}`, side: this.side });
            buttons.push({ label: "A original", side: "original" }, { label: "B edited", side: "output" });
        }
        for (const button of buttons.reverse()) {
            const w = ctx.measureText(button.label).width + 12;
            right -= w;
            const on = button.side === this.side;
            ctx.fillStyle = on ? BLUE : "#333";
            ctx.fillRect(right, cy - 8, w - 2, 16);
            ctx.fillStyle = on ? "#fff" : "#bbb";
            ctx.fillText(button.label, right + (w - 2) / 2, cy);
            this.player.hits.push({ x: right, y: cy - 9, w: w - 2, h: 18, action: () => this.show(button.side) });
        }
        const note = [picked ? `${picked} picked` : "", stale ? `${stale} not on this transcript` : ""]
            .filter(Boolean)
            .join(" · ");
        if (note) {
            ctx.textAlign = "right";
            ctx.fillStyle = AMBER;
            ctx.fillText(fitText(ctx, note, Math.max(0, right - 6 - 150)), right - 6, cy);
        }
        ctx.restore();
    }
    show(side) {
        this.side = side;
        this.audition = null;
        this.pick = null;
        this.error = "";
        this.redraw();
    }
    drawRegions(ctx, [, wy, , wh]) {
        ctx.save();
        ctx.font = "bold 9px sans-serif";
        ctx.textBaseline = "top";
        ctx.textAlign = "left";
        for (const { span, badge } of this.regions()) {
            const x0 = this.px(span[0]);
            const w = Math.max(2, this.px(span[1]) - x0);
            ctx.fillStyle = rgba(EDITED, 0.28);
            ctx.fillRect(x0, wy, w, wh);
            ctx.fillStyle = EDITED;
            ctx.fillRect(x0, wy + wh - 3, w, 3);
            if (!badge)
                continue;
            const tw = ctx.measureText(badge.text).width + 6;
            ctx.fillStyle = badge.color;
            ctx.fillRect(x0 + w - tw, wy + 2, tw, 12);
            ctx.fillStyle = "#111";
            ctx.fillText(badge.text, x0 + w - tw + 3, wy + 4);
        }
        ctx.restore();
    }
    // The edits picked so far: over their range, their new text on a label whose click plays the range of the
    // original and whose × removes it.
    drawMarks(ctx, [wx, wy, ww, wh], marks) {
        ctx.save();
        ctx.font = "10px sans-serif";
        ctx.textBaseline = "middle";
        ctx.textAlign = "left";
        for (const { span, label, remove } of marks) {
            const x0 = this.px(span[0]);
            const w = Math.max(2, this.px(span[1]) - x0);
            ctx.fillStyle = rgba(PENDING, 0.22);
            ctx.fillRect(x0, wy, w, wh);
            ctx.strokeStyle = PENDING;
            ctx.lineWidth = 1;
            ctx.strokeRect(x0 + 0.5, wy + 0.5, w - 1, wh - 1);
            const room = Math.max(0, Math.min(240, wx + ww - x0 - 18));
            const text = fitText(ctx, label, room);
            const lw = ctx.measureText(text).width + 8;
            const ly = wy + wh - 16;
            ctx.fillStyle = "rgba(17,17,17,.85)";
            ctx.fillRect(x0, ly, lw + 14, 14);
            ctx.fillStyle = PENDING;
            ctx.fillText(text, x0 + 4, ly + 7);
            ctx.fillStyle = "#ddd";
            ctx.fillText("×", x0 + lw + 3, ly + 7);
            this.player.hits.push({ x: x0 + lw, y: ly, w: 14, h: 14, action: remove });
            this.player.hits.push({ x: x0, y: ly, w: lw, h: 14, action: () => this.player.playSpan(span[0], span[1]) });
        }
        ctx.restore();
    }
    pickSpan() {
        const pick = this.pick;
        if (!pick)
            return null;
        if (pick.kind === "span")
            return ordered(pick.start, pick.end);
        const words = this.edit?.words.get(pick.line.line_id);
        const a = words?.[pick.first];
        const b = words?.[pick.last];
        return a && b ? [a.start_s, b.end_s] : null;
    }
    drawPick(ctx, [, wy, , wh]) {
        const span = this.pickSpan();
        if (!span)
            return;
        const x0 = this.px(span[0]);
        ctx.fillStyle = rgba(BLUE, 0.3);
        ctx.fillRect(x0, wy, Math.max(2, this.px(span[1]) - x0), wh);
    }
    // Each line's words as chips at their times; the strip takes a press (a word) and a drag (more words).
    drawChips(ctx, [cx, cy, cw, ch], edit, marks) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(cx, cy, cw, ch);
        ctx.clip();
        ctx.font = "10px sans-serif";
        ctx.textBaseline = "middle";
        ctx.textAlign = "left";
        const pick = this.pick?.kind === "words" ? this.pick : null;
        for (const [id, words] of edit.words) {
            words.forEach((word, i) => {
                const x0 = this.px(word.start_s);
                const w = Math.max(2, this.px(word.end_s) - x0 - 1);
                const picked = pick && pick.line.line_id === id && i >= pick.first && i <= pick.last;
                const marked = marks.some((m) => word.start_s >= m.span[0] - 1e-6 && word.end_s <= m.span[1] + 1e-6);
                ctx.fillStyle = picked ? BLUE : marked ? rgba(PENDING, 0.55) : "rgba(255,255,255,.1)";
                ctx.fillRect(x0, cy + 2, w, ch - 4);
                const text = fitText(ctx, word.word, w - 4);
                if (!text)
                    return;
                ctx.fillStyle = picked ? "#fff" : "#ddd";
                ctx.fillText(text, x0 + 2, cy + ch / 2);
            });
        }
        ctx.restore();
        this.player.hits.push({ x: cx, y: cy, w: cw, h: ch, seek: (x) => this.dragWords(x) });
    }
    // The takes of each line that has more than one, under the line on what the view shows; a click on tab k shows
    // take k, plays its edited range and makes it the line's take.
    drawTabs(ctx, shown, ty, edit) {
        ctx.save();
        ctx.font = "bold 10px sans-serif";
        ctx.textBaseline = "middle";
        ctx.textAlign = "center";
        for (const line of edit.lines) {
            if (line.results.length < 2)
                continue;
            const band = shown.lines.find((l) => l.line_id === line.line_id);
            if (!band)
                continue;
            const chosen = this.chosenTake(line);
            line.results.forEach((result, i) => {
                const k = i + 1;
                const x = this.px(band.start_s) + i * (TAB_W + 2);
                ctx.fillStyle = k === chosen ? BLUE : "#333";
                ctx.fillRect(x, ty + 1, TAB_W, TAB_H - 2);
                if (k === this.side) {
                    ctx.strokeStyle = "#fff";
                    ctx.strokeRect(x + 0.5, ty + 1.5, TAB_W - 1, TAB_H - 3);
                }
                const flagged = result.capped.some(Boolean) ? RED : result.off.some(Boolean) ? AMBER : "";
                if (flagged) {
                    ctx.fillStyle = flagged;
                    ctx.fillRect(x + TAB_W - 4, ty + 1, 4, 4);
                }
                ctx.fillStyle = "#fff";
                ctx.fillText(String(k), x + TAB_W / 2, ty + TAB_H / 2);
                this.player.hits.push({ x, y: ty, w: TAB_W, h: TAB_H, action: () => this.chooseTake(line, k) });
            });
        }
        ctx.restore();
    }
    // A press on a line: on the original, a line without words takes a time span; elsewhere a click plays the line.
    lineHits(shown, [bx, by, bw, bh], original) {
        const d = this.scale.d;
        for (const line of shown.lines) {
            const x0 = bx + (line.start_s / d) * bw;
            const hit = { x: x0, y: by, w: ((line.end_s - line.start_s) / d) * bw, h: bh };
            if (original && !this.edit?.words.has(line.line_id))
                this.player.hits.push({ ...hit, seek: (x) => this.dragSpan(x, line) });
            else
                this.player.hits.push({ ...hit, action: () => this.view.playLine(line) });
        }
    }
    // The word of `line` (any line with words, for a press) nearest `x`: [the line, its index], or null when none is
    // within NEAR_PX of a press.
    wordAt(x, line) {
        let best = null;
        let bestGap = Infinity;
        for (const candidate of this.edit?.original.lines ?? []) {
            if (line && candidate !== line)
                continue;
            const words = this.edit?.words.get(candidate.line_id) ?? [];
            for (let i = 0; i < words.length; i++) {
                const word = words[i];
                if (!word)
                    continue;
                const x0 = this.px(word.start_s);
                const x1 = this.px(word.end_s);
                const gap = Math.max(x0 - x, x - x1, 0);
                if (gap < bestGap) {
                    bestGap = gap;
                    best = [candidate, i];
                }
            }
        }
        return line || bestGap <= NEAR_PX ? best : null;
    }
    // The press began a pick: the release opens the text box.
    pressed() {
        this.dragging = true;
        this.error = "";
        window.addEventListener("pointerup", (e) => guard(() => this.released(e)), { once: true, capture: true });
    }
    dragWords(x) {
        const pick = this.pick;
        if (!this.dragging) {
            this.pressed();
            const hit = this.wordAt(x, null);
            if (!hit)
                this.pick = null;
            else if (shiftHeld && pick?.kind === "words" && pick.line === hit[0])
                this.pick = { ...pick, first: Math.min(pick.anchor, hit[1]), last: Math.max(pick.anchor, hit[1]) };
            else
                this.pick = { kind: "words", line: hit[0], anchor: hit[1], first: hit[1], last: hit[1] };
        }
        else if (pick?.kind === "words") {
            const hit = this.wordAt(x, pick.line);
            if (hit)
                this.pick = { ...pick, first: Math.min(pick.anchor, hit[1]), last: Math.max(pick.anchor, hit[1]) };
        }
        this.redraw();
    }
    dragSpan(x, line) {
        const t = Math.min(Math.max(this.time(x), line.start_s), line.end_s);
        const pick = this.pick;
        if (!this.dragging) {
            this.pressed();
            this.pick = { kind: "span", line, anchor: t, start: t, end: t };
        }
        else if (pick?.kind === "span") {
            this.pick = { ...pick, start: Math.min(pick.anchor, t), end: Math.max(pick.anchor, t) };
        }
        this.redraw();
    }
    released(e) {
        this.dragging = false;
        const pick = this.pick;
        if (!pick)
            return;
        if (pick.kind === "span" && Math.abs(pick.end - pick.start) < MIN_SPAN) {
            this.pick = null;
            this.view.playLine(pick.line);
            return;
        }
        // after the canvas's own release, which may take the focus
        requestAnimationFrame(() => guard(() => this.ask(pick, e.clientX, e.clientY)));
    }
    // The text box for `pick`, filled with what the pick replaces (or its edit so far).
    ask(pick, x, y) {
        if (this.pick !== pick)
            return;
        const entry = this.edits().entries.find((en) => en.line_id === pick.line.line_id);
        let value;
        if (pick.kind === "words") {
            const { first, last } = pick;
            const words = this.edit?.words.get(pick.line.line_id) ?? [];
            const same = entry && "words" in entry ? entry.words.find((p) => p[0] === first && p[1] === last) : undefined;
            value = same ? same[2] : heardOf(words.slice(first, last + 1));
        }
        else
            value = entry && "spans" in entry ? entry.text : pick.line.text;
        const placeholder = pick.kind === "words" ? "the new words (empty: delete them)" : "the whole new text of the line";
        openBox(x, y, value, placeholder, (text) => this.commit(pick, text), () => {
            if (this.pick === pick)
                this.pick = null;
            this.redraw();
        });
    }
    commit(pick, text) {
        this.pick = null;
        const { entries, error } = this.edits();
        if (error) {
            this.refuse(error);
            return;
        }
        const id = pick.line.line_id;
        const entry = entries.find((e) => e.line_id === id);
        const rest = entries.filter((e) => e !== entry);
        const take = entry?.take ?? 1;
        const tooMany = `ZONOS3-Mini edits at most ${MAX_PER_LINE} places in a line: remove one first.`;
        if (pick.kind === "words") {
            const { first, last } = pick;
            const heard = heardOf(this.edit?.words.get(id) ?? []);
            const kept = entry && "words" in entry && entry.heard === heard ? entry.words : [];
            const words = kept.filter((p) => p[1] < first || p[0] > last);
            words.push([first, last, text.trim()]);
            words.sort((a, b) => a[0] - b[0]);
            if (words.length > MAX_PER_LINE)
                this.refuse(tooMany);
            else
                this.write([...rest, { line_id: id, words, heard, take }]);
            return;
        }
        const line = text.trim();
        if (!line) {
            this.refuse("A time span needs the line's whole new text: type the line as it should be said.");
            return;
        }
        const [a, b] = ordered(pick.start, pick.end);
        const start = round3(a - pick.line.start_s);
        const end = round3(b - pick.line.start_s);
        const kept = entry && "spans" in entry ? entry.spans : [];
        const spans = kept.filter((s) => s[1] <= start || s[0] >= end);
        spans.push([start, end]);
        spans.sort((x, y) => x[0] - y[0]);
        if (spans.length > MAX_PER_LINE)
            this.refuse(tooMany);
        else
            this.write([...rest, { line_id: id, spans, text: line, take }]);
    }
    refuse(message) {
        this.error = message;
        this.redraw();
    }
    // The `index`-th pick (words or span) of line `id` removed from `edits`; its entry too when it was the last.
    removeAt(id, index) {
        const entries = [];
        for (const e of this.edits().entries) {
            if (e.line_id !== id)
                entries.push(e);
            else if ("words" in e) {
                const words = e.words.filter((_, i) => i !== index);
                if (words.length)
                    entries.push({ ...e, words });
            }
            else if ("spans" in e) {
                const spans = e.spans.filter((_, i) => i !== index);
                if (spans.length)
                    entries.push({ ...e, spans });
            }
            else
                entries.push(e);
        }
        this.write(entries);
    }
    chooseTake(line, k) {
        const result = line.results[k - 1];
        const speech = this.edit?.takes[k - 1];
        if (!result || !speech)
            return;
        const entries = this.edits().entries;
        const entry = entries.find((e) => e.line_id === line.line_id);
        this.error = "";
        // a line edited without an entry is target_text's: its take goes in an entry of its own
        if (!entry)
            this.write([...entries, { line_id: line.line_id, take: k }]);
        else if (entry.take !== k)
            this.write(entries.map((e) => (e === entry ? { ...e, take: k } : e)));
        this.side = k;
        this.pick = null;
        if (result.edited.length) {
            const start = Math.min(...result.edited.map((s) => s[0]));
            const end = Math.max(...result.edited.map((s) => s[1]));
            this.audition = { url: viewUrl(speech.audio), start, end };
        }
        this.redraw();
    }
    // `entries` written into the `edits` widget as a change the undo history takes, as a widget's own edit is.
    write(entries) {
        const self = this.live();
        const target = self ? widget(self.node, EDITS) : undefined;
        if (!target)
            throw new Error("ZONOS3-Mini Speech Edit: the node has no edits widget");
        const value = editsValue(entries);
        if (target.value !== value) {
            target.value = value;
            self?.node.setDirtyCanvas(true, true);
            changeTracker()?.captureCanvasState();
        }
        this.redraw();
    }
}
app.registerExtension({
    name: "BCVideoNodes.Zonos3SpeechEdit",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "BCVZonos3SpeechEdit")
            return;
        // the text box goes with the node
        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function (...args) {
            closeBox();
            return onRemoved?.apply(this, args);
        };
        installPlayer(nodeType, (node) => {
            // the view writes `edits`: the widget is not shown (it stays in the workflow and the prompt)
            const edits = widget(node, EDITS);
            if (edits)
                edits.hidden = true;
            const text = widget(node, "target_text");
            if (text) {
                const options = text.options;
                options.getMaxHeight = () => TEXT_MAX_H;
            }
            return new EditWidget(node);
        }, 
        // its widgets take the node's top: the size leaves the view about 200 px under them
        [520, 700]);
    },
});
