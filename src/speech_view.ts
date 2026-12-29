import {
	drawMessage,
	fitText,
	isRecord,
	isViewFile,
	wrapText,
	type Player,
	type Rect,
	type ViewFile,
} from "./player.js";

// The speech view the pack's speech previews share (Speech Preview, Save Speech, Load Speech) and
// the Prompt Timeline's speech lane: the waveform of a speech file, each line as a band over its
// [start_s, end_s] in its speaker's colour with its speaker, language and text, the playhead, and
// playback through the pack's player (player.ts): play / pause, a click on a line plays that
// line once, a click elsewhere seeks.
//
// The payload is the one the speech nodes return (pipelines/speech_io.view_payload): {audio
// {filename, subfolder, type}, duration (s), sample_rate, lines [{line_id, speaker, lang, text,
// start_s, end_s}]}. The view draws into any rectangle over any time window [from, to], so the
// timeline draws it zoomed and scrolled under its blocks; `compact` gives each band one line of
// text over the waveform (a lane), else the texts wrap in rows above the waveform.
//
// The file is fetched once per URL (a few recent ones are kept for the other views of it; a URL is one
// file's: the previews' temp files are never named twice, libs/server.temp_file) and
// decoded by the browser into peaks: the lowest and highest sample of every 1 / PEAK_RATE s, the
// channels averaged; the waveform is drawn at the loudest peak's height (quiet speech stays
// visible). A FLAC file's Vorbis comments come with it (Load Speech reads its `bcv_speech` tag).

export const TAG = "bcv_speech"; // the speech file's tag that holds its lines (pipelines/speech_io.TAG)
const PEAK_RATE = 400; // peak pairs per second of audio
const KEEP_FILES = 8;
const DECODE_RATE = 44100; // the rate the browser decodes to for the peaks (any rate draws the same)
const HEAD_MIN = 24; // px of band for the speaker's name
const WRAP_MIN = 60; // px of band for the line's text
const SPEAKER_COLORS = ["#5b9bd5", "#e6a23c", "#6cc04a", "#d36ac2", "#e05d5d", "#4fc1c1", "#c9b43c", "#9b8ce0"];

// A line of a speech (libs/av_types.SpeechLine), the fields the view reads.
export type SpeechLine = { speaker: string; lang: string; text: string; start_s: number; end_s: number };

// What the view shows: a speech node's payload, or {lines, duration?} built by the caller.
export type SpeechPayload = { audio?: ViewFile; duration?: number; lines?: SpeechLine[] };

export function isSpeechLine(value: unknown): value is SpeechLine {
	return (
		isRecord(value) &&
		typeof value.speaker === "string" &&
		typeof value.lang === "string" &&
		typeof value.text === "string" &&
		typeof value.start_s === "number" &&
		typeof value.end_s === "number"
	);
}

// A speech node's payload, which comes from the server, so its shape is checked.
export function isSpeechPayload(value: unknown): value is SpeechPayload {
	return (
		isRecord(value) &&
		(value.audio === undefined || isViewFile(value.audio)) &&
		(value.duration === undefined || typeof value.duration === "number") &&
		(value.lines === undefined || (Array.isArray(value.lines) && value.lines.every(isSpeechLine)))
	);
}

// ---- the file --------------------------------------------------------------------------------

// A decoded speech file: peaks (min and max of each 1 / rate s), rate, gain (to full height), duration (s, as
// decoded), tags (lower-case Vorbis comment key -> value; empty for a file that is not FLAC).
export type AudioFile = {
	peaks: Float32Array;
	rate: number;
	gain: number;
	duration: number;
	tags: Map<string, string>;
};

const files = new Map<string, Promise<AudioFile>>(); // url -> the file, most recent last

// The file at `url` (AudioFile). Rejects when it cannot be fetched or decoded.
export function audioFile(url: string) {
	let file = files.get(url);
	if (file) files.delete(url); // most recent last
	else file = readFile(url);
	files.set(url, file);
	for (const oldest of files.keys()) {
		if (files.size <= KEEP_FILES) break;
		files.delete(oldest);
	}
	return file;
}

async function readFile(url: string): Promise<AudioFile> {
	const resp = await fetch(url);
	if (!resp.ok) throw new Error(`${resp.status} ${resp.statusText}`);
	const bytes = await resp.arrayBuffer();
	const tags = vorbisComments(bytes);
	// decodeAudioData takes the buffer over: hand it its own copy
	const audio = await new OfflineAudioContext(1, 1, DECODE_RATE).decodeAudioData(bytes.slice(0));
	return { ...peaksOf(audio), duration: audio.duration, tags };
}

function peaksOf(audio: AudioBuffer) {
	const channels = Array.from({ length: audio.numberOfChannels }, (_, c) => audio.getChannelData(c));
	const n = audio.length;
	const count = Math.max(1, Math.ceil((n * PEAK_RATE) / audio.sampleRate));
	const peaks = new Float32Array(count * 2);
	let loudest = 0;
	for (let b = 0, i = 0; b < count; b++) {
		const stop = Math.min(n, Math.round(((b + 1) * audio.sampleRate) / PEAK_RATE));
		let lo = 0;
		let hi = 0;
		for (; i < stop; i++) {
			let v = 0;
			for (const data of channels) v += data[i] ?? 0;
			v /= channels.length;
			if (v < lo) lo = v;
			else if (v > hi) hi = v;
		}
		peaks[2 * b] = lo;
		peaks[2 * b + 1] = hi;
		loudest = Math.max(loudest, -lo, hi);
	}
	return { peaks, rate: PEAK_RATE, gain: loudest > 0 ? 0.95 / loudest : 1 };
}

// The Vorbis comments of a FLAC file (its VORBIS_COMMENT metadata block; an ID3v2 tag before
// "fLaC" is skipped), lower-case key -> value. Empty for another format.
function vorbisComments(bytes: ArrayBuffer) {
	const tags = new Map<string, string>();
	const d = new DataView(bytes);
	const ascii = (at: number, n: number) =>
		at + n <= d.byteLength ? String.fromCharCode(...new Uint8Array(bytes, at, n)) : "";
	let p = 0;
	if (ascii(0, 3) === "ID3" && d.byteLength >= 10) {
		p =
			10 +
			(((d.getUint8(6) & 0x7f) << 21) |
				((d.getUint8(7) & 0x7f) << 14) |
				((d.getUint8(8) & 0x7f) << 7) |
				(d.getUint8(9) & 0x7f));
	}
	if (ascii(p, 4) !== "fLaC") return tags;
	p += 4;
	const utf8 = new TextDecoder();
	while (p + 4 <= d.byteLength) {
		const header = d.getUint8(p);
		const size = (d.getUint8(p + 1) << 16) | (d.getUint8(p + 2) << 8) | d.getUint8(p + 3);
		p += 4;
		if ((header & 0x7f) === 4 && p + size <= d.byteLength) {
			let q = p + 4 + d.getUint32(p, true); // past the vendor string
			const count = d.getUint32(q, true);
			q += 4;
			for (let i = 0; i < count && q + 4 <= p + size; i++) {
				const length = d.getUint32(q, true);
				const entry = utf8.decode(new Uint8Array(bytes, q + 4, Math.min(length, p + size - q - 4)));
				q += 4 + length;
				const eq = entry.indexOf("=");
				if (eq > 0) tags.set(entry.slice(0, eq).toLowerCase(), entry.slice(eq + 1));
			}
			break;
		}
		p += size;
		if (header & 0x80) break; // the last metadata block
	}
	return tags;
}

// ---- drawing helpers -------------------------------------------------------------------------

export function rgba(hex: string, alpha: number) {
	const n = parseInt(hex.slice(1), 16);
	return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
}

// ---- the view --------------------------------------------------------------------------------

// What SpeechView's constructor takes: `onPlayhead(t)`, called on every repaint the player asks for (every frame
// while it plays), with the playhead's time; `onChange()`, called when the file's waveform arrives or fails;
// `empty`, what it says without a speech.
type ViewOptions = { onPlayhead?: ((t: number) => void) | null; onChange?: (() => void) | null; empty?: string };

// What SpeechView.draw takes: [from, to] seconds (the whole speech by default); `hover`, a line drawn highlighted;
// `compact`, one line of text per band, over the waveform (a lane), else, when the box is tall enough, the texts
// above the waveform; `message`, false to leave the status text out (the timeline says it elsewhere).
type DrawOptions = { from?: number; to?: number; hover?: SpeechLine | null; compact?: boolean; message?: boolean };

export class SpeechView {
	declare player: Player;
	declare onChange: (() => void) | null;
	declare empty: string;
	declare url: string | null;
	declare payload: SpeechPayload | null;
	declare lines: SpeechLine[];
	declare rows: number[];
	declare rowCount: number;
	declare colors: Map<string, string>;
	declare file: AudioFile | null;
	declare failed: boolean;
	declare columns: { key: string; lo: Float32Array; hi: Float32Array } | null;

	// `player`: a Player (player.ts) the view plays through.
	constructor(
		player: Player,
		{ onPlayhead = null, onChange = null, empty = "run the workflow to hear the speech" }: ViewOptions = {},
	) {
		this.player = player;
		this.onChange = onChange;
		this.empty = empty;
		this.url = null;
		this.payload = null;
		this.lines = [];
		this.rows = []; // the row of each line: lines that overlap in time are stacked
		this.rowCount = 1;
		this.colors = new Map(); // speaker -> colour, in order of first appearance
		this.file = null; // the decoded file, once it arrives
		this.failed = false;
		this.columns = null; // the waveform's last drawn columns: {key, lo, hi}
		// a speech file has sound alone: its 0 x 0 video is no failure (Player.load)
		player.audioOnly = true;
		const dirty = player.dirty.bind(player);
		player.dirty = () => {
			dirty();
			onPlayhead?.(this.time());
		};
	}

	// Shows `payload` with the audio at `url`; null for nothing.
	set(url: string | null, payload: SpeechPayload | null) {
		if (url !== this.url) {
			this.url = url;
			this.file = null;
			this.failed = false;
			this.columns = null;
			this.player.load(url);
			if (url) {
				audioFile(url).then(
					(file) => this.arrived(url, file, false),
					(e: unknown) => {
						console.warn(`[BCVideoNodes] speech view: ${url}:`, e);
						this.arrived(url, null, true);
					},
				);
			}
		}
		if (payload === this.payload) return;
		this.payload = payload;
		this.lines = [...(payload?.lines ?? [])].sort((a, b) => a.start_s - b.start_s);
		this.layout();
	}

	arrived(url: string, file: AudioFile | null, failed: boolean) {
		if (url !== this.url) return;
		this.file = file;
		this.failed = failed;
		this.columns = null;
		this.onChange?.();
		this.player.dirty();
	}

	layout() {
		this.colors = new Map();
		for (const line of this.lines) {
			if (!this.colors.has(line.speaker))
				this.colors.set(line.speaker, SPEAKER_COLORS[this.colors.size % SPEAKER_COLORS.length] ?? "#5b9bd5");
		}
		const ends: number[] = [];
		this.rows = this.lines.map((line) => {
			let row = ends.findIndex((end) => end <= line.start_s + 1e-9);
			if (row < 0) row = ends.length;
			ends[row] = line.end_s;
			return row;
		});
		this.rowCount = Math.max(1, ends.length);
	}

	color(line: SpeechLine) {
		return this.colors.get(line.speaker) ?? SPEAKER_COLORS[0] ?? "#5b9bd5";
	}

	// The speech's length: the payload's, else the decoded file's.
	duration() {
		return this.payload?.duration ?? this.file?.duration ?? 0;
	}

	// The playhead's time, 0 before the audio has loaded.
	time() {
		const v = this.player.clip();
		return v ? this.player.time(v) : 0;
	}

	playing() {
		const v = this.player.clip();
		return !!v && !v.paused;
	}

	// The line at time t, or null (with overlapping lines: the first in speaking order).
	lineAt(t: number) {
		return this.lines.find((line) => t >= line.start_s && t < line.end_s) ?? null;
	}

	// The line the playhead is in while it plays, or null.
	activeLine() {
		return this.playing() ? this.lineAt(this.time()) : null;
	}

	playLine(line: SpeechLine) {
		this.player.playSpan(line.start_s, line.end_s);
	}

	// What the view says instead of a waveform, or "" when it has one.
	status() {
		if (!this.url) return this.empty;
		if (this.failed || this.player.failed) return "the browser cannot play this file";
		if (!this.file) return "loading…";
		return "";
	}

	// The height of the texts' rows above the waveform in a box `h` tall; 0 when they go over the waveform (`compact`,
	// or a box too short to split).
	textHeight(h: number, compact = false) {
		return !compact && h >= 90 ? Math.round(Math.min(h * 0.5, this.rowCount * 74)) : 0;
	}

	// The waveform's part of the box [x, y, w, h] as draw lays it out.
	waveRect([x, y, w, h]: Rect, compact = false): Rect {
		const textH = this.textHeight(h, compact);
		return textH ? [x, y + textH + 1, w, h - textH - 1] : [x, y, w, h];
	}

	// Draws the view into [x, y, w, h] (DrawOptions).
	draw(
		ctx: CanvasRenderingContext2D,
		[x, y, w, h]: Rect,
		{ from = 0, to = this.duration(), hover = null, compact = false, message = true }: DrawOptions = {},
	) {
		if (w <= 0 || h <= 0) return;
		ctx.save();
		ctx.beginPath();
		ctx.rect(x, y, w, h);
		ctx.clip();
		const span = to - from;
		const px = (t: number) => x + ((t - from) / span) * w;
		const active = this.activeLine();
		// the texts' rows: above the waveform, or over it
		const above = this.textHeight(h, compact);
		const split = above > 0;
		const textH = split ? above : h;
		const rowH = textH / this.rowCount;
		const shown = this.lines.map((line) => span > 0 && line.end_s > from && line.start_s < to);
		const band = (line: SpeechLine): [number, number] => [
			Math.max(x, px(line.start_s)),
			Math.min(x + w, px(line.end_s)),
		];
		const row = (i: number) => this.rows[i] ?? 0;

		// the bands: the line's row, and the waveform under it
		this.lines.forEach((line, i) => {
			if (!shown[i]) return;
			const [x0, x1] = band(line);
			const top = y + row(i) * rowH;
			const c = this.color(line);
			const width = Math.max(1, x1 - x0 - 1);
			ctx.fillStyle = rgba(c, line === active ? 0.42 : line === hover ? 0.32 : 0.2);
			ctx.fillRect(x0, top, width, rowH);
			if (split) ctx.fillRect(x0, y + textH, width, h - textH);
			ctx.fillStyle = c;
			ctx.fillRect(x0, top, width, 2);
		});
		if (split) {
			ctx.fillStyle = "rgba(255,255,255,.08)";
			ctx.fillRect(x, y + textH, w, 1);
		}

		this.drawWave(ctx, x, split ? y + textH + 1 : y, w, split ? h - textH - 1 : h, from, to);

		this.lines.forEach((line, i) => {
			if (!shown[i]) return;
			const [x0, x1] = band(line);
			this.drawText(ctx, line, x0 + 4, y + row(i) * rowH + 5, x1 - x0 - 8, rowH - 7, compact || !split);
		});

		// the playhead
		const t = this.time();
		if (this.player.clip() && span > 0 && t >= from && t <= to && (t > 0 || this.playing())) {
			ctx.fillStyle = "#fff";
			ctx.fillRect(Math.round(px(t)) - 1, y, 2, h);
		}

		const status = message ? this.status() : "";
		if (status) drawMessage(ctx, status, [x, y, w, h]);
		ctx.restore();
	}

	drawWave(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, from: number, to: number) {
		const file = this.file;
		const columns = Math.floor(w);
		if (!file || columns <= 0 || !(to > from)) return;
		const key = `${columns}|${from}|${to}`;
		if (this.columns?.key !== key) this.columns = { key, ...waveColumns(file, columns, from, to) };
		const { lo, hi } = this.columns;
		const mid = y + h / 2;
		const half = (h / 2 - 1) * file.gain;
		ctx.fillStyle = "rgba(210,210,210,.6)";
		for (let i = 0; i < columns; i++) {
			const top = mid - (hi[i] ?? 0) * half;
			ctx.fillRect(x + i, top, 1, Math.max(1, mid - (lo[i] ?? 0) * half - top));
		}
	}

	// A line's speaker and language, then its text: on one line over a dark backdrop (`over`, the
	// waveform behind it), else wrapped into the band's row. Too narrow a band shows less: the
	// text from WRAP_MIN px, the speaker from HEAD_MIN px.
	drawText(ctx: CanvasRenderingContext2D, line: SpeechLine, x: number, y: number, w: number, h: number, over: boolean) {
		if (w < HEAD_MIN || h < 10) return;
		const c = this.color(line);
		ctx.textAlign = "left";
		ctx.textBaseline = "top";
		const head = `${line.speaker}${line.lang ? ` · ${line.lang}` : ""}`;
		if (over) {
			ctx.font = "bold 10px sans-serif";
			const fitted = fitText(ctx, head, w);
			const headW = ctx.measureText(fitted).width;
			ctx.font = "10px sans-serif";
			const rest = w - headW - 6;
			const text = fitted === head && rest >= WRAP_MIN / 2 ? fitText(ctx, line.text, rest) : "";
			const textW = text ? ctx.measureText(text).width + 6 : 0;
			ctx.fillStyle = "rgba(17,17,17,.72)";
			ctx.fillRect(x - 2, y - 2, headW + textW + 4, 14);
			ctx.font = "bold 10px sans-serif";
			ctx.fillStyle = c;
			ctx.fillText(fitted, x, y);
			if (text) {
				ctx.font = "10px sans-serif";
				ctx.fillStyle = "#e8e8e8";
				ctx.fillText(text, x + headW + 6, y);
			}
			return;
		}
		ctx.font = "bold 11px sans-serif";
		ctx.fillStyle = c;
		ctx.fillText(fitText(ctx, head, w), x, y);
		const lineH = 14;
		const room = Math.floor((h - 15) / lineH);
		if (room < 1 || w < WRAP_MIN) return;
		ctx.font = "11px sans-serif";
		ctx.fillStyle = "#e8e8e8";
		const wrapped = wrapText(ctx, line.text, w);
		const shown = wrapped.slice(0, room);
		if (wrapped.length > room) shown[room - 1] = wrapped.slice(room - 1).join(" "); // cut with an ellipsis below
		shown.forEach((text, i) => ctx.fillText(fitText(ctx, text, w), x, y + 15 + i * lineH));
	}
}

// The waveform's columns over [from, to]: the lowest and highest peak each column covers.
function waveColumns(file: AudioFile, columns: number, from: number, to: number) {
	const { peaks, rate } = file;
	const count = peaks.length / 2;
	const lo = new Float32Array(columns);
	const hi = new Float32Array(columns);
	const step = (to - from) / columns;
	for (let i = 0; i < columns; i++) {
		const b0 = Math.floor((from + i * step) * rate);
		const b1 = Math.max(b0 + 1, Math.floor((from + (i + 1) * step) * rate));
		let l = 0;
		let h = 0;
		for (let b = Math.max(0, b0); b < Math.min(count, b1); b++) {
			const low = peaks[2 * b] ?? 0;
			const high = peaks[2 * b + 1] ?? 0;
			if (low < l) l = low;
			if (high > h) h = high;
		}
		lo[i] = l;
		hi[i] = h;
	}
	return { lo, hi };
}
