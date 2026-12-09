import { api } from "../../../scripts/api.js";
import { guard, isRecord } from "./player.js";

// The image gallery the Prompt Timeline's keyframe lane picks its images in: the image files of
// ComfyUI's output or input folder (IMAGES_ROUTE, nodes/prompt_timeline.py: recursive, newest first,
// the newest 1000), each as its thumbnail (THUMB_ROUTE: made on the server at THUMB_SIZE pixels, so
// a pod's gallery never sends full-size files), a filter on the name, the folder switch and a
// selection kept in the order the images were clicked (the number on a tile). A click picks or
// unpicks a tile (one only when the gallery picks one), a double click picks it and confirms. A
// panel over the page, not inside the node: a grid in the node's box is too small at most graph
// zooms. Escape, a click beside the panel, × or Cancel close it. The folder and the filter last for
// the session.

const IMAGES_ROUTE = "/bcvideonodes/images";
const THUMB_ROUTE = "/bcvideonodes/images/thumb";
export const THUMB_SIZE = 256;

// The folders the gallery lists.
type Folder = "output" | "input";

// An image of the route's answer: its annotated name and its modification time (s).
type Image = { name: string; mtime: number };

// The route's answer (nodes/prompt_timeline.py): the images, and when there are more than it sends, their total.
// It comes from the server, so its shape is checked (isListing).
type Listing = { images: Image[]; capped?: boolean; total?: number };

function isListing(value: unknown): value is Listing {
	return (
		isRecord(value) &&
		Array.isArray(value.images) &&
		value.images.every((i) => isRecord(i) && typeof i.name === "string" && typeof i.mtime === "number") &&
		(value.capped === undefined || typeof value.capped === "boolean") &&
		(value.total === undefined || typeof value.total === "number")
	);
}

// The URL of the thumbnail of the image `name` (an annotated name: "a.png", "t2i/b.png [output]").
export function thumbUrl(name: string, size = THUMB_SIZE) {
	return api.apiURL(`${THUMB_ROUTE}?${new URLSearchParams({ name, size: String(size) })}`);
}

// A name as the gallery shows it: its path in its folder, without the annotation.
export function shownName(name: string) {
	return name.replace(/ \[(output|input|temp)\]$/, "");
}

const STYLE = `
.bcv-gallery-back { position:fixed; inset:0; z-index:10000; background:rgba(0,0,0,.55); display:flex;
  align-items:center; justify-content:center; font:12px sans-serif; color:var(--input-text,#ddd); }
.bcv-gallery { display:flex; flex-direction:column; gap:8px; width:min(940px,94vw); height:min(680px,88vh);
  box-sizing:border-box; padding:12px; border-radius:8px; background:var(--comfy-menu-bg,#202020);
  border:1px solid var(--border-color,#4e4e4e); box-shadow:0 10px 40px rgba(0,0,0,.6); }
.bcv-gallery-row { display:flex; align-items:center; gap:6px; flex:0 0 auto; min-width:0; }
.bcv-gallery-title { font-weight:bold; font-size:13px; margin-right:6px; white-space:nowrap; }
.bcv-gallery button { font:12px sans-serif; padding:3px 10px; border-radius:4px; cursor:pointer; white-space:nowrap;
  border:1px solid var(--border-color,#4e4e4e); background:var(--comfy-input-bg,#222); color:var(--input-text,#ddd); }
.bcv-gallery button:hover:not(:disabled) { filter:brightness(1.35); }
.bcv-gallery button:disabled { opacity:.4; cursor:default; }
.bcv-gallery button.on { border-color:#4a90e2; color:#fff; }
.bcv-gallery button.main { border-color:#4a90e2; background:#2d5a8f; color:#fff; }
.bcv-gallery input.bcv-gallery-filter { flex:1 1 auto; min-width:60px; font:12px sans-serif; padding:4px 8px; border-radius:4px;
  border:1px solid var(--border-color,#4e4e4e); background:var(--comfy-input-bg,#222); color:var(--input-text,#ddd); }
.bcv-gallery-note { color:var(--descrip-text,#999); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; min-width:0; }
.bcv-gallery-note.error { color:var(--error-text,#ff6b6b); }
.bcv-gallery-grid { flex:1 1 auto; overflow-y:auto; display:grid; grid-template-columns:repeat(auto-fill,minmax(132px,1fr));
  gap:8px; align-content:start; padding:2px; }
.bcv-gallery-tile { position:relative; display:flex; flex-direction:column; gap:3px; padding:4px; border-radius:6px; cursor:pointer;
  border:2px solid transparent; background:#151515; user-select:none; }
.bcv-gallery-tile:hover { border-color:#555; }
.bcv-gallery-tile.on { border-color:#4a90e2; background:#1d2a3a; }
.bcv-gallery-tile img { width:100%; aspect-ratio:1; object-fit:contain; background:#0d0d0d; border-radius:3px; display:block; }
.bcv-gallery-tile span { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:var(--descrip-text,#bbb); font-size:11px; }
.bcv-gallery-badge { position:absolute; top:6px; left:6px; min-width:18px; height:18px; line-height:18px; padding:0 4px; box-sizing:border-box;
  border-radius:9px; background:#4a90e2; color:#fff; font-weight:bold; font-size:11px; text-align:center; }
.bcv-gallery-foot { justify-content:flex-end; }
.bcv-gallery-foot .bcv-gallery-note { margin-right:auto; }
`;

function addStyle() {
	if (document.getElementById("bcv-gallery-style")) return;
	const style = document.createElement("style");
	style.id = "bcv-gallery-style";
	style.textContent = STYLE;
	document.head.appendChild(style);
}

function element<K extends keyof HTMLElementTagNameMap>(
	tag: K,
	className = "",
	props: Partial<HTMLElementTagNameMap[K]> = {},
): HTMLElementTagNameMap[K] {
	const e = document.createElement(tag);
	if (className) e.className = className;
	Object.assign(e, props);
	return e;
}

// the folder and the filter the next gallery opens with
const remembered: { type: Folder; filter: string } = { type: "output", filter: "" };

// What openGallery opens: its title, whether it picks several images (else one), the confirming button's verb
// ("Add", "Replace") and onPick(names): the picked annotated names, in the order picked.
export type GalleryOptions = {
	title: string;
	multiple: boolean;
	action: string;
	onPick: (names: string[]) => void;
};

// A tile of the grid: its element, its order badge, the name it is filtered by.
type Tile = { tile: HTMLDivElement; badge: HTMLDivElement; words: string };

// Opens the gallery.
export function openGallery(options: GalleryOptions) {
	return new Gallery(options);
}

class Gallery {
	declare multiple: boolean;
	declare action: string;
	declare onPick: (names: string[]) => void;
	declare images: Image[];
	declare picked: string[];
	declare request: number;
	declare capped: number;
	declare message: string;
	declare tiles: Map<string, Tile>;
	declare folders: Record<Folder, HTMLButtonElement>;
	declare filter: HTMLInputElement;
	declare grid: HTMLDivElement;
	declare note: HTMLSpanElement;
	declare confirm: HTMLButtonElement;
	declare keys: (e: KeyboardEvent) => void;
	declare back: HTMLDivElement;

	constructor({ title, multiple, action, onPick }: GalleryOptions) {
		this.multiple = multiple;
		this.action = action;
		this.onPick = onPick;
		this.images = [];
		this.picked = []; // names, in the order picked
		this.request = 0;
		this.capped = 0;
		this.message = "";
		this.tiles = new Map();
		addStyle();
		this.build(title);
		void this.load();
	}

	build(title: string) {
		const back = element("div", "bcv-gallery-back");
		const panel = element("div", "bcv-gallery");
		const head = element("div", "bcv-gallery-row");
		const button = (row: HTMLElement, text: string, tip: string, action: () => unknown, className = "") => {
			const b = element("button", className, { textContent: text, title: tip, type: "button" });
			b.addEventListener("click", () => guard(action));
			row.appendChild(b);
			return b;
		};
		head.appendChild(element("span", "bcv-gallery-title", { textContent: title }));
		this.folders = {
			output: button(head, "Output", "The images of ComfyUI's output folder: referenced where they are", () =>
				this.setType("output"),
			),
			input: button(head, "Input", "The images of ComfyUI's input folder (uploads go to input/keyframes)", () =>
				this.setType("input"),
			),
		};
		this.filter = element("input", "bcv-gallery-filter", {
			type: "search",
			placeholder: "Filter by name",
			value: remembered.filter,
			spellcheck: false,
		});
		this.filter.addEventListener("input", () =>
			guard(() => {
				remembered.filter = this.filter.value;
				this.render();
			}),
		);
		head.appendChild(this.filter);
		button(head, "Refresh", "List the folder again", () => this.load());
		button(head, "×", "Close", () => this.close());
		this.grid = element("div", "bcv-gallery-grid");
		const foot = element("div", "bcv-gallery-row bcv-gallery-foot");
		this.note = element("span", "bcv-gallery-note");
		foot.appendChild(this.note);
		button(foot, "Cancel", "Close without picking", () => this.close());
		this.confirm = button(foot, this.action, "", () => this.pick(), "main");
		panel.append(head, this.grid, foot);
		back.appendChild(panel);
		back.addEventListener("pointerdown", (e) => e.target === back && guard(() => this.close()));
		// the page's own keys (the graph's shortcuts) never see what is typed or pressed in the gallery
		this.keys = (e) => {
			if (e.key === "Escape") guard(() => this.close());
			e.stopPropagation();
		};
		document.addEventListener("keydown", this.keys, true);
		document.body.appendChild(back);
		this.back = back;
		this.filter.focus();
	}

	close() {
		document.removeEventListener("keydown", this.keys, true);
		this.back.remove();
	}

	setType(type: Folder) {
		if (type === remembered.type) return;
		remembered.type = type;
		this.picked = [];
		void this.load();
	}

	async load() {
		const request = ++this.request;
		for (const [type, b] of Object.entries(this.folders)) b.classList.toggle("on", type === remembered.type);
		this.images = [];
		this.capped = 0;
		this.message = "Listing…";
		this.buildTiles();
		let message = "";
		try {
			const resp = await api.fetchApi(`${IMAGES_ROUTE}?type=${remembered.type}`);
			if (request !== this.request) return; // another folder was asked for since
			if (resp.ok) {
				const answer: unknown = await resp.json();
				if (!isListing(answer)) throw new Error(`${IMAGES_ROUTE} answered ${JSON.stringify(answer)}, not a listing`);
				this.images = answer.images;
				this.capped = answer.capped ? (answer.total ?? 0) : 0;
			} else message = `${resp.status}: ${await resp.text()}`;
		} catch (e) {
			message = String(e);
		}
		if (request !== this.request) return;
		this.message = message;
		this.buildTiles();
	}

	// One tile per image, made once per listing (its thumbnail is fetched once, when it scrolls into view).
	buildTiles() {
		this.tiles = new Map(this.images.map((image) => [image.name, this.tile(image)]));
		this.grid.replaceChildren(...[...this.tiles.values()].map((t) => t.tile));
		this.render();
	}

	tile(image: Image): Tile {
		const tile = element("div", "bcv-gallery-tile", {
			title: `${shownName(image.name)}\n${new Date(image.mtime * 1000).toLocaleString()}`,
		});
		const img = element("img", "", { loading: "lazy", decoding: "async", draggable: false, alt: "" });
		img.src = thumbUrl(image.name);
		const badge = element("div", "bcv-gallery-badge");
		tile.append(img, element("span", "", { textContent: shownName(image.name) }));
		tile.addEventListener("click", () => guard(() => this.toggle(image.name)));
		tile.addEventListener("dblclick", () =>
			guard(() => {
				if (!this.picked.includes(image.name)) this.toggle(image.name);
				this.pick();
			}),
		);
		return { tile, badge, words: image.name.toLowerCase() };
	}

	// Shows the tiles the filter keeps, the picked ones marked (with their order when several are picked).
	render() {
		const words = this.filter.value.toLowerCase().split(/\s+/).filter(Boolean);
		let count = 0;
		for (const [name, t] of this.tiles) {
			const shown = words.every((word) => t.words.includes(word));
			t.tile.style.display = shown ? "" : "none";
			count += Number(shown);
			const order = this.picked.indexOf(name);
			t.tile.classList.toggle("on", order >= 0);
			if (order >= 0 && this.multiple) {
				t.badge.textContent = String(order + 1);
				if (!t.badge.isConnected) t.tile.appendChild(t.badge);
			} else t.badge.remove();
		}
		this.paintNote(count);
	}

	paintNote(count: number) {
		const folder = remembered.type;
		let text = this.message;
		if (!text) {
			text = !this.images.length
				? `No images in ${folder}/`
				: `${count === this.images.length ? count : `${count} of ${this.images.length}`} images in ${folder}/`;
			if (this.capped) text += ` (the newest ${this.images.length} of ${this.capped})`;
			if (this.picked.length) text += ` · ${this.picked.length} picked`;
		}
		this.note.textContent = text;
		this.note.classList.toggle("error", !!this.message && this.message !== "Listing…");
		this.confirm.disabled = !this.picked.length;
		this.confirm.textContent =
			this.multiple && this.picked.length > 1 ? `${this.action} ${this.picked.length}` : this.action;
		this.confirm.title = this.picked.length
			? `${this.action}: ${this.picked.map(shownName).join(", ")}`
			: "Pick an image";
	}

	toggle(name: string) {
		const at = this.picked.indexOf(name);
		if (at >= 0) this.picked.splice(at, 1);
		else if (this.multiple) this.picked.push(name);
		else this.picked = [name];
		this.render();
	}

	pick() {
		if (!this.picked.length) return;
		const names = [...this.picked];
		this.close();
		this.onPick(names);
	}
}
