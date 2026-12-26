// What this pack's UI tests do on its nodes in either renderer, on top of the shared fixture: read what the player and
// the node canvas draw (the texts drawn on a canvas, a pixel on the screen), find the player's controls on the screen,
// type into a widget, move a slider, open a combo's list, run the workflow and wait for a node's output.
//
// The player draws on a canvas: on the node canvas in the classic renderer, on a canvas of its own in Vue nodes. Its
// labels and messages are canvas text, so the page's fillText is wrapped to note every text a canvas draws (its
// colour and when), and a test waits for the text it expects to be drawn after the action that should draw it.
import type { Locator } from "@playwright/test";
import { type Comfy, expect, type NodeId, type Point, type Rect } from "./fixtures.ts";

type Drawn = { text: string; color: string; at: number };
export type Rgb = readonly [number, number, number];

declare global {
	interface Window {
		bcvDrawn?: Drawn[];
	}
}

// Notes every text a canvas of the page draws from now on (the newest 20000).
export async function recordText(comfy: Comfy) {
	await comfy.page.evaluate(() => {
		if (window.bcvDrawn) return;
		const drawn: Drawn[] = [];
		window.bcvDrawn = drawn;
		const proto = CanvasRenderingContext2D.prototype;
		const fillText: unknown = Reflect.get(proto, "fillText");
		if (typeof fillText !== "function") throw new Error("the canvas has no fillText");
		proto.fillText = function (this: CanvasRenderingContext2D, text: string, x: number, y: number, maxWidth?: number) {
			const color = typeof this.fillStyle === "string" ? this.fillStyle : "pattern";
			drawn.push({ text, color, at: performance.now() });
			if (drawn.length > 20000) drawn.splice(0, 10000);
			Reflect.apply(fillText, this, [text, x, y, maxWidth]);
		};
	});
}

// The page's clock, for `since`.
export const pageTime = (comfy: Comfy): Promise<number> => comfy.page.evaluate(() => performance.now());

// The texts drawn since `since` (the page's clock).
export const drawnSince = (comfy: Comfy, since: number): Promise<Drawn[]> =>
	comfy.page.evaluate((since) => (window.bcvDrawn ?? []).filter((d) => d.at >= since), since);

// Waits until a text matching `pattern` is drawn after `since` (in `color` when given) and returns the last one.
export async function waitForDrawn(comfy: Comfy, pattern: RegExp, since: number, color?: string): Promise<string> {
	try {
		const handle = await comfy.page.waitForFunction(
			([source, flags, since, color]) => {
				const re = new RegExp(source, flags);
				const found = (window.bcvDrawn ?? []).findLast(
					(d) => d.at >= since && re.test(d.text) && (color === null || d.color === color),
				);
				return found ? found.text : null;
			},
			[pattern.source, pattern.flags, since, color ?? null] as const,
			{ timeout: 20_000 },
		);
		const text = await handle.jsonValue();
		if (text !== null) return text;
	} catch {
		// the message below says what was drawn instead
	}
	const drawn = [...new Set((await drawnSince(comfy, since)).map((d) => `${d.text} (${d.color})`))];
	throw new Error(
		`nothing drawn matches ${String(pattern)}${color ? ` in ${color}` : ""}; drawn: ${drawn.join(" | ")}`,
	);
}

// The colour on the screen at `point`: the pixel of the topmost canvas there (the node canvas, or a Vue widget's).
export function pixel(comfy: Comfy, point: Point): Promise<Rgb> {
	return comfy.page.evaluate(({ x, y }) => {
		const canvas = document.elementsFromPoint(x, y).find((e) => e instanceof HTMLCanvasElement);
		if (!(canvas instanceof HTMLCanvasElement)) throw new Error(`no canvas at ${x}, ${y}`);
		const r = canvas.getBoundingClientRect();
		const ctx = canvas.getContext("2d");
		if (!ctx) throw new Error("the canvas has no 2d context");
		const px = Math.floor(((x - r.left) * canvas.width) / r.width);
		const py = Math.floor(((y - r.top) * canvas.height) / r.height);
		const [red = 0, green = 0, blue = 0] = ctx.getImageData(px, py, 1, 1).data;
		return [red, green, blue] as const;
	}, point);
}

// The colour of the pixel (x, y) of a canvas element's bitmap (the loupe, which takes no pointer).
export function canvasPixel(canvas: Locator, x: number, y: number): Promise<Rgb> {
	return canvas.evaluate(
		(element, [x, y]) => {
			if (!(element instanceof HTMLCanvasElement)) throw new Error("not a canvas");
			const ctx = element.getContext("2d");
			if (!ctx) throw new Error("the canvas has no 2d context");
			const [red = 0, green = 0, blue = 0] = ctx.getImageData(x, y, 1, 1).data;
			return [red, green, blue] as const;
		},
		[x, y] as const,
	);
}

// Whether two colours are within `tolerance` on every channel (a video's colours come back through YUV).
export const near = (a: Rgb, b: Rgb, tolerance = 24): boolean =>
	a.every((v, i) => Math.abs(v - (b[i] ?? 0)) <= tolerance);

// Polls the colour at `point` until it is near `color`.
export async function expectColor(comfy: Comfy, point: () => Point | Promise<Point>, color: Rgb, message: string) {
	await expect
		.poll(async () => near(await pixel(comfy, await point()), color), { message, timeout: 15_000 })
		.toBe(true);
}

// The player of a node (its widget `name`) on the screen. Its rows are those player.js draws: the top row (play at
// the left, the loupe and fullscreen buttons at the right), the picture box, the seek bar at the bottom between the
// node's resize corners. On the node canvas the widget is drawn from its row down to the node's bottom; in Vue nodes
// it fills a canvas of its own, drawn from y 1.
type PlayerArea = {
	play: Point;
	loupe: Point;
	fullscreen: Point;
	box: Rect;
	seek: (fraction: number) => Point;
};

export async function playerArea(comfy: Comfy, id: NodeId, name: string): Promise<PlayerArea> {
	const g = await comfy.page.evaluate(
		([id, name]) => {
			const { app, LiteGraph } = window;
			if (!app || !LiteGraph) throw new Error("the frontend is not loaded");
			const node = app.rootGraph.getNodeById(id);
			const widget = node?.widgets?.find((w) => w.name === name);
			if (!node || !widget) throw new Error(`no widget ${name} on node ${id}`);
			const corner = LiteGraph.LGraphNode.resizeHandleSize;
			const canvas = document.querySelector(`[data-node-id="${id}"] [data-widget-name="${name}"] canvas`);
			if (canvas instanceof HTMLCanvasElement) {
				const r = canvas.getBoundingClientRect();
				return { x: r.left, y: r.top, top: 1, width: canvas.clientWidth, bottom: canvas.clientHeight, corner };
			}
			if (widget.last_y == null) throw new Error(`widget ${name} is not drawn`);
			const origin = app.canvas.canvas.getBoundingClientRect();
			const ds = app.canvas.ds;
			if (ds.scale !== 1) throw new Error("the tests expect the canvas at scale 1");
			return {
				x: node.pos[0] + ds.offset[0] + origin.left,
				y: node.pos[1] + ds.offset[1] + origin.top,
				top: widget.last_y,
				width: node.size[0],
				bottom: node.size[1],
				corner,
			};
		},
		[id, name] as const,
	);
	const row = g.y + g.top + 11;
	const boxTop = g.top + 22;
	const track = g.corner + 5;
	return {
		play: { x: g.x + 18, y: row },
		loupe: { x: g.x + g.width - 4 - 26 - 13, y: row },
		fullscreen: { x: g.x + g.width - 4 - 13, y: row },
		box: { x: g.x + 4, y: g.y + boxTop, w: g.width - 8, h: Math.max(20, g.bottom - 22 - boxTop) },
		seek: (fraction) => ({ x: g.x + track + fraction * (g.width - 2 * track), y: g.y + g.bottom - 11 }),
	};
}

export const centre = (r: Rect): Point => ({ x: r.x + r.w / 2, y: r.y + r.h / 2 });

// That the player of a node (its widget `name`) has no top row, as for a file it cannot play: a press where its play
// button would be plays nothing, and no time is drawn after it.
export async function expectNoTopRow(comfy: Comfy, id: NodeId, name: string) {
	const area = await playerArea(comfy, id, name);
	const since = await pageTime(comfy);
	await comfy.click(area.play);
	// the window of an absence: a press that plays nothing draws nothing, so there is nothing to wait for
	await comfy.page.waitForTimeout(500);
	const times = (await drawnSince(comfy, since)).map((d) => d.text).filter((t) => /^\d+\.\d\d \/ \d+\.\d\d$/.test(t));
	expect(times, "the times drawn").toEqual([]);
}

// A widget's value as the node holds it.
export function widgetValue(comfy: Comfy, id: NodeId, name: string): Promise<unknown> {
	return comfy.page.evaluate(
		([id, name]) => {
			const widget = window.app?.rootGraph.getNodeById(id)?.widgets?.find((w) => w.name === name);
			if (!widget) throw new Error(`no widget ${name} on node ${id}`);
			const value: unknown = widget.value;
			return value;
		},
		[id, name] as const,
	);
}

// A widget's input element in Vue nodes.
const vueInput = (comfy: Comfy, id: NodeId, name: string): Locator =>
	comfy.page.locator(`[data-node-id="${id}"] [data-widget-name="${name}"] input`).first();

// The span a number widget offers, as the renderer shows it: in Vue nodes its slider's or number field's
// aria-valuemin and aria-valuemax, which the Vue renderer takes from its own copy of the widget's options; on the
// node canvas the options the canvas draws from.
export async function span(comfy: Comfy, id: NodeId, name: string): Promise<{ min: number; max: number }> {
	if (comfy.renderer === "vue") {
		const field = comfy.page
			.locator(`[data-node-id="${id}"] [data-widget-name="${name}"]`)
			.locator('[role="slider"], [role="spinbutton"]')
			.first();
		return {
			min: Number(await field.getAttribute("aria-valuemin")),
			max: Number(await field.getAttribute("aria-valuemax")),
		};
	}
	return comfy.page.evaluate(
		([id, name]) => {
			const widget = window.app?.rootGraph.getNodeById(id)?.widgets?.find((w) => w.name === name);
			if (!widget) throw new Error(`no widget ${name} on node ${id}`);
			const { min, max } = widget.options;
			if (typeof min !== "number" || typeof max !== "number") throw new Error(`widget ${name} has no span`);
			return { min, max };
		},
		[id, name] as const,
	);
}

// What a text or number widget shows: in Vue nodes its input's text and placeholder; on the node canvas the value
// it draws, and whether that is the greyed placeholder (drawn in the theme's disabled text colour).
export async function shownText(
	comfy: Comfy,
	id: NodeId,
	name: string,
): Promise<{ text: string; placeholder: boolean }> {
	if (comfy.renderer === "vue") {
		const input = vueInput(comfy, id, name);
		const text = await input.inputValue();
		return text
			? { text, placeholder: false }
			: { text: (await input.getAttribute("placeholder")) ?? "", placeholder: true };
	}
	return comfy.page.evaluate(
		([id, name]) => {
			const widget = window.app?.rootGraph.getNodeById(id)?.widgets?.find((w) => w.name === name);
			if (!widget) throw new Error(`no widget ${name} on node ${id}`);
			// the text widget's own drawing reads these (the frontend's TextWidget)
			const shown: unknown = "_displayValue" in widget ? widget._displayValue : undefined;
			const color: unknown = "text_color" in widget ? widget.text_color : undefined;
			const disabled: unknown = "disabledTextColor" in widget ? widget.disabledTextColor : undefined;
			if (typeof shown !== "string" || typeof color !== "string") throw new Error(`widget ${name} draws no text`);
			return { text: shown, placeholder: color === disabled };
		},
		[id, name] as const,
	);
}

// Types `text` into a text or number widget as a user does and presses Enter: on the node canvas a click opens the
// frontend's value prompt; in Vue nodes the widget is an input of its own, clicked, its text selected and typed over,
// and Enter pressed once the page has settled (Enter pressed at once after the typing is a reported finding: Load Video's
// frame_count then keeps the typed count until the field is left).
export async function typeValue(comfy: Comfy, id: NodeId, name: string, text: string) {
	if (comfy.renderer === "vue") {
		const box = await vueInput(comfy, id, name).boundingBox();
		if (!box) throw new Error(`widget ${name} of node ${id} is not on the screen`);
		await comfy.click({ x: box.x + box.width / 2, y: box.y + box.height / 2 });
		await comfy.page.keyboard.press("ControlOrMeta+a");
		await comfy.page.keyboard.type(text);
		await comfy.settle();
		await comfy.page.keyboard.press("Enter");
	} else {
		const rect = await comfy.widgetRect(id, name);
		await comfy.click(centre(rect));
		const input = comfy.page.locator(".graphdialog input");
		await input.waitFor();
		await input.fill(text);
		await input.press("Enter");
	}
	await comfy.settle();
}

// Presses a slider widget at `fraction` of its track: on the node canvas the slider spans the row less 15 px at each
// end (the frontend's SliderWidget); in Vue nodes its track element.
export async function slide(comfy: Comfy, id: NodeId, name: string, fraction: number) {
	if (comfy.renderer === "vue") {
		// the slider's track: an element of its own up to frontend 1.59, the slider's root from 1.61
		const scope = `[data-node-id="${id}"] [data-widget-name="${name}"]`;
		const own = comfy.page.locator(`${scope} [data-slot="slider-track"]`);
		const track = (await own.count()) > 0 ? own : comfy.page.locator(`${scope} [data-slot="slider"]`);
		const box = await track.boundingBox();
		if (!box) throw new Error(`slider ${name} is not on the screen`);
		await comfy.click({ x: box.x + fraction * box.width, y: box.y + box.height / 2 });
	} else {
		const rect = await comfy.widgetRect(id, name);
		await comfy.click({ x: rect.x + 15 + fraction * (rect.w - 30), y: rect.y + rect.h / 2 });
	}
}

// Picks a combo value as a user does (the fixture's pickCombo), and the hand moves on over the node. On the node
// canvas that move is what repaints it: a value picked from the menu does not mark the canvas dirty (the frontend's
// BaseWidget.setValue), so without a move the node shows the old value, and Load Video's preview, which takes the
// file at its paint, keeps the old file.
export async function pick(comfy: Comfy, id: NodeId, name: string, value: string) {
	await comfy.pickCombo(id, name, value);
	if (comfy.renderer === "classic") {
		const rect = await comfy.widgetRect(id, name);
		await comfy.page.mouse.move(rect.x + rect.w / 2, rect.y + rect.h + 20, { steps: 4 });
		await comfy.settle();
	}
	await expect.poll(() => widgetValue(comfy, id, name), { message: `${name} picked` }).toBe(value);
}

// A new Load Video set to model Wan, resolution 720p: the 1280x720 labels and the 4n+1 frame rule the tests read. A
// new node is model None, resolution source.
export async function addWanLoadVideo(comfy: Comfy, pos: [number, number] = [300, 100]): Promise<NodeId> {
	const id = await comfy.addNode("BCVLoadVideo", pos);
	await pick(comfy, id, "model", "Wan");
	await pick(comfy, id, "resolution", "720p");
	return id;
}

// The values a combo offers, read from its open list (litegraph's menu, or the Vue dropdown), which is then closed.
export async function comboValues(comfy: Comfy, id: NodeId, name: string): Promise<string[]> {
	const rect = await comfy.widgetRect(id, name);
	await comfy.click(centre(rect));
	let values: string[];
	if (comfy.renderer === "classic") {
		const value = await widgetValue(comfy, id, name);
		await comfy.waitForMenuEntry(String(value));
		const menus = await comfy.menus();
		values = (menus.at(-1) ?? []).filter((e) => !e.title).map((e) => e.text);
	} else {
		const options = comfy.page.getByRole("option");
		await options.first().waitFor();
		values = (await options.allTextContents()).map((t) => t.trim());
	}
	await comfy.closeMenus();
	await comfy.settle();
	return values;
}

// Sets a widget's value straight on the node, as a saved workflow or the API sets it, without the widget's callback:
// a widget of a core node that only feeds the node under test, a value of the node under test as an older file holds it.
export async function setWidget(comfy: Comfy, id: NodeId, name: string, value: number | string) {
	await comfy.page.evaluate(
		([id, name, value]) => {
			const widget = window.app?.rootGraph.getNodeById(id)?.widgets?.find((w) => w.name === name);
			if (!widget) throw new Error(`no widget ${name} on node ${id}`);
			widget.value = value;
		},
		[id, name, value] as const,
	);
}

// Core's Empty Image as a video source: `frames` frames of 64 x 48 in `color`.
export async function imageSource(comfy: Comfy, color: Rgb, frames: number, pos: [number, number]): Promise<NodeId> {
	const id = await comfy.addNode("EmptyImage", pos);
	const [red, green, blue] = color;
	await setWidget(comfy, id, "width", 64);
	await setWidget(comfy, id, "height", 48);
	await setWidget(comfy, id, "batch_size", frames);
	await setWidget(comfy, id, "color", red * 65536 + green * 256 + blue);
	return id;
}

// The index of a node's input `name` (an input with a widget has a slot too).
export async function inputIndex(comfy: Comfy, id: NodeId, name: string): Promise<number> {
	const index = (await comfy.inputs(id)).findIndex((input) => input.name === name);
	if (index < 0) throw new Error(`node ${id} has no input ${name}`);
	return index;
}

// The node's `bcv_video` output of the last run, or null.
function videoOutput(comfy: Comfy, id: NodeId): Promise<Record<string, unknown> | null> {
	return comfy.page.evaluate((id) => {
		const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;
		const output: unknown = window.app?.nodeOutputs[String(id)];
		const videos: unknown = isRecord(output) ? output.bcv_video : null;
		const first: unknown = Array.isArray(videos) ? videos[0] : null;
		return isRecord(first) ? first : null;
	}, id);
}

// Puts a prompt of core's nodes in the server's queue ahead of the run (a blur of an image of its own, a fraction of a
// second on the CPU), queued without the page's client id, its node ids none of a test's. Frontend 1.61 drops
// the outputs of a run that ends before it has taken in the server's answer to the queueing (executionStore
// handleExecuted: an unknown job), which a workflow of a few small frames does; behind this prompt the run starts
// after that answer.
async function queueAhead(comfy: Comfy) {
	await comfy.page.evaluate(async () => {
		const prompt = {
			ahead_image: {
				class_type: "EmptyImage",
				inputs: { width: 1024, height: 1024, batch_size: 4, color: Math.floor(Math.random() * 0xffffff) },
			},
			ahead_blur: { class_type: "ImageBlur", inputs: { image: ["ahead_image", 0], blur_radius: 31, sigma: 10 } },
			ahead_preview: { class_type: "PreviewImage", inputs: { images: ["ahead_blur", 0] } },
		};
		const answer = await fetch("/api/prompt", { method: "POST", body: JSON.stringify({ prompt }) });
		if (!answer.ok) throw new Error(`the prompt ahead was refused: ${answer.status}`);
	});
}

// Runs the workflow with the Run button and waits for `id`'s video output (the file it wrote).
export async function run(comfy: Comfy, id: NodeId): Promise<Record<string, unknown>> {
	const before = await videoOutput(comfy, id);
	await queueAhead(comfy);
	await comfy.page.getByTestId("queue-button").click();
	await expect
		.poll(
			async () => {
				const out = await videoOutput(comfy, id);
				return out !== null && JSON.stringify(out) !== JSON.stringify(before);
			},
			{ timeout: 60_000, message: `node ${id} gave no video` },
		)
		.toBe(true);
	const out = await videoOutput(comfy, id);
	if (out === null) throw new Error(`node ${id} gave no video`);
	return out;
}
