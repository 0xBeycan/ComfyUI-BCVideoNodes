// The `comfy` fixture: ComfyUI's page in the project's renderer, the graph empty, the view at scale 1 with no offset
// (graph coordinates are page pixels on the node canvas), and what a test does there in either renderer: add a node,
// find a widget, a node's title or a menu entry on the screen, act on it with real input, and save, load or undo the
// workflow as the frontend does.
//
// A test waits for the state it checks (`expect.poll`, a locator's assertion, `settle()` after an input), never for a
// fixed time, which races the machine's load. The one exception is an absence (nothing changes, so there is nothing
// to wait for): its window carries the reason.
//
// From the document's opening to its end, LiteGraph repeats every deprecation warning (alwaysRepeatWarnings), and
// every warning or error logged with a frame of the pack's files fails the test, as does the frontend's notice that
// a pack file imports an internal module (only this pack is loaded). The one exception is a deprecation of a call
// the frontend offers no replacement for: the line the warning comes from (for an internal module, the line that
// imports it) carries `deprecated-kept:` and the reason.
//
// The page's globals (window.app, window.LiteGraph) are typed by the frontend's types (src/comfy.d.ts); the code
// passed to the page runs there, so each function checks that the frontend is loaded before it uses them.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { NodeId } from "@comfyorg/comfyui-frontend-types";
import { expect, test as base, type Page } from "@playwright/test";
import { extensionPrefix } from "./pack.ts";
import { packName, packRoot } from "./pack_name.ts";

export type Renderer = "classic" | "vue";
export type Options = { renderer: Renderer };
export type Rect = { x: number; y: number; w: number; h: number };
export type Point = { x: number; y: number };
type MenuEntry = { text: string; title: boolean; disabled: boolean; x: number; y: number };
export type { NodeId };
export type PromptNode = { class_type: string; inputs: Record<string, unknown> };

const PACK_FILES = new RegExp(`/extensions/${packName}/js/([^?#]+)`, "i");
const KEPT = "deprecated-kept:";
const WEB_JS = join(packRoot, "web", "js");
const INTERNAL_MODULE = /"([^"]+)" is an internal module, not part of the public API/;

type ConsoleArg = { value?: unknown; description?: string };
type ConsoleEvent = {
	type: string;
	args: ConsoleArg[];
	stackTrace?: { callFrames: { url: string; lineNumber: number }[] };
};

// A console argument as text: a string as it is, anything else as the console describes it.
const argText = ({ value, description }: ConsoleArg): string =>
	typeof value === "string" ? value : (description ?? JSON.stringify(value));

// The source line a frame of the pack's files points at.
function sourceLine(url: string, lineNumber: number): string {
	const file = PACK_FILES.exec(url)?.[1];
	return file ? (readFileSync(join(WEB_JS, file), "utf8").split("\n")[lineNumber] ?? "") : "";
}

// The pack's lines that import an internal module of the frontend.
function importLines(module: string): string[] {
	return readdirSync(WEB_JS)
		.filter((name) => name.endsWith(".js"))
		.flatMap((name) => readFileSync(join(WEB_JS, name), "utf8").split("\n"))
		.filter((line) => /^\s*import\b/.test(line) && line.includes(module));
}

export class Comfy {
	readonly errors: string[] = [];
	readonly page: Page;
	readonly renderer: Renderer;

	constructor(page: Page, renderer: Renderer) {
		this.page = page;
		this.renderer = renderer;
		page.on("pageerror", (error) => {
			if (PACK_FILES.test(error.stack ?? "")) this.errors.push(error.stack ?? error.message);
		});
	}

	private onConsole({ type, args, stackTrace }: ConsoleEvent) {
		if (type !== "warning" && type !== "error") return;
		const text = args.map(argText).join(" ");
		const frame = stackTrace?.callFrames.find((f) => PACK_FILES.test(f.url));
		const internal = INTERNAL_MODULE.exec(text)?.[1];
		if (!frame && !internal) return;
		if (type === "warning") {
			const lines = frame ? [sourceLine(frame.url, frame.lineNumber)] : importLines(internal ?? "");
			if (lines.length && lines.every((line) => line.includes(KEPT))) return;
		}
		this.errors.push(`${type}: ${text}${frame ? ` (${PACK_FILES.exec(frame.url)?.[1]}:${frame.lineNumber + 1})` : ""}`);
	}

	async open() {
		await this.page.addInitScript(() => {
			let liteGraph: Window["LiteGraph"];
			Object.defineProperty(window, "LiteGraph", {
				configurable: true,
				get: () => liteGraph,
				set: (value: Window["LiteGraph"]) => {
					liteGraph = value;
					if (value) value.alwaysRepeatWarnings = true;
				},
			});
		});
		const cdp = await this.page.context().newCDPSession(this.page);
		cdp.on("Runtime.consoleAPICalled", (event) => this.onConsole(event));
		await cdp.send("Runtime.enable");
		const settings = {
			"Comfy.VueNodes.Enabled": this.renderer === "vue",
			"Comfy.TutorialCompleted": true,
			"Comfy.Minimap.Visible": false,
			// the release notes of a new ComfyUI open over the canvas and take the clicks
			"Comfy.Notification.ShowVersionUpdates": false,
		};
		for (const [id, value] of Object.entries(settings)) {
			const response = await this.page.request.post(`/api/settings/${encodeURIComponent(id)}`, { data: value });
			expect(response.ok(), `setting ${id}`).toBe(true);
		}
		await this.page.goto("/");
		await this.page.waitForFunction(
			(prefix) => {
				const { app } = window;
				return Boolean(
					app?.isGraphReady &&
					app.canvas &&
					app.extensionManager?.setting &&
					app.extensions?.some((e) => e.name.startsWith(prefix)),
				);
			},
			extensionPrefix,
			{ timeout: 60_000 },
		);
		const vue = await this.page.evaluate(() => {
			const { app } = window;
			if (!app) throw new Error("the frontend is not loaded");
			return app.extensionManager.setting.get("Comfy.VueNodes.Enabled");
		});
		expect(vue, "the renderer the project asks for").toBe(this.renderer === "vue");
		await this.page.evaluate(() => {
			const { app } = window;
			if (!app) throw new Error("the frontend is not loaded");
			app.rootGraph.clear();
			app.canvas.ds.scale = 1;
			app.canvas.ds.offset = [0, 0];
			app.canvas.setDirty(true, true);
		});
	}

	// The page settled after an input or a call: the graph as saved, the Vue nodes' boxes and the number of elements
	// unchanged for 300 ms and three frames, read once a frame. On a loaded machine frames come late and changes keep
	// coming, so this waits longer; a fixed pause would race the load instead. A page that keeps changing (an
	// animation) is given up on after 10 s, and the test's own check then says what is wrong.
	async settle() {
		let last = "";
		let since = Date.now();
		let frames = 0;
		for (const end = Date.now() + 10_000; Date.now() < end;) {
			const state = await this.page.evaluate(
				() =>
					new Promise<string>((resolve) =>
						requestAnimationFrame(() => {
							const boxes = [...document.querySelectorAll("[data-node-id]")].map((e) => {
								const r = e.getBoundingClientRect();
								return [r.left, r.top, r.width, r.height];
							});
							const graph = window.app?.rootGraph.serialize() ?? null; // deprecated-kept: the graph as the frontend saves it (changeTracker.ts:518)
							resolve(JSON.stringify([graph, boxes, document.getElementsByTagName("*").length]));
						}),
					),
			);
			if (state !== last) {
				last = state;
				since = Date.now();
				frames = 0;
			} else if (++frames >= 3 && Date.now() - since >= 300) return;
		}
	}

	// A position read once it is on the screen and holds still across a settle: a node just added, loaded or changed
	// is still being laid out (the Vue renderer mounts its elements after the node is in the graph).
	async steady<T>(what: string, read: () => Promise<T | null>): Promise<T> {
		let last: T | null = null;
		for (const end = Date.now() + 10_000; Date.now() < end;) {
			const next = await read();
			if (next !== null && JSON.stringify(next) === JSON.stringify(last)) return next;
			last = next;
			await this.settle();
		}
		throw new Error(`${what} is not on the screen`);
	}

	async addNode(type: string, pos: [number, number] = [300, 200]): Promise<NodeId> {
		const id = await this.page.evaluate(
			([type, pos]) => {
				const { app, LiteGraph } = window;
				if (!app || !LiteGraph) throw new Error("the frontend is not loaded");
				const node = LiteGraph.createNode(type);
				if (!node) throw new Error(`no node type ${type}`);
				node.pos = pos;
				app.rootGraph.add(node);
				app.canvas.setDirty(true, true);
				return node.id;
			},
			[type, pos] as const,
		);
		await this.settle();
		return id;
	}

	// The screen rectangle of a widget: in the node canvas the row the node draws it in; in Vue nodes its element
	// (the canvas inside it, for a widget the node draws itself, its combobox, or its button). The combobox comes before
	// the button: from frontend 1.61 a combo's row starts with a Previous button, which steps the value.
	widgetRect(id: NodeId, name: string): Promise<Rect> {
		return this.steady(`widget ${name} of node ${id}`, () =>
			this.page.evaluate(
				([id, name, vue]) => {
					const { app, LiteGraph } = window;
					if (!app || !LiteGraph) throw new Error("the frontend is not loaded");
					const node = app.rootGraph.getNodeById(id);
					const widget = node?.widgets?.find((w) => w.name === name);
					if (!node || !widget) return null;
					const element = document.querySelector(`[data-node-id="${id}"] [data-widget-name="${name}"]`);
					if (element) {
						const target =
							element.querySelector("canvas") ??
							element.querySelector('[role="combobox"]') ??
							element.querySelector("button") ??
							element;
						const r = target.getBoundingClientRect();
						return { x: r.left, y: r.top, w: r.width, h: r.height };
					}
					if (vue || widget.last_y == null) return null;
					const canvas = app.canvas;
					const origin = canvas.canvas.getBoundingClientRect();
					const scale = canvas.ds.scale;
					const height = widget.computeSize?.(node.size[0])[1] ?? LiteGraph.NODE_WIDGET_HEIGHT;
					return {
						x: (node.pos[0] + canvas.ds.offset[0]) * scale + origin.left,
						y: (node.pos[1] + widget.last_y + canvas.ds.offset[1]) * scale + origin.top,
						w: node.size[0] * scale,
						h: height * scale,
					};
				},
				[id, name, this.renderer === "vue"] as const,
			),
		);
	}

	// A point on a node's title bar, away from its buttons.
	titlePoint(id: NodeId): Promise<Point> {
		return this.steady(`the title of node ${id}`, () =>
			this.page.evaluate(
				([id, vue]) => {
					const element = document.querySelector(`[data-node-id="${id}"] [data-testid="node-title"]`);
					if (element) {
						const r = element.getBoundingClientRect();
						return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
					}
					if (vue) return null;
					const { app, LiteGraph } = window;
					if (!app || !LiteGraph) throw new Error("the frontend is not loaded");
					const node = app.rootGraph.getNodeById(id);
					if (!node) throw new Error(`no node ${id}`);
					const canvas = app.canvas;
					const origin = canvas.canvas.getBoundingClientRect();
					const scale = canvas.ds.scale;
					return {
						x: (node.pos[0] + node.size[0] / 2 + canvas.ds.offset[0]) * scale + origin.left,
						y: (node.pos[1] - LiteGraph.NODE_TITLE_HEIGHT / 2 + canvas.ds.offset[1]) * scale + origin.top,
					};
				},
				[id, this.renderer === "vue"] as const,
			),
		);
	}

	// The centre of a slot's dot: its element in Vue nodes, its connection point on the node canvas.
	slotPoint(id: NodeId, slot: number, input: boolean): Promise<Point> {
		return this.steady(`slot ${slot} of node ${id}`, () =>
			this.page.evaluate(
				([id, slot, input, vue]) => {
					const element = document.querySelector(`[data-slot-key="${id}-${input ? "in" : "out"}-${slot}"]`);
					if (element) {
						const r = element.getBoundingClientRect();
						return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
					}
					if (vue) return null;
					const { app } = window;
					if (!app) throw new Error("the frontend is not loaded");
					const node = app.rootGraph.getNodeById(id);
					if (!node) throw new Error(`no node ${id}`);
					const [x, y] = node.getConnectionPos(input, slot);
					const canvas = app.canvas;
					const origin = canvas.canvas.getBoundingClientRect();
					const scale = canvas.ds.scale;
					return {
						x: (x + canvas.ds.offset[0]) * scale + origin.left,
						y: (y + canvas.ds.offset[1]) * scale + origin.top,
					};
				},
				[id, slot, input, this.renderer === "vue"] as const,
			),
		);
	}

	// A link dragged from an output's dot to an input's dot, as a user wires two nodes.
	async connect(from: NodeId, output: number, to: NodeId, input: number) {
		const a = await this.slotPoint(from, output, false);
		const b = await this.slotPoint(to, input, true);
		await this.page.mouse.move(a.x, a.y);
		await this.page.mouse.down();
		await this.page.mouse.move((a.x + b.x) / 2, (a.y + b.y) / 2, { steps: 6 });
		await this.page.mouse.move(b.x, b.y, { steps: 6 });
		await this.page.mouse.up();
		await this.settle();
	}

	// An input's link removed through the frontend's own call, the one its "Disconnect Links" menu entry makes.
	async disconnect(id: NodeId, input: number) {
		await this.page.evaluate(
			([id, input]) => {
				const node = window.app?.rootGraph.getNodeById(id);
				if (!node) throw new Error(`no node ${id}`);
				node.disconnectInput(input);
			},
			[id, input] as const,
		);
		await this.settle();
	}

	// A node's inputs as the canvas shows them: name, type, whether a link is attached.
	inputs(id: NodeId): Promise<{ name: string; type: string; linked: boolean }[]> {
		return this.page.evaluate((id) => {
			const node = window.app?.rootGraph.getNodeById(id);
			if (!node) throw new Error(`no node ${id}`);
			return node.inputs.map((input, i) => ({
				name: input.name,
				type: String(input.type),
				linked: node.isInputConnected(i),
			}));
		}, id);
	}

	async click(point: Point, button: "left" | "right" = "left") {
		await this.page.mouse.click(point.x, point.y, { button });
		await this.settle();
	}

	// The open menus in the order they opened: litegraph's context menus (the node canvas, and the menus extensions
	// open) and the frontend's own node menu (role=menu, the Vue renderer's).
	menus(): Promise<MenuEntry[][]> {
		return this.page.evaluate(() =>
			[...document.querySelectorAll(".litecontextmenu, [role=menu]")].map((menu) => {
				const litegraph = menu.classList.contains("litecontextmenu");
				const entries = litegraph
					? [...menu.querySelectorAll(".litemenu-entry, .litemenu-title")]
					: [...menu.querySelectorAll("[role=menuitem]")].filter((entry) => entry.closest("[role=menu]") === menu);
				return entries.map((entry) => {
					const r = entry.getBoundingClientRect();
					return {
						text: entry.textContent?.trim() ?? "",
						title: entry.classList.contains("litemenu-title"),
						disabled: litegraph ? entry.classList.contains("disabled") : entry.getAttribute("aria-disabled") === "true",
						x: r.left + Math.min(r.width / 2, 40),
						y: r.top + r.height / 2,
					};
				});
			}),
		);
	}

	async waitForMenuEntry(text: string) {
		await this.page.waitForFunction(
			(text) =>
				[...document.querySelectorAll(".litemenu-entry, [role=menuitem]")].some((entry) =>
					entry.textContent?.includes(text),
				),
			text,
		);
	}

	// Clicks the entry whose text contains `text` (or is `text`, when exact), in the last opened menu that has one.
	async clickMenu(text: string, exact = false) {
		await this.waitForMenuEntry(text);
		const menus = await this.menus();
		const entry = [...menus]
			.reverse()
			.flat()
			.find((e) => !e.title && (exact ? e.text === text : e.text.includes(text)));
		if (!entry) throw new Error(`no menu entry "${text}" in ${JSON.stringify(menus.map((m) => m.map((e) => e.text)))}`);
		await this.page.mouse.move(entry.x, entry.y);
		await this.settle();
		await this.page.mouse.click(entry.x, entry.y);
		await this.settle();
	}

	// Escape closes the frontend's own menus; litegraph's context menus close through litegraph.
	async closeMenus() {
		await this.page.keyboard.press("Escape");
		await this.page.evaluate(() => window.LiteGraph?.closeAllContextMenus(window));
	}

	// Picks a combo value as a user does: the node canvas opens litegraph's value menu, Vue nodes a dropdown.
	async pickCombo(id: NodeId, name: string, value: string) {
		const rect = await this.widgetRect(id, name);
		await this.click({ x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 });
		if (this.renderer === "classic") {
			await this.clickMenu(value, true);
			return;
		}
		await this.page.getByRole("option", { name: value, exact: true }).click();
		await this.settle();
	}

	// The workflow saved to a file and opened again as a user does: the graph serialized to JSON, the canvas cleared,
	// the file handed to the frontend's own file handler.
	async saveAndLoad() {
		await this.page.evaluate(async () => {
			const { app } = window;
			if (!app) throw new Error("the frontend is not loaded");
			const json = JSON.stringify(app.rootGraph.serialize()); // deprecated-kept: the graph as the frontend saves it (changeTracker.ts:518)
			app.rootGraph.clear();
			await app.handleFile(new File([json], "workflow.json", { type: "application/json" }));
		});
		await this.settle();
	}

	// The node definitions fetched again, as the R key (Refresh Node Definitions) and a model download do: the frontend
	// sets every combo's values back to its definition's list, then calls the extensions' refreshComboInNodes.
	async refreshNodeDefinitions() {
		await this.page.evaluate(async () => {
			const { app } = window;
			if (!app) throw new Error("the frontend is not loaded");
			await app.refreshComboInNodes();
		});
		await this.settle();
	}

	// The prompt the frontend queues: the API graph by node id.
	apiPrompt(): Promise<Record<string, PromptNode>> {
		return this.page.evaluate(async () => {
			const { app } = window;
			if (!app) throw new Error("the frontend is not loaded");
			return structuredClone((await app.graphToPrompt()).output);
		});
	}

	async clickEmptyCanvas() {
		await this.click({ x: 1200, y: 800 });
	}

	async undo() {
		await this.page.keyboard.press("Control+z");
		await this.settle();
	}

	async redo() {
		await this.page.keyboard.press("Control+y");
		await this.settle();
	}

	// The active workflow's undo history as the frontend's change tracker holds it: the steps an undo and a redo can
	// take, and whether the workflow differs from the state it was opened or saved in.
	history(): Promise<{ undo: number; redo: number; modified: boolean }> {
		return this.page.evaluate(() => {
			const workflow = window.app?.extensionManager.workflow.activeWorkflow;
			if (!workflow) throw new Error("no active workflow");
			const { undoQueue, redoQueue } = workflow.changeTracker;
			return { undo: undoQueue.length, redo: redoQueue.length, modified: workflow.isModified };
		});
	}
}

export const test = base.extend<Options & { comfy: Comfy }>({
	renderer: ["classic", { option: true }],
	comfy: async ({ page, renderer }, use) => {
		const comfy = new Comfy(page, renderer);
		await comfy.open();
		await use(comfy);
		expect(comfy.errors, "errors from the pack's web files").toEqual([]);
	},
});

export { expect };
