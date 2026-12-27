// ZONOS3-Mini Speech Edit's view (web/js/zonos3_speech_edit.js) on a stored output of the node, which needs no model:
// the `edits` widget is not shown; the line's words are drawn as chips under the waveform; a click on a chip opens the
// text box with the word in it, and Enter writes the edit into `edits` as a step of the undo history; a click on a
// take's tab writes that take into the line's edit and shows it, and on a line target_text edits writes the take alone
// (docs/guide/speech-nodes.md, ZONOS3-Mini Speech Edit).
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { SPEECH_SECONDS, SPEECH_TONE } from "./pack.ts";
import { pageTime, playerArea, recordText, waitForDrawn, widgetValue } from "./video.ts";

const NODE = "BCVZonos3SpeechEdit";
// the view's strips under the waveform (src/zonos3_speech_edit.ts)
const CHIP_H = 20;
const TAB_H = 18;
const TAB_W = 16;

const LINE = { line_id: 0, speaker: "A", lang: "en", text: "hello quiet world", start_s: 0.1, end_s: 1.9 };
const WORDS = [
	{ word: "hello", start_s: 0.2, end_s: 0.6 },
	{ word: "quiet", start_s: 0.7, end_s: 1.1 },
	{ word: "world", start_s: 1.2, end_s: 1.7 },
];
const SPEECH = {
	audio: { filename: SPEECH_TONE, subfolder: "", type: "input" },
	duration: SPEECH_SECONDS,
	sample_rate: 48000,
	lines: [LINE],
};
const result = (fill: number) => ({
	regions: [[0.62, 1.18]],
	edited: [[0.62, 1.3]],
	fill_seconds: [fill],
	expected_seconds: [0.5],
	capped: [false],
	off: [fill > 0.75],
});
// a run that edited "quiet" in two takes
const PAYLOAD = {
	original: SPEECH,
	output: SPEECH,
	takes: [SPEECH, SPEECH],
	words: { "0": WORDS },
	lines: [{ line_id: 0, take: 1, output_regions: [[0.62, 1.3]], results: [result(0.6), result(0.9)] }],
};

// `edits` with "quiet" turned into "bright", its take `take`.
const edits = (take: number) =>
	JSON.stringify({
		version: 1,
		lines: [{ line_id: 0, words: [[1, 1, "bright"]], heard: "hello quiet world", take }],
	});

// The node's stored output set to PAYLOAD, as a run's arrives (the output stored, then the node's onExecuted).
async function showOutput(comfy: Comfy, id: NodeId) {
	await comfy.page.evaluate(
		([id, payload]) => {
			const { app } = window;
			if (!app) throw new Error("the frontend is not loaded");
			const node = app.rootGraph.getNodeById(id);
			if (!node) throw new Error(`no node ${id}`);
			const output = { bcv_speech_edit: [payload] };
			app.nodeOutputs = { ...app.nodeOutputs, [String(id)]: output };
			node.onExecuted?.(output);
		},
		[id, PAYLOAD] as const,
	);
	await comfy.settle();
}

// Whether the node shows its `edits` widget nowhere: hidden on the node canvas, no element in Vue nodes.
function editsHidden(comfy: Comfy, id: NodeId): Promise<boolean> {
	return comfy.page.evaluate((id) => {
		const w = window.app?.rootGraph.getNodeById(id)?.widgets?.find((x) => x.name === "edits");
		if (!w) throw new Error(`node ${id} has no edits widget`);
		return w.hidden === true && !document.querySelector(`[data-node-id="${id}"] [data-widget-name="edits"]`);
	}, id);
}

// Where the view draws: a time's x, the chips' and the tabs' rows.
async function layout(comfy: Comfy, id: NodeId) {
	const { box } = await playerArea(comfy, id, "preview");
	const viewH = box.h - CHIP_H - TAB_H;
	return {
		x: (t: number) => box.x + (t / SPEECH_SECONDS) * box.w,
		chips: box.y + viewH + CHIP_H / 2,
		tabs: box.y + viewH + CHIP_H + TAB_H / 2,
	};
}

test("an edit is picked on the words and a take on its tab", async ({ comfy }) => {
	await recordText(comfy);
	const id = await comfy.addNode(NODE, [300, 60]);
	expect(await editsHidden(comfy, id), "the edits widget is not shown").toBe(true);

	let since = await pageTime(comfy);
	await showOutput(comfy, id);
	await waitForDrawn(comfy, /^quiet$/, since);
	const at = await layout(comfy, id);
	await comfy.click({ x: at.x(0.9), y: at.chips });
	const box = comfy.page.getByPlaceholder("the new words (empty: delete them)");
	await expect(box).toBeFocused();
	await expect(box).toHaveValue("quiet");
	await comfy.page.keyboard.type("bright");
	await comfy.page.keyboard.press("Enter");
	await comfy.settle();
	await expect(box).toHaveCount(0);
	await expect.poll(() => widgetValue(comfy, id, "edits")).toBe(edits(1));

	since = await pageTime(comfy);
	await comfy.click({ x: at.x(LINE.start_s) + TAB_W + 2 + TAB_W / 2, y: at.tabs });
	await expect.poll(() => widgetValue(comfy, id, "edits")).toBe(edits(2));
	await waitForDrawn(comfy, /^take 2$/, since);

	// each write is a step of the undo history
	await comfy.undo();
	await expect.poll(() => widgetValue(comfy, id, "edits")).toBe(edits(1));
});

test("a line target_text edits takes its take alone", async ({ comfy }) => {
	await recordText(comfy);
	const id = await comfy.addNode(NODE, [300, 60]);
	const since = await pageTime(comfy);
	await showOutput(comfy, id);
	await waitForDrawn(comfy, /^quiet$/, since);
	const at = await layout(comfy, id);
	// the run edited line 0 with no entry in `edits` (target_text's): its tab writes the take alone
	await comfy.click({ x: at.x(LINE.start_s) + TAB_W + 2 + TAB_W / 2, y: at.tabs });
	await expect
		.poll(() => widgetValue(comfy, id, "edits"))
		.toBe(JSON.stringify({ version: 1, lines: [{ line_id: 0, take: 2 }] }));
});
