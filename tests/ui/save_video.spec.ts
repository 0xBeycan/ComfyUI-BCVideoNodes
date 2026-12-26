// Save Video (web/js/save_video.js), as a user drives it: the codec narrows crf, preset and pix_fmt to its values
// and resets them to its defaults while a loaded workflow keeps its own; after a run (core's Empty Image as the
// source) the node plays the file it saved, or says the browser cannot play it (docs/guide/video-nodes.md, Save Video).
// Preview Video plays its temporary file with the same player.
import { expect, test } from "./fixtures.ts";
import {
	centre,
	comboValues,
	expectColor,
	expectNoTopRow,
	imageSource,
	inputIndex,
	pageTime,
	pick,
	playerArea,
	recordText,
	run,
	span,
	typeValue,
	waitForDrawn,
	widgetValue,
} from "./video.ts";

const X264_PRESETS = [
	"ultrafast",
	"superfast",
	"veryfast",
	"faster",
	"fast",
	"medium",
	"slow",
	"slower",
	"veryslow",
	"placebo",
];
const numbers = (count: number) => Array.from({ length: count }, (_, i) => String(i));
const GREEN = [40, 200, 60] as const;

test("the codec narrows crf, preset and pix_fmt to its values and resets them to its defaults", async ({ comfy }) => {
	const id = await comfy.addNode("BCVSaveVideo", [300, 100]);
	const values = async () => ({
		crf: await widgetValue(comfy, id, "crf"),
		preset: await widgetValue(comfy, id, "preset"),
		pix_fmt: await widgetValue(comfy, id, "pix_fmt"),
	});
	expect(await values()).toEqual({ crf: 19, preset: "medium", pix_fmt: "yuv420p" });
	expect(await comboValues(comfy, id, "preset")).toEqual(X264_PRESETS);
	expect(await comboValues(comfy, id, "pix_fmt")).toEqual(["yuv420p", "yuv420p10le", "yuv444p"]);

	const crfSpan = () => span(comfy, id, "crf");
	expect(await crfSpan()).toEqual({ min: 0, max: 51 });
	const codecs: [string, number, { min: number; max: number }, string, string[], string[]][] = [
		["h265-mp4", 22, { min: 0, max: 51 }, "medium", X264_PRESETS, ["yuv420p10le", "yuv420p"]],
		["av1-webm", 23, { min: 1, max: 63 }, "8", numbers(14), ["yuv420p10le", "yuv420p"]],
		["vp9-webm", 20, { min: 0, max: 63 }, "1", numbers(6), ["yuv420p"]],
		["h264-mp4", 19, { min: 0, max: 51 }, "medium", X264_PRESETS, ["yuv420p", "yuv420p10le", "yuv444p"]],
	];
	for (const [codec, crf, crfRange, preset, presets, pixFmts] of codecs) {
		await test.step(`${codec}: crf ${crf} of ${crfRange.min}-${crfRange.max}, preset ${preset}, pix_fmt ${pixFmts[0]}`, async () => {
			await pick(comfy, id, "codec", codec);
			expect(await values()).toEqual({ crf, preset, pix_fmt: pixFmts[0] });
			await expect.poll(crfSpan).toEqual(crfRange);
			expect(await comboValues(comfy, id, "preset")).toEqual(presets);
			expect(await comboValues(comfy, id, "pix_fmt")).toEqual(pixFmts);
		});
	}

	await test.step("crf already at the new codec's default takes the new codec's span", async () => {
		await typeValue(comfy, id, "crf", "23");
		await pick(comfy, id, "codec", "av1-webm");
		expect(await widgetValue(comfy, id, "crf")).toBe(23);
		await expect.poll(crfSpan).toEqual({ min: 1, max: 63 });
	});

	await test.step("a saved workflow loads with its own values, narrowed to its codec", async () => {
		await pick(comfy, id, "codec", "h265-mp4");
		await typeValue(comfy, id, "crf", "30");
		await pick(comfy, id, "preset", "slow");
		await pick(comfy, id, "pix_fmt", "yuv420p");
		expect(await values()).toEqual({ crf: 30, preset: "slow", pix_fmt: "yuv420p" });
		await comfy.saveAndLoad();
		expect(await values()).toEqual({ crf: 30, preset: "slow", pix_fmt: "yuv420p" });
		expect(await comboValues(comfy, id, "preset")).toEqual(X264_PRESETS);
		expect(await comboValues(comfy, id, "pix_fmt")).toEqual(["yuv420p10le", "yuv420p"]);
	});
});

test("a workflow saved with h264-mp4 loads with its codec's values only", async ({ comfy }) => {
	const id = await comfy.addNode("BCVSaveVideo", [300, 100]);
	await comfy.saveAndLoad();
	expect(await widgetValue(comfy, id, "codec")).toBe("h264-mp4");
	await expect.poll(() => span(comfy, id, "crf")).toEqual({ min: 0, max: 51 });
	expect(await comboValues(comfy, id, "preset")).toEqual(X264_PRESETS);
	expect(await comboValues(comfy, id, "pix_fmt")).toEqual(["yuv420p", "yuv420p10le", "yuv444p"]);
});

test("refreshed node definitions keep the codec's values and the widgets' own", async ({ comfy }) => {
	const id = await comfy.addNode("BCVSaveVideo", [300, 100]);
	await pick(comfy, id, "codec", "vp9-webm");
	await pick(comfy, id, "preset", "3");
	await comfy.refreshNodeDefinitions();
	expect(await widgetValue(comfy, id, "preset")).toBe("3");
	await expect.poll(() => span(comfy, id, "crf")).toEqual({ min: 0, max: 63 });
	expect(await comboValues(comfy, id, "preset")).toEqual(numbers(6));
	expect(await comboValues(comfy, id, "pix_fmt")).toEqual(["yuv420p"]);
});

test("after a run the node plays the file it saved", async ({ comfy }) => {
	await recordText(comfy);
	const source = await imageSource(comfy, GREEN, 8, [40, 100]);
	let since = await pageTime(comfy);
	const id = await comfy.addNode("BCVSaveVideo", [400, 100]);
	await waitForDrawn(comfy, /^run the workflow to see the video$/, since);
	await comfy.connect(source, 0, id, await inputIndex(comfy, id, "images"));

	since = await pageTime(comfy);
	const saved = await run(comfy, id);
	expect(saved).toMatchObject({ subfolder: "video", type: "output", fps: 24, frames: 8, audio: false });
	expect(saved.filename).toMatch(/^ComfyUI_\d{5}_\.mp4$/);
	const area = await playerArea(comfy, id, "preview");
	await expectColor(comfy, () => centre(area.box), GREEN, "the saved video's frame");
	await waitForDrawn(comfy, /^0\.00 \/ 0\.33$/, since);
	const file = await comfy.page.request.get(`/api/view?filename=${String(saved.filename)}&subfolder=video&type=output`);
	expect(file.ok(), "the saved file").toBe(true);
});

test("a saved file the browser cannot play says so", async ({ comfy }) => {
	await recordText(comfy);
	const source = await imageSource(comfy, GREEN, 8, [40, 100]);
	const id = await comfy.addNode("BCVSaveVideo", [400, 100]);
	await comfy.connect(source, 0, id, await inputIndex(comfy, id, "images"));
	await pick(comfy, id, "codec", "h265-mp4");
	const since = await pageTime(comfy);
	const saved = await run(comfy, id);
	expect(saved.filename).toMatch(/^ComfyUI_\d{5}_\.mp4$/);
	await waitForDrawn(comfy, /^the browser cannot play this file \(it is saved\)$/, since);
});

test("a saved file with sound whose picture the browser cannot play says so", async ({ comfy }) => {
	await recordText(comfy);
	const source = await imageSource(comfy, GREEN, 8, [40, 100]);
	// core's Empty Audio: a silent track, cut to the video's length
	const sound = await comfy.addNode("EmptyAudio", [40, 400]);
	const id = await comfy.addNode("BCVSaveVideo", [400, 100]);
	await comfy.connect(source, 0, id, await inputIndex(comfy, id, "images"));
	await comfy.connect(sound, 0, id, await inputIndex(comfy, id, "audio"));
	await pick(comfy, id, "codec", "h265-mp4");
	const since = await pageTime(comfy);
	const saved = await run(comfy, id);
	expect(saved).toMatchObject({ audio: true });
	await waitForDrawn(comfy, /^the browser cannot play this file \(it is saved\)$/, since);
	await expectNoTopRow(comfy, id, "preview");
});

test("Preview Video plays the temporary file it wrote", async ({ comfy }) => {
	await recordText(comfy);
	const source = await imageSource(comfy, GREEN, 8, [40, 100]);
	let since = await pageTime(comfy);
	const id = await comfy.addNode("BCVPreviewVideo", [400, 100]);
	await waitForDrawn(comfy, /^run the workflow to see the video$/, since);
	await comfy.connect(source, 0, id, await inputIndex(comfy, id, "images"));

	since = await pageTime(comfy);
	const written = await run(comfy, id);
	expect(written).toMatchObject({ subfolder: "", type: "temp", fps: 24, frames: 8, audio: false });
	expect(written.filename).toMatch(/^bcv\.preview\.[0-9a-f]{8}\.mp4$/);
	const area = await playerArea(comfy, id, "preview");
	await expectColor(comfy, () => centre(area.box), GREEN, "the preview's frame");
	await waitForDrawn(comfy, /^0\.00 \/ 0\.33$/, since);
});
