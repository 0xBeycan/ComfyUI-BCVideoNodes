// Load Video (web/js/load_video.js), as a user drives it: a file picked in the video list or uploaded with the node's
// button plays in the preview, labelled with what the loader will load; an upload the server refuses shows an error
// naming the file; a new node loads the file as it is (model None, resolution source); resolution offers the chosen
// model's labels;
// an empty force_fps or frame_count shows what it stands for; fps_mode max keeps a video slower than force_fps at its
// own rate, exact repeats frames, and a workflow saved before fps_mode keeps its widget values; frame_count and the
// seconds slider follow each other;
// a value the loader would refuse shows the loader's error over the picture (docs/guide/video-nodes.md, Load Video).
import { expect, test } from "./fixtures.ts";
import { CLIP_COLORS, CLIPS } from "./pack.ts";
import {
	addWanLoadVideo,
	centre,
	comboValues,
	drawnSince,
	expectColor,
	expectNoTopRow,
	pageTime,
	pick,
	playerArea,
	recordText,
	setWidget,
	shownText,
	slide,
	span,
	typeValue,
	waitForDrawn,
	widgetValue,
} from "./video.ts";

const ERROR_COLOR = "#e0b060";
// the labels of the 25-frame clips and of CLIPS.h264Short, as Wan 720p (addWanLoadVideo) loads them
const LABEL = /^1280x720 · 25 frames @ 25 fps$/;
const SHORT_LABEL = /^1280x720 · 13 frames @ 25 fps$/;
const CANNOT_PLAY = /^the browser cannot play this file$/;
// the seconds slider's default (nodes/video_input.py SECONDS_MAX): what a workflow saved before the plan answer holds
const SECONDS_DEFAULT = 86400;

test("a file picked in the list plays in the preview, labelled with what the loader loads", async ({ comfy }) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await addWanLoadVideo(comfy);
	// a new node takes the first file of the input folder
	expect(await widgetValue(comfy, id, "video")).toBe(CLIPS.h264);
	await waitForDrawn(comfy, /^1280x720 · 25 frames @ 25 fps$/, since);

	await test.step("an empty force_fps and frame_count show the source's rate and frames, greyed", async () => {
		await expect.poll(() => shownText(comfy, id, "force_fps")).toEqual({ text: "25", placeholder: true });
		await expect.poll(() => shownText(comfy, id, "frame_count")).toEqual({ text: "25", placeholder: true });
		const prompt = await comfy.apiPrompt();
		expect(prompt[id]?.inputs).toMatchObject({ video: CLIPS.h264, force_fps: "", frame_count: "" });
	});

	await test.step("another file picked: its first frame and its label", async () => {
		since = await pageTime(comfy);
		await pick(comfy, id, "video", CLIPS.h264Audio);
		expect(await widgetValue(comfy, id, "video")).toBe(CLIPS.h264Audio);
		await waitForDrawn(comfy, /^1280x720 · 25 frames @ 25 fps$/, since);
		const area = await playerArea(comfy, id, "preview");
		await expectColor(comfy, () => centre(area.box), CLIP_COLORS[0] ?? [0, 0, 0], "the clip's first frame");
	});
});

test("a new Load Video loads the file as it is: model None, resolution source, None's labels", async ({ comfy }) => {
	await recordText(comfy);
	const since = await pageTime(comfy);
	const id = await comfy.addNode("BCVLoadVideo", [300, 100]);
	expect(await widgetValue(comfy, id, "model")).toBe("None");
	expect(await widgetValue(comfy, id, "resolution")).toBe("source");
	expect(await comboValues(comfy, id, "resolution")).toEqual(["480p", "720p", "1080p", "source"]);
	await waitForDrawn(comfy, /^320x180 · 25 frames @ 25 fps$/, since);
});

test("resolution offers the chosen model's labels and keeps its place on a model change", async ({ comfy }) => {
	await recordText(comfy);
	const id = await addWanLoadVideo(comfy);
	await pick(comfy, id, "video", CLIPS.h264);
	expect(await comboValues(comfy, id, "resolution")).toEqual(["480p", "720p", "source"]);

	const steps: [string, string, string, string[], RegExp][] = [
		["model", "SCAIL", "704p", ["512p", "704p", "source"], /^1280x704 · 25 frames @ 25 fps$/],
		["model", "None", "720p", ["480p", "720p", "1080p", "source"], /^1280x720 · 25 frames @ 25 fps$/],
		["resolution", "1080p", "1080p", ["480p", "720p", "1080p", "source"], /^1920x1080 · 25 frames @ 25 fps$/],
		["model", "Wan", "720p", ["480p", "720p", "source"], /^1280x720 · 25 frames @ 25 fps$/],
		["resolution", "source", "source", ["480p", "720p", "source"], /^320x176 · 25 frames @ 25 fps$/],
		["model", "SCAIL", "source", ["512p", "704p", "source"], /^320x160 · 25 frames @ 25 fps$/],
		["resolution", "512p", "512p", ["512p", "704p", "source"], /^896x512 · 25 frames @ 25 fps$/],
		["orientation", "portrait", "512p", ["512p", "704p", "source"], /^512x896 · 25 frames @ 25 fps$/],
	];
	for (const [name, value, resolution, labels, label] of steps) {
		await test.step(`${name} ${value}: resolution ${resolution} of ${labels.join(", ")}`, async () => {
			const since = await pageTime(comfy);
			await pick(comfy, id, name, value);
			expect(await widgetValue(comfy, id, "resolution")).toBe(resolution);
			expect(await comboValues(comfy, id, "resolution")).toEqual(labels);
			await waitForDrawn(comfy, label, since);
		});
	}

	await test.step("refreshed node definitions keep the model's labels and the chosen one", async () => {
		await comfy.refreshNodeDefinitions();
		expect(await widgetValue(comfy, id, "resolution")).toBe("512p");
		expect(await comboValues(comfy, id, "resolution")).toEqual(["512p", "704p", "source"]);
	});
});

test("the upload button uploads a video into the input folder and selects it", async ({ comfy, renderer }) => {
	await recordText(comfy);
	const id = await addWanLoadVideo(comfy);
	const response = await comfy.page.request.get(`/api/view?filename=${CLIPS.h264}&type=input&subfolder=`);
	expect(response.ok()).toBe(true);
	const name = `upload_${renderer}.mp4`;
	const since = await pageTime(comfy);
	const chooser = comfy.page.waitForEvent("filechooser");
	await comfy.click(centre(await comfy.widgetRect(id, "choose video to upload")));
	await (await chooser).setFiles({ name, mimeType: "video/mp4", buffer: await response.body() });
	await expect.poll(() => widgetValue(comfy, id, "video")).toBe(name);
	expect(await comboValues(comfy, id, "video")).toContain(name);
	await waitForDrawn(comfy, /^1280x720 · 25 frames @ 25 fps$/, since);
	const uploaded = await comfy.page.request.get(`/api/view?filename=${name}&type=input&subfolder=`);
	expect(uploaded.ok(), `${name} is in the input folder`).toBe(true);
});

test("an upload the server refuses shows an error naming the file and keeps the video", async ({ comfy }) => {
	const id = await comfy.addNode("BCVLoadVideo", [300, 100]);
	const response = await comfy.page.request.get(`/api/view?filename=${CLIPS.h264}&type=input&subfolder=`);
	expect(response.ok()).toBe(true);
	// a name outside the input folder: ComfyUI's upload answers 400
	const name = "../refused.mp4";
	const chooser = comfy.page.waitForEvent("filechooser");
	await comfy.click(centre(await comfy.widgetRect(id, "choose video to upload")));
	await (await chooser).setFiles({ name, mimeType: "video/mp4", buffer: await response.body() });
	await expect(comfy.page.getByText("Load Video: upload failed", { exact: true })).toBeVisible();
	await expect(comfy.page.getByText(`${name}: 400 Bad Request`, { exact: true })).toBeVisible();
	expect(await widgetValue(comfy, id, "video")).toBe(CLIPS.h264);
});

test("frame_count and the seconds slider follow each other", async ({ comfy }) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await addWanLoadVideo(comfy);
	await waitForDrawn(comfy, /^1280x720 · 25 frames @ 25 fps$/, since);
	const frames = () => widgetValue(comfy, id, "frame_count");
	const seconds = async () => Number(await widgetValue(comfy, id, "seconds"));
	const expectSpan = async (min: number, max: number) => {
		await expect
			.poll(async () => (await span(comfy, id, "seconds")).max, { message: "the slider's end" })
			.toBeCloseTo(max, 6);
		expect((await span(comfy, id, "seconds")).min, "the slider's start").toBeCloseTo(min, 6);
	};

	await test.step("a typed count is set to the nearest 4n+1, a tie to the smaller, at most the clip's frames", async () => {
		for (const [typed, set] of [
			["10", "9"],
			["11", "9"],
			["12", "13"],
			["999", "25"],
			["13", "13"],
		] as const) {
			since = await pageTime(comfy);
			await typeValue(comfy, id, "frame_count", typed);
			await expect.poll(frames, { message: `${typed} typed` }).toBe(set);
			expect(await seconds()).toBeCloseTo(Number(set) / 25, 6);
			expect(await shownText(comfy, id, "frame_count")).toEqual({ text: set, placeholder: false });
			await waitForDrawn(comfy, new RegExp(`^1280x720 · ${set} frames @ 25 fps$`), since);
		}
	});

	await test.step("the slider sets the nearest count for its duration; at its right end frame_count is empty", async () => {
		await slide(comfy, id, "seconds", 0.5);
		const count = Number(await frames());
		expect((count - 1) % 4, `${count} is 4n+1`).toBe(0);
		expect(count).toBeGreaterThanOrEqual(9);
		expect(count).toBeLessThanOrEqual(17);
		expect(await seconds()).toBeCloseTo(count / 25, 6);
		await slide(comfy, id, "seconds", 1);
		await expect.poll(frames).toBe("");
		expect(await seconds()).toBeCloseTo(1, 6);
		expect(await shownText(comfy, id, "frame_count")).toEqual({ text: "25", placeholder: true });
	});

	await test.step("start_frame moves the slider's span and sets frame_count into it", async () => {
		await typeValue(comfy, id, "frame_count", "25");
		await expect.poll(frames).toBe("25");
		since = await pageTime(comfy);
		await typeValue(comfy, id, "start_frame", "11");
		await expect.poll(frames).toBe("13");
		expect(await seconds()).toBeCloseTo(13 / 25, 6);
		await waitForDrawn(comfy, /^1280x720 · 13 frames @ 25 fps$/, since);
		expect(await shownText(comfy, id, "frame_count")).toEqual({ text: "13", placeholder: false });
		// 15 frames from frame 11, at most 13 by Wan's 4n+1
		await expectSpan(1 / 25, 13 / 25);
		await typeValue(comfy, id, "start_frame", "1");
		await expectSpan(1 / 25, 25 / 25);
	});

	await test.step("the slider's span follows the model's rule while the count stays", async () => {
		await pick(comfy, id, "model", "None");
		await typeValue(comfy, id, "start_frame", "2");
		await typeValue(comfy, id, "frame_count", "9");
		// 24 frames from frame 2: every one under None, at most 21 under Wan
		await expectSpan(1 / 25, 24 / 25);
		await pick(comfy, id, "model", "Wan");
		await expectSpan(1 / 25, 21 / 25);
		expect(await frames()).toBe("9");
		expect(await seconds()).toBeCloseTo(9 / 25, 6);
		await typeValue(comfy, id, "start_frame", "1");
	});

	await test.step("a model change sets the count to the new model's rule", async () => {
		await pick(comfy, id, "model", "None");
		await typeValue(comfy, id, "frame_count", "10");
		await expect.poll(frames).toBe("10");
		since = await pageTime(comfy);
		await pick(comfy, id, "model", "Wan");
		await expect.poll(frames).toBe("9");
		await waitForDrawn(comfy, /^1280x720 · 9 frames @ 25 fps$/, since);
	});

	await test.step("a value that is not a count stays as typed and shows the loader's error", async () => {
		since = await pageTime(comfy);
		await typeValue(comfy, id, "frame_count", "abc");
		// the error drawn: the plan answer, the one thing that would set frame_count, has come
		await waitForDrawn(comfy, /^frame_count must be empty/, since, ERROR_COLOR);
		expect(await frames()).toBe("abc");
	});
});

test("a start_frame past the clip shows the loader's error over the picture", async ({ comfy }) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await addWanLoadVideo(comfy);
	await waitForDrawn(comfy, /^1280x720 · 25 frames @ 25 fps$/, since);
	since = await pageTime(comfy);
	await typeValue(comfy, id, "start_frame", "30");
	await waitForDrawn(comfy, /^start_frame 30 is past the end of/, since, ERROR_COLOR);
});

test("a file the browser cannot play says so", async ({ comfy }) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await addWanLoadVideo(comfy);
	await waitForDrawn(comfy, /^1280x720 · 25 frames @ 25 fps$/, since);
	since = await pageTime(comfy);
	await pick(comfy, id, "video", CLIPS.hevc);
	await waitForDrawn(comfy, /^the browser cannot play this file$/, since);
});

test("after another file is picked, an empty force_fps and frame_count show what they stand for", async ({ comfy }) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await addWanLoadVideo(comfy);
	await waitForDrawn(comfy, LABEL, since);
	for (const [file, label, frames] of [
		[CLIPS.h264Audio, LABEL, "25"],
		[CLIPS.h264Short, SHORT_LABEL, "13"],
	] as const) {
		await test.step(`${file}: force_fps 25, frame_count ${frames}`, async () => {
			since = await pageTime(comfy);
			await pick(comfy, id, "video", file);
			await waitForDrawn(comfy, label, since);
			await expect.poll(() => shownText(comfy, id, "force_fps")).toEqual({ text: "25", placeholder: true });
			await expect.poll(() => shownText(comfy, id, "frame_count")).toEqual({ text: frames, placeholder: true });
		});
	}
});

test("a workflow opened is not modified by the plan answer, which sets the slider", async ({ comfy }) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await addWanLoadVideo(comfy);
	await waitForDrawn(comfy, LABEL, since);
	// saved before the plan answer arrived: the slider at its default
	await setWidget(comfy, id, "seconds", SECONDS_DEFAULT);
	since = await pageTime(comfy);
	await comfy.saveAndLoad();
	await waitForDrawn(comfy, LABEL, since);
	expect(await widgetValue(comfy, id, "seconds"), "the answer sets the slider").toBe(1);
	await comfy.clickEmptyCanvas();
	expect(await comfy.history()).toEqual({ undo: 0, redo: 0, modified: false });
});

test("a file picked and undone: the plan answer adds no step and keeps the redo history", async ({ comfy }) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await addWanLoadVideo(comfy);
	await waitForDrawn(comfy, LABEL, since);
	since = await pageTime(comfy);
	await pick(comfy, id, "video", CLIPS.h264Short);
	await waitForDrawn(comfy, SHORT_LABEL, since);
	await comfy.clickEmptyCanvas();

	since = await pageTime(comfy);
	await comfy.undo();
	await expect
		.poll(() => widgetValue(comfy, id, "video"), { message: "one undo takes the pick back" })
		.toBe(CLIPS.h264);
	await waitForDrawn(comfy, LABEL, since);
	await comfy.clickEmptyCanvas();
	expect((await comfy.history()).redo, "the pick to redo").toBe(1);

	since = await pageTime(comfy);
	await comfy.redo();
	await expect.poll(() => widgetValue(comfy, id, "video")).toBe(CLIPS.h264Short);
	await waitForDrawn(comfy, SHORT_LABEL, since);
});

test("a file with sound whose picture the browser cannot play says so", async ({ comfy }) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await addWanLoadVideo(comfy);
	await waitForDrawn(comfy, LABEL, since);
	since = await pageTime(comfy);
	await pick(comfy, id, "video", CLIPS.hevcAudio);
	await waitForDrawn(comfy, CANNOT_PLAY, since);
	await expectNoTopRow(comfy, id, "preview");
});

test("a file the browser cannot play keeps its label beside the message", async ({ comfy }) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await addWanLoadVideo(comfy);
	await waitForDrawn(comfy, LABEL, since);
	since = await pageTime(comfy);
	await pick(comfy, id, "video", CLIPS.hevc);
	await waitForDrawn(comfy, CANNOT_PLAY, since);
	// the label drawn with the message, not the last file's drawn before it
	const message = (await drawnSince(comfy, since)).find((d) => CANNOT_PLAY.test(d.text));
	if (!message) throw new Error("the message is not drawn");
	await waitForDrawn(comfy, LABEL, message.at);
});

test("fps_mode max loads a video slower than force_fps at its own rate, exact repeats frames", async ({ comfy }) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await addWanLoadVideo(comfy);
	await waitForDrawn(comfy, LABEL, since);
	expect(await widgetValue(comfy, id, "fps_mode"), "the default").toBe("max");

	await test.step("max, force_fps 50 on the 25 fps clip: its own 25 fps, every frame", async () => {
		since = await pageTime(comfy);
		await typeValue(comfy, id, "force_fps", "50");
		await waitForDrawn(comfy, LABEL, since);
		await expect.poll(async () => (await span(comfy, id, "seconds")).max).toBeCloseTo(1, 6); // 25 frames at 25 fps
	});

	await test.step("exact: 50 fps, frame 0 once then every frame twice (49 frames)", async () => {
		since = await pageTime(comfy);
		await pick(comfy, id, "fps_mode", "exact");
		await waitForDrawn(comfy, /^1280x720 · 49 frames @ 50 fps$/, since);
		await expect.poll(async () => (await span(comfy, id, "seconds")).max).toBeCloseTo(49 / 50, 6);
	});
});

test("a workflow saved before fps_mode keeps its precision and seconds and gets fps_mode max", async ({ comfy }) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await addWanLoadVideo(comfy);
	await waitForDrawn(comfy, LABEL, since);
	since = await pageTime(comfy);
	await typeValue(comfy, id, "frame_count", "13");
	await pick(comfy, id, "precision", "fp32");
	await waitForDrawn(comfy, SHORT_LABEL, since);
	await expect.poll(async () => Number(await widgetValue(comfy, id, "seconds"))).toBeCloseTo(13 / 25, 6);
	since = await pageTime(comfy);
	// the graph as the frontend saved it before fps_mode: the widget values end with precision and seconds
	const values = await comfy.page.evaluate(async (id) => {
		const { app } = window;
		if (!app) throw new Error("the frontend is not loaded");
		const graph = app.rootGraph.serialize(); // deprecated-kept: the graph as the frontend saves it (changeTracker.ts:518)
		const node = graph.nodes.find((n) => String(n.id) === String(id));
		const saved = node?.widgets_values;
		if (!node || !Array.isArray(saved) || saved.at(-1) !== "max")
			throw new Error(`fps_mode is not last: ${JSON.stringify(node ?? graph.nodes.map((n) => n.id))}`);
		node.widgets_values = saved.slice(0, -1);
		app.rootGraph.clear();
		await app.handleFile(new File([JSON.stringify(graph)], "workflow.json", { type: "application/json" }));
		return node.widgets_values;
	}, id);
	await comfy.settle();
	expect(values.slice(-2)).toEqual(["fp32", 13 / 25]);
	await waitForDrawn(comfy, SHORT_LABEL, since);
	expect(await widgetValue(comfy, id, "precision")).toBe("fp32");
	expect(Number(await widgetValue(comfy, id, "seconds"))).toBeCloseTo(13 / 25, 6);
	expect(await widgetValue(comfy, id, "fps_mode")).toBe("max");
	expect(await widgetValue(comfy, id, "frame_count")).toBe("13");
});
