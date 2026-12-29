// The pack's player (web/js/player.js), driven through Load Video, whose preview needs no run: nothing plays until
// asked; the play button and a click on the picture play and pause; a press on the seek bar seeks, a drag along it
// scrubs and the clip plays on after it when it was playing; the loupe shows the pixels at the pointer at 1:1; the ⛶
// button opens the fullscreen viewer, with its keys, zoom, frame steps, loupe and mute, and closing it leaves the
// node playing or paused as it was (docs/guide/video-nodes.md, the opening section). Save Video and the Video Comparer use
// the same player: their specs open it on a run's output.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { CLIP_COLORS, CLIPS } from "./pack.ts";
import {
	addWanLoadVideo,
	canvasPixel,
	centre,
	drawnSince,
	expectColor,
	near,
	pageTime,
	pick,
	pixel,
	playerArea,
	recordText,
	type Rgb,
	waitForDrawn,
} from "./video.ts";

const color = (i: number): Rgb => CLIP_COLORS[i] ?? [0, 0, 0];
const BLACK = [0, 0, 0] as const;
// the time the node's top row shows: the playhead over the loaded range
const TIME = /^\d\.\d\d \/ 1\.00$/;

// A Load Video node (Wan 720p) showing the clip with sound, its label drawn.
async function loadVideo(comfy: Comfy): Promise<NodeId> {
	await recordText(comfy);
	let since = await pageTime(comfy);
	// below the app's top bars: at y 40 the node's title lies under the workflow tabs, which take a click on it
	const id = await addWanLoadVideo(comfy);
	await waitForDrawn(comfy, /^1280x720 · 25 frames @ 25 fps$/, since);
	since = await pageTime(comfy);
	await pick(comfy, id, "video", CLIPS.h264Audio);
	await waitForDrawn(comfy, /^1280x720 · 25 frames @ 25 fps$/, since);
	return id;
}

// The times the top row draws from `since` on.
const times = async (comfy: Comfy, since: number) =>
	(await drawnSince(comfy, since)).map((d) => d.text).filter((t) => TIME.test(t));

// Whether the clip plays: the picture changes colour within its 1 s loop.
async function expectPlaying(comfy: Comfy, at: () => Promise<{ x: number; y: number }>) {
	const first = await pixel(comfy, await at());
	await expect
		.poll(async () => near(await pixel(comfy, await at()), first), { message: "the picture moves", timeout: 10_000 })
		.toBe(false);
}

// Whether the clip is paused: neither the picture nor the time changes for 800 ms.
async function expectPaused(comfy: Comfy, at: () => Promise<{ x: number; y: number }>) {
	await comfy.settle();
	const since = await pageTime(comfy);
	const first = await pixel(comfy, await at());
	// the window of an absence: a paused clip draws nothing new, so there is nothing to wait for
	await comfy.page.waitForTimeout(800);
	expect(near(await pixel(comfy, await at()), first, 2), "the picture stays").toBe(true);
	expect(new Set(await times(comfy, since)).size, "the time stays").toBeLessThanOrEqual(1);
}

test("the play bar: play and pause, a click on the picture, seek and scrub", async ({ comfy }) => {
	const id = await loadVideo(comfy);
	const area = await playerArea(comfy, id, "preview");
	const picture = () => Promise.resolve(centre(area.box));

	await test.step("nothing plays until asked", async () => {
		await expectPaused(comfy, picture);
		await expectColor(comfy, picture, color(0), "the first frame");
	});

	await test.step("the play button plays the clip and pauses it", async () => {
		const since = await pageTime(comfy);
		await comfy.click(area.play);
		await expectPlaying(comfy, picture);
		expect(new Set(await times(comfy, since)).size, "the time moves").toBeGreaterThan(1);
		await comfy.click(area.play);
		await expectPaused(comfy, picture);
	});

	await test.step("a click on the picture plays and pauses too", async () => {
		await comfy.click(await picture());
		await expectPlaying(comfy, picture);
		await comfy.click(await picture());
		await expectPaused(comfy, picture);
	});

	await test.step("a press on the seek bar seeks there", async () => {
		let since = await pageTime(comfy);
		await comfy.click(area.seek(0.5));
		await waitForDrawn(comfy, /^0\.(4[6-9]|5[0-4]) \/ 1\.00$/, since);
		await expectColor(comfy, picture, color(2), "the frame at 0.5 s");
		since = await pageTime(comfy);
		await comfy.click(area.seek(0.9));
		await waitForDrawn(comfy, /^0\.(8[6-9]|9[0-4]) \/ 1\.00$/, since);
		await expectColor(comfy, picture, color(4), "the frame at 0.9 s");
		await expectPaused(comfy, picture);
	});

	await test.step("a drag along the seek bar scrubs; the clip plays on after it when it was playing", async () => {
		await comfy.click(area.play);
		await expectPlaying(comfy, picture);
		const from = area.seek(0.1);
		const to = area.seek(0.7);
		await comfy.page.mouse.move(from.x, from.y);
		await comfy.page.mouse.down();
		await comfy.page.mouse.move(to.x, to.y, { steps: 8 });
		await expectColor(comfy, picture, color(3), "the frame at 0.7 s while the bar is held");
		const since = await pageTime(comfy);
		await comfy.page.mouse.up();
		await waitForDrawn(comfy, /^0\.(8\d|9\d) \/ 1\.00$/, since);
		await comfy.click(area.play);
		await expectPaused(comfy, picture);
	});
});

test("the loupe shows the pixels at the pointer at 1:1", async ({ comfy }) => {
	const id = await loadVideo(comfy);
	const area = await playerArea(comfy, id, "preview");
	const loupe = comfy.page.locator('body > canvas[style*="z-index: 10001"]');
	const at = centre(area.box);

	await comfy.click(area.loupe);
	await comfy.page.mouse.move(at.x, at.y, { steps: 4 });
	await expect(loupe).toBeVisible();
	const box = await loupe.boundingBox();
	// 200 x 200 beside the pointer, above and to the right, on whole pixels
	expect(box).toEqual({ x: Math.round(at.x + 24), y: Math.round(at.y - 24 - 200), width: 200, height: 200 });
	// The pointer is over source pixel (160, 90) of the 320 x 180 clip, which is the loupe's (100, 100): its rows
	// above 10 lie above the clip and are black, the rest is the frame's colour.
	await expect.poll(async () => near(await canvasPixel(loupe, 100, 100), color(0))).toBe(true);
	expect(near(await canvasPixel(loupe, 100, 4), BLACK)).toBe(true);
	expect(near(await canvasPixel(loupe, 100, 16), color(0))).toBe(true);

	await comfy.page.mouse.move(at.x, area.play.y, { steps: 4 });
	await expect(loupe, "hidden off the picture").toHaveCount(0);
	await comfy.click(area.loupe);
	await comfy.page.mouse.move(at.x, at.y, { steps: 4 });
	await comfy.settle();
	await expect(loupe, "off").toHaveCount(0);
});

test("the fullscreen viewer: zoom, keys, frame steps, loupe, mute, close", async ({ comfy }) => {
	const id = await loadVideo(comfy);
	const area = await playerArea(comfy, id, "preview");
	const viewer = comfy.page.locator('body > div[style*="z-index: 10000"]');
	const zoom = viewer.locator('span[title^="Wheel"]');
	const frame = viewer.getByText(/^frame \d+ \/ 25$/);
	const play = viewer.getByTitle("Play / pause (Space)");
	const middle = { x: 800, y: 470 };
	// a second node, and Load Video selected, for the keys that would act on the graph
	await comfy.addNode("EmptyImage", [900, 100]);
	await comfy.click(await comfy.titlePoint(id));
	const selected = () => comfy.page.evaluate(() => window.app?.canvas.selectedItems.size);
	expect(await selected(), "Load Video selected by a click on its title").toBe(1);

	await comfy.click(area.fullscreen);
	await expect(viewer).toBeVisible();
	expect(await viewer.boundingBox()).toEqual({ x: 0, y: 0, width: 1600, height: 1000 });

	await test.step("no key reaches the graph while it is open", async () => {
		const graph = () =>
			comfy.page.evaluate(() => {
				const { app } = window;
				if (!app) throw new Error("the frontend is not loaded");
				return {
					nodes: app.rootGraph.nodes.length,
					selected: app.canvas.selectedItems.size,
					// the viewer is one: a modal dialog to the frontend
					dialogs: document.querySelectorAll("[role=dialog]").length,
				};
			});
		expect(await graph()).toEqual({ nodes: 2, selected: 1, dialogs: 1 });
		for (const key of ["Delete", "Backspace", "Control+a", "Control+c", "Control+v", "Control+d", "Control+s", "Tab"]) {
			await comfy.page.keyboard.press(key);
			await comfy.settle();
		}
		expect(await graph()).toEqual({ nodes: 2, selected: 1, dialogs: 1 });
		await expect(viewer).toBeVisible();
	});

	await test.step("it opens at fit on the node's frame, paused", async () => {
		await expect(zoom).toHaveText("fit · 500%");
		await expect(frame).toHaveText("frame 1 / 25");
		await expect(play).toHaveAttribute("data-icon", "play");
		await expectColor(comfy, () => middle, color(0), "the node's frame");
	});

	await test.step("1 is 1:1, 0 is fit, a double-click switches them, the wheel zooms", async () => {
		await comfy.page.keyboard.press("1");
		await expect(zoom).toHaveText("100% (1:1)");
		await comfy.page.keyboard.press("0");
		await expect(zoom).toHaveText("fit · 500%");
		await comfy.page.mouse.dblclick(middle.x, middle.y);
		await expect(zoom).toHaveText("100% (1:1)");
		await comfy.page.mouse.dblclick(middle.x, middle.y);
		await expect(zoom).toHaveText("fit · 500%");
		await comfy.page.mouse.move(middle.x, middle.y);
		await comfy.page.mouse.wheel(0, 100);
		await expect(zoom).toHaveText("409%");
		await comfy.page.keyboard.press("0");
		await expect(zoom).toHaveText("fit · 500%");
	});

	await test.step("Right and Left step one frame", async () => {
		for (let n = 2; n <= 6; n++) {
			await comfy.page.keyboard.press("ArrowRight");
			await expect(frame).toHaveText(`frame ${n} / 25`);
		}
		await expectColor(comfy, () => middle, color(1), "frame 6");
		await comfy.page.keyboard.press("ArrowLeft");
		await expect(frame).toHaveText("frame 5 / 25");
		await expectColor(comfy, () => middle, color(0), "frame 5");
	});

	await test.step("Space plays and pauses", async () => {
		await comfy.page.keyboard.press("Space");
		await expect(play).toHaveAttribute("data-icon", "pause");
		await expect(frame).toHaveCount(0);
		await comfy.page.keyboard.press("Space");
		await expect(play).toHaveAttribute("data-icon", "play");
		await expect(frame).toHaveCount(1);
	});

	await test.step("M turns the loupe on and off", async () => {
		const button = viewer.getByTitle("Loupe: the pixels at the pointer at 1:1 (M)");
		await comfy.page.keyboard.press("m");
		await expect(button).toHaveCSS("background-color", "rgb(74, 144, 226)");
		await comfy.page.mouse.move(middle.x + 5, middle.y + 5);
		await expect(comfy.page.locator('body > canvas[style*="z-index: 10001"]')).toBeVisible();
		await comfy.page.keyboard.press("m");
		await expect(button).toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
		await expect(comfy.page.locator('body > canvas[style*="z-index: 10001"]')).toHaveCount(0);
	});

	await test.step("the clip has sound: the mute button mutes it", async () => {
		const mute = viewer.getByTitle("Mute");
		await expect(mute).toBeVisible();
		await expect(mute).toHaveAttribute("data-icon", "sound");
		await mute.click();
		await expect(mute).toHaveAttribute("data-icon", "muted");
		await mute.click();
		await expect(mute).toHaveAttribute("data-icon", "sound");
	});

	await test.step("Esc closes it; the close button too; the node plays on as the viewer left it", async () => {
		await comfy.page.keyboard.press("Escape");
		await expect(viewer).toHaveCount(0);
		await comfy.click(area.fullscreen);
		await expect(viewer).toBeVisible();
		await comfy.page.keyboard.press("Space");
		await expect(play).toHaveAttribute("data-icon", "pause");
		await viewer.getByTitle("Close (Esc)").click();
		await expect(viewer).toHaveCount(0);
		await expectPlaying(comfy, () => Promise.resolve(centre(area.box)));
		await comfy.click(area.play);
		await expectPaused(comfy, () => Promise.resolve(centre(area.box)));
	});

	await test.step("a clip without sound has no mute button", async () => {
		const since = await pageTime(comfy);
		await pick(comfy, id, "video", CLIPS.h264);
		await waitForDrawn(comfy, /^1280x720 · 25 frames @ 25 fps$/, since);
		await comfy.click(area.fullscreen);
		await expect(viewer).toBeVisible();
		await expect(viewer.getByTitle("Mute")).toBeHidden();
		await comfy.page.keyboard.press("Escape");
		await expect(viewer).toHaveCount(0);
	});
});

test("the fullscreen viewer: undo and redo keys leave the graph as it was", async ({ comfy }) => {
	const id = await loadVideo(comfy);
	const area = await playerArea(comfy, id, "preview");
	const viewer = comfy.page.locator('body > div[style*="z-index: 10000"]');
	// one edit the change tracker takes (a node added, then a click), so that an undo would change the graph
	await comfy.addNode("EmptyImage", [900, 100]);
	await comfy.clickEmptyCanvas();
	const graph = async () => ({
		nodes: await comfy.page.evaluate(() => window.app?.rootGraph.nodes.length),
		history: await comfy.history(),
	});
	const before = await graph();
	expect(before.nodes).toBe(2);
	expect(before.history.undo, "an undo step to take").toBeGreaterThan(0);

	await comfy.click(area.fullscreen);
	await expect(viewer).toBeVisible();
	for (const key of ["Control+z", "Control+y", "Control+Shift+z"]) {
		await comfy.page.keyboard.press(key);
		await comfy.settle();
		expect(await graph(), `${key}: the graph and its history as they were`).toEqual(before);
		await expect(viewer, `${key}: the viewer stays open`).toBeVisible();
	}
	await comfy.page.keyboard.press("Escape");
	await expect(viewer).toHaveCount(0);
});
