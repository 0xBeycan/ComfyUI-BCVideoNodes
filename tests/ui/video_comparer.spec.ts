// Video Comparer (web/js/video_comparer.js), as a user drives it, with two of core's Empty Image as the clips: before a
// run the node asks for one; after it B (the first input, labelled video_b) fills the node, and while the pointer is
// over the picture A (labelled video_a) is drawn from the left edge up to the pointer, with the A and B tags; clips
// of different length say they were cut; the loupe shows A left of the pointer's pixel and B from it on; quality fast
// plays the same way; one clip alone plays with its tag (docs/guide/video-nodes.md, Video Comparer).
import { expect, test } from "./fixtures.ts";
import {
	canvasPixel,
	centre,
	expectColor,
	imageSource,
	inputIndex,
	near,
	pageTime,
	pick,
	pixel,
	playerArea,
	recordText,
	run,
	waitForDrawn,
} from "./video.ts";

const RED = [220, 40, 40] as const;
const BLUE = [40, 80, 220] as const;
// Empty Image's frames: 64 x 48
const ASPECT = 64 / 48;

test("B fills the node, A is drawn up to the pointer, the loupe splits at the pointer", async ({ comfy }) => {
	await recordText(comfy);
	const a = await imageSource(comfy, RED, 6, [40, 60]);
	const b = await imageSource(comfy, BLUE, 8, [40, 360]);
	let since = await pageTime(comfy);
	const id = await comfy.addNode("BCVVideoComparer", [420, 100]);
	await waitForDrawn(comfy, /^run the workflow to compare$/, since);
	// the first input, labelled video_b, keeps the key video_a (saved workflows keep their links)
	await comfy.connect(b, 0, id, await inputIndex(comfy, id, "video_a"));
	await comfy.connect(a, 0, id, await inputIndex(comfy, id, "video_b"));

	since = await pageTime(comfy);
	const out = await run(comfy, id);
	expect(out).toMatchObject({ sides: ["A", "B"], frames: { A: 6, B: 8 }, fps: 24 });
	expect(out.filename).toMatch(/\.webm$/);
	// the note sits in the top row, cut to the node's width ("… — cut to the shorter clip")
	await waitForDrawn(comfy, /^A 0\.25s · B 0\.33s — cut to the/, since, "#e0b060");

	const area = await playerArea(comfy, id, "comparer");
	// the picture, letterboxed into the box
	const scale = Math.min(area.box.w / ASPECT, area.box.h);
	const picture = {
		x: area.box.x + (area.box.w - scale * ASPECT) / 2,
		y: area.box.y + (area.box.h - scale) / 2,
		w: scale * ASPECT,
		h: scale,
	};
	const at = (fraction: number) => ({ x: picture.x + fraction * picture.w, y: picture.y + picture.h / 2 });

	await test.step("the pointer away from the picture: B fills it", async () => {
		await comfy.page.mouse.move(1300, 900);
		await expectColor(comfy, () => centre(picture), BLUE, "B");
		await expectColor(comfy, () => at(0.1), BLUE, "B at the left edge");
	});

	await test.step("the pointer over the picture: A from the left edge up to it, B after it, the tags", async () => {
		since = await pageTime(comfy);
		await comfy.page.mouse.move(at(0.6).x, at(0.6).y, { steps: 4 });
		await expectColor(comfy, () => at(0.3), RED, "A left of the pointer");
		await expectColor(comfy, () => at(0.85), BLUE, "B right of the pointer");
		await waitForDrawn(comfy, /^A$/, since);
		await waitForDrawn(comfy, /^B$/, since);
	});

	await test.step("the loupe: A left of the pointer's pixel, B from it on", async () => {
		await comfy.click(area.loupe);
		await comfy.page.mouse.move(at(0.5).x, at(0.5).y, { steps: 4 });
		const loupe = comfy.page.locator('body > canvas[style*="z-index: 10001"]');
		await expect(loupe).toBeVisible();
		// 200 source pixels across, the pointer's pixel the first of the right half
		await expect.poll(async () => near(await canvasPixel(loupe, 90, 100), RED)).toBe(true);
		await expect.poll(async () => near(await canvasPixel(loupe, 110, 100), BLUE)).toBe(true);
		await comfy.click(area.loupe);
		await comfy.page.mouse.move(1300, 900);
		await expect(loupe).toHaveCount(0);
	});

	await test.step("the viewer splits at the pointer too", async () => {
		await comfy.click(area.fullscreen);
		const viewer = comfy.page.locator('body > div[style*="z-index: 10000"]');
		await expect(viewer).toBeVisible();
		await comfy.page.mouse.move(800, 480, { steps: 4 });
		await expectColor(comfy, () => ({ x: 600, y: 480 }), RED, "A left of the pointer in the viewer");
		await expectColor(comfy, () => ({ x: 1000, y: 480 }), BLUE, "B right of the pointer in the viewer");
		await comfy.page.keyboard.press("Escape");
		await expect(viewer).toHaveCount(0);
	});

	await test.step("quality fast: an mp4 that plays the same way", async () => {
		await pick(comfy, id, "quality", "fast");
		const fast = await run(comfy, id);
		expect(fast.filename).toMatch(/\.mp4$/);
		await comfy.page.mouse.move(1300, 900);
		await expectColor(comfy, () => centre(picture), BLUE, "B");
		await comfy.page.mouse.move(at(0.6).x, at(0.6).y, { steps: 4 });
		await expectColor(comfy, () => at(0.3), RED, "A left of the pointer");
		await expectColor(comfy, () => at(0.85), BLUE, "B right of the pointer");
	});

	await test.step("one clip alone plays with its tag at the top right", async () => {
		await comfy.disconnect(id, await inputIndex(comfy, id, "video_b"));
		since = await pageTime(comfy);
		const alone = await run(comfy, id);
		expect(alone).toMatchObject({ sides: ["B"] });
		await comfy.page.mouse.move(at(0.6).x, at(0.6).y, { steps: 4 });
		await expectColor(comfy, () => at(0.3), BLUE, "B alone");
		await waitForDrawn(comfy, /^B$/, since);
		expect(near(await pixel(comfy, at(0.85)), BLUE)).toBe(true);
	});
});
