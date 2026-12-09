// Get Video Info (web/js/get_video_info.js): on the classic node canvas the source_ and loaded_ outputs are drawn in
// a colour per group (source amber, loaded sky blue), with a line across the node opening each group and the group's
// name at the left of its first slot, and a saved workflow loads back with them. The Vue nodes renderer draws neither
// (it has no API for it: docs/guide/video-nodes.md, Get Video Info), so there the node is only created, saved and loaded.
import { expect, test } from "./fixtures.ts";
import { pageTime, pixel, recordText, waitForDrawn } from "./video.ts";

const OUTPUTS = [
	"audio",
	"model",
	"resolution",
	"orientation",
	"source_fps",
	"source_frame_count",
	"source_duration",
	"source_width",
	"source_height",
	"loaded_fps",
	"loaded_frame_count",
	"loaded_duration",
	"loaded_width",
	"loaded_height",
];
const GROUPS = [
	{ prefix: "source_", name: "source", color: "#e0a050", rgb: [224, 160, 80] as const },
	{ prefix: "loaded_", name: "loaded", color: "#50b8e0", rgb: [80, 184, 224] as const },
];

test("the source_ and loaded_ outputs: a colour, a line and a name per group on the node canvas", async ({
	comfy,
	renderer,
}) => {
	await recordText(comfy);
	let since = await pageTime(comfy);
	const id = await comfy.addNode("BCVGetVideoInfo", [300, 100]);
	const outputs = () =>
		comfy.page.evaluate((id) => {
			const node = window.app?.rootGraph.getNodeById(id);
			if (!node) throw new Error(`no node ${id}`);
			return node.outputs.map((o) => ({ name: o.name, on: o.color_on ?? null, off: o.color_off ?? null }));
		}, id);
	expect((await outputs()).map((o) => o.name)).toEqual(OUTPUTS);

	if (renderer === "vue") {
		await comfy.saveAndLoad();
		expect((await outputs()).map((o) => o.name)).toEqual(OUTPUTS);
		return;
	}

	// The screen row of the line opening a group: halfway between its first slot and the slot above it.
	const lineRow = (prefix: string) =>
		comfy.page.evaluate(
			([id, prefix]) => {
				const { app } = window;
				const node = app?.rootGraph.getNodeById(id);
				if (!app || !node) throw new Error(`no node ${id}`);
				const i = node.outputs.findIndex((o) => o.name.startsWith(prefix));
				const slotY = (slot: number) => node.getOutputPos(slot)[1] - node.pos[1];
				const origin = app.canvas.canvas.getBoundingClientRect();
				const y = node.pos[1] + Math.round((slotY(i - 1) + slotY(i)) / 2) + app.canvas.ds.offset[1] + origin.top;
				const x = node.pos[0] + node.size[0] / 2 + app.canvas.ds.offset[0] + origin.left;
				return { x, y };
			},
			[id, prefix] as const,
		);

	const expectGroups = async (since: number) => {
		for (const output of await outputs()) {
			const group = GROUPS.find((g) => output.name.startsWith(g.prefix));
			expect({ name: output.name, on: output.on, off: output.off }).toEqual({
				name: output.name,
				on: group?.color ?? null,
				off: group?.color ?? null,
			});
		}
		for (const group of GROUPS) {
			await waitForDrawn(comfy, new RegExp(`^${group.name}$`), since, group.color);
			const row = await lineRow(group.prefix);
			expect(await pixel(comfy, row), `${group.name}'s line`).toEqual(group.rgb);
		}
	};

	await test.step("a new node", () => expectGroups(since));
	await test.step("the workflow saved and loaded back", async () => {
		since = await pageTime(comfy);
		await comfy.saveAndLoad();
		await expectGroups(since);
	});
});
