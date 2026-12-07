// This pack's part of the UI tests, the one file of tests/ui that is the pack's own: the prefix of its extensions'
// names, which tells the fixture that the pack's web files are loaded, and the files its tests pick, written into the
// test ComfyUI's base directory before it starts (tests/ui/server.ts).

export const extensionPrefix = "BCVideoNodes";

export function prepare(_base: string): Promise<void> {
	return Promise.resolve();
}
