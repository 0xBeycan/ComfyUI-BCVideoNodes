// The UI tests' ComfyUI, started by Playwright's webServer (playwright.config.ts): its own port, its own base directory
// in a temporary folder (models, input, output, temp, user) holding the files the pack's tests pick
// (tests/ui/pack.ts), and the checkout the tests run from as its one custom node pack.
// COMFYUI_DIR (default /opt/ComfyUI), UI_TEST_PORT (default 8190).
import { spawn } from "node:child_process";
import { lstatSync, mkdirSync, mkdtempSync, readlinkSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { prepare } from "./pack.ts";
import { packName, packRoot } from "./pack_name.ts";

const comfy = process.env.COMFYUI_DIR ?? "/opt/ComfyUI";
const port = process.env.UI_TEST_PORT ?? "8190";

// ComfyUI loads the pack from COMFYUI_DIR/custom_nodes/<name> (the image adds that folder next to --base-directory's,
// and the dev image and CI link the pack there). The link is made to point at this checkout, so that a second
// checkout of the pack (a git worktree) tests its own files.
const linked = join(comfy, "custom_nodes", packName);
const current = lstatSync(linked, { throwIfNoEntry: false });
if (current && !current.isSymbolicLink())
	throw new Error(`${linked} is a folder: the UI tests load the pack through a link`);
if (!current || resolve(dirname(linked), readlinkSync(linked)) !== packRoot) {
	rmSync(linked, { force: true });
	symlinkSync(packRoot, linked);
}

const base = mkdtempSync(join(tmpdir(), "ui-tests-"));
for (const name of ["custom_nodes", "models", "input", "output", "temp", "user"]) mkdirSync(join(base, name));
await prepare(base);

const server = spawn(
	"python",
	[
		join(comfy, "main.py"),
		"--cpu",
		"--listen",
		"127.0.0.1",
		"--port",
		port,
		"--disable-auto-launch",
		"--base-directory",
		base,
		"--disable-all-custom-nodes",
		"--whitelist-custom-nodes",
		packName,
	],
	{ cwd: comfy, stdio: "inherit" },
);

function stop() {
	server.kill("SIGTERM");
}
process.on("SIGTERM", stop);
process.on("SIGINT", stop);
server.on("exit", (code) => {
	rmSync(base, { recursive: true, force: true });
	process.exit(code ?? 0);
});
