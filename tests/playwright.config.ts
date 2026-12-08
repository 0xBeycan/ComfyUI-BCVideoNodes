// The UI tests (tests/ui): Playwright's Chromium, headless, on the real frontend of a ComfyUI of the tests' own
// (tests/ui/server.ts), in both renderers: the project "classic" (the node canvas) and "vue" (Vue nodes).
// From the pack's root, in an image with ComfyUI: pnpm test:ui
import { basename, join } from "node:path";
import { defineConfig } from "@playwright/test";
import type { Options } from "./ui/fixtures.ts";

const port = process.env.UI_TEST_PORT ?? "8190";
// The tests' outputs: $TEST_RESULTS_DIR/<the checkout's folder> when it is set (ComfyUI-Docker's dev service sets it to
// its cache volume), else tests/results/ (git-ignored), as tests/conftest.py. pnpm test:ui runs from the pack's root.
const results = process.env.TEST_RESULTS_DIR ? join(process.env.TEST_RESULTS_DIR, basename(process.cwd())) : "results";

export default defineConfig<Options>({
	testDir: "ui",
	outputDir: join(results, "playwright"),
	workers: 1,
	timeout: 120_000,
	reporter: "list",
	use: {
		baseURL: `http://127.0.0.1:${port}`,
		viewport: { width: 1600, height: 1000 },
	},
	webServer: {
		command: "node ui/server.ts",
		url: `http://127.0.0.1:${port}/system_stats`,
		timeout: 240_000,
		reuseExistingServer: false,
		// SIGTERM, not a kill: tests/ui/server.ts stops ComfyUI and removes its temporary base directory.
		gracefulShutdown: { signal: "SIGTERM", timeout: 15_000 },
		stdout: "ignore",
		stderr: "pipe",
	},
	projects: [
		{ name: "classic", use: { renderer: "classic" } },
		{ name: "vue", use: { renderer: "vue" } },
	],
});
