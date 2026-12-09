// The pack's name as ComfyUI loads it: its pyproject.toml [project] name, the folder it is loaded from in
// custom_nodes and the path ComfyUI serves its web files under (/extensions/<name>/).
import { readFileSync } from "node:fs";
import { join } from "node:path";

// The pack's root: this file is tests/ui/pack_name.ts.
export const packRoot = join(import.meta.dirname, "..", "..");

const match = /^name\s*=\s*"([^"]+)"/m.exec(readFileSync(join(packRoot, "pyproject.toml"), "utf8"));
if (!match?.[1]) throw new Error("pyproject.toml names no [project] name");
export const packName: string = match[1];
