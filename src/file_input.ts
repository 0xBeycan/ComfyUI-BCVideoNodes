import type { IWidgetOptions, LGraphNode, TWidgetType } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { isRecord, isViewFile, viewUrl, widget, type ViewFile } from "./player.js";

// The file combo of a loader node (Load Video's video, Load Speech's speech_file): the upload of a
// file into input/, a file dropped on the node, a file dragged from the queue or the media assets
// panel, and where the chosen file is. The Prompt Timeline's keyframe lane uses the upload and the
// queue drag too (uploadInput, draggedAsset, assetValue).
//
// A file dragged from the queue or the media assets panel is selected where it is, as the
// frontend's Load Image selects an image dragged from there: the widget gets core's annotated
// file path, "name [output]" for a file of output/, "name [temp]" for one of temp/ (a file of
// input/ keeps its bare name), which the loader resolves inside that folder only. The node claims
// such a drag; without that the canvas takes the drop and opens the workflow the file carries.

// the drag data of an item of the queue or the media assets panel: JSON {filename, subfolder,
// type, media_kind, ...}, as the frontend's own nodes read it
export const ASSET_INFO = "application/x-comfy-asset-info";
// the folders a widget value may name (core's folder_paths.annotated_filepath)
const FOLDERS = ["input", "output", "temp"];

// A loader's file input (installFileInput): widget, the combo's name; kind, the media_kind of the drags it takes
// ("video", "audio"); accept, the file chooser's filter and the MIME prefix of the files a drop takes ("video/*");
// extensions, file name endings a drop also takes (a browser gives some audio files no MIME type); label, the node's
// name in an error; button, the button's text; canvasOnly, the button only on the classic canvas (the Vue nodes
// offer the upload in the combo itself for an input that declares one).
export type FileInputSpec = {
	widget: string;
	kind: string;
	accept: string;
	extensions?: string[];
	label: string;
	button: string;
	canvasOnly?: boolean;
};

// Where a canvasOnly button shows: the classic canvas alone. The frontend's deprecated canvasOnly key stands for
// these surfaces (frontend 1.59.15, deriveWidgetSurfaces: the Vue node and the side panel never).
const CANVAS_ONLY = { canvas: "shown", vueNode: "never", panel: "never" } satisfies IWidgetOptions["surfaces"];

// A node with a file input: whether it has the pack's upload button.
type FileInputNode = LGraphNode & { bcvUpload?: boolean };

// The node hooks chained here, as function properties on a FileInputNode: each original is read apart from its
// object and called on it with apply.
type Hook<F> = F extends (...args: infer A) => infer R ? (this: FileInputNode, ...args: A) => R : never;
type Hooks = { [K in "onNodeCreated" | "onDragOver" | "onDragDrop"]?: Hook<LGraphNode[K]> };

// {filename, subfolder, type} of a widget value, read as core reads it
// (folder_paths.annotated_filepath: a value ending in "[output]", "[input]" or "[temp]" loses that
// and the character before it; input/ without one); null for no value.
export function fileInfo(value: unknown): ViewFile | null {
	if (!value || typeof value !== "string") return null;
	const type = FOLDERS.find((folder) => value.endsWith(`[${folder}]`)) ?? "input";
	const path = value.endsWith(`[${type}]`) ? value.slice(0, -(type.length + 3)) : value;
	const cut = path.lastIndexOf("/");
	return { filename: path.slice(cut + 1), subfolder: cut < 0 ? "" : path.slice(0, cut), type };
}

export function fileUrl(value: unknown) {
	const info = fileInfo(value);
	return info ? viewUrl(info) : null;
}

function notify(summary: string, detail: string) {
	app.extensionManager.toast.error(summary, { description: detail, duration: 6000 });
}

// Adds `value` to the combo's choices when it is not one of them and selects it.
function select(node: LGraphNode, spec: FileInputSpec, value: string) {
	const combo = widget(node, spec.widget);
	if (!combo || !Array.isArray(combo.options.values))
		throw new Error(`${spec.label}: the node has no ${spec.widget} list`);
	const values: unknown[] = combo.options.values;
	// through the setter: the Vue renderer reads the options only from that (frontend 1.59.15
	// src/lib/litegraph/src/widgets/BaseWidget.ts, set options)
	if (!values.includes(value)) combo.options = { ...combo.options, values: [...values, value] };
	combo.value = value;
	combo.callback?.(value);
	// the Vue node renderer repaints a canvas widget of its own only when asked, as it does after
	// a value set in the node
	node.widgets?.forEach((w) => w.triggerDraw?.());
	node.setDirtyCanvas(true, false);
}

// Uploads `file` into input/, in `subfolder` ("" for input/ itself), with the endpoint the
// frontend's own uploads use: its widget value (its path in input/, as core names a file there; a
// name taken by another file gets core's " (n)"), or null after an error toast naming `label`.
export async function uploadInput(file: File, label: string, subfolder = "") {
	const body = new FormData();
	body.append("image", file);
	body.append("type", "input");
	if (subfolder) body.append("subfolder", subfolder);
	const resp = await api.fetchApi("/upload/image", { method: "POST", body });
	if (resp.status !== 200) {
		notify(`${label}: upload failed`, `${file.name}: ${resp.status} ${resp.statusText}`);
		return null;
	}
	const uploaded: unknown = await resp.json();
	if (!isRecord(uploaded) || typeof uploaded.name !== "string" || typeof uploaded.subfolder !== "string")
		throw new Error(`${label}: /upload/image answered ${JSON.stringify(uploaded)}, not { name, subfolder }`);
	const { name, subfolder: folder } = uploaded;
	return folder ? `${folder}/${name}` : name;
}

// Uploads `file` into input/ and selects it.
async function upload(node: LGraphNode, spec: FileInputSpec, file: File) {
	const value = await uploadInput(file, spec.label);
	if (value == null) return false;
	select(node, spec, value);
	return true;
}

// The asset info of a file of the spec's kind (a media_kind) dragged from the queue or the media
// assets panel, or null.
export function draggedAsset(event: DragEvent, spec: Pick<FileInputSpec, "kind">) {
	try {
		const asset: unknown = JSON.parse(event.dataTransfer?.getData(ASSET_INFO) || "null");
		return isViewFile(asset) &&
			asset.filename &&
			asset.media_kind === spec.kind &&
			FOLDERS.includes(asset.type || "input")
			? asset
			: null;
	} catch {
		return null; // not JSON
	}
}

// The widget value of an asset: its path in its folder, annotated outside input/ (as the
// frontend writes it for Load Image).
export function assetValue({ filename, subfolder, type }: ViewFile) {
	const path = subfolder ? `${subfolder}/${filename}` : filename;
	return type && type !== "input" ? `${path} [${type}]` : path;
}

function chooseFile(node: LGraphNode, spec: FileInputSpec) {
	const input = document.createElement("input");
	input.type = "file";
	input.accept = spec.accept;
	input.onchange = () => input.files?.[0] && upload(node, spec, input.files[0]);
	input.click();
}

// Wires a file input into a node type (spec: FileInputSpec).
export function installFileInput(nodeType: { prototype: Hooks }, spec: FileInputSpec) {
	const prefix = spec.accept.replace("*", "");
	const takes = (f: File) =>
		f.type.startsWith(prefix) || (spec.extensions ?? []).some((end) => f.name.toLowerCase().endsWith(end));

	// The upload button after the inputs' widgets (so the saved widget values stay in input
	// order), unless the frontend added its own for this input.
	const onNodeCreated = nodeType.prototype.onNodeCreated;
	nodeType.prototype.onNodeCreated = function (...args) {
		const r = onNodeCreated?.apply(this, args);
		if (!widget(this, "upload")) {
			const button = this.addWidget<TWidgetType, null>("button", spec.button, null, () => chooseFile(this, spec), {
				serialize: false,
				...(spec.canvasOnly ? { surfaces: CANVAS_ONLY } : {}),
			});
			button.serialize = false;
			this.bcvUpload = true;
		}
		return r;
	};

	// A file dropped on the node is uploaded and selected; a file dragged from the queue or the
	// media assets panel is selected where it is. The drag's data can be read only on the drop:
	// the node claims every file or asset drag, and a drop it does not take (another kind) goes on
	// to the canvas.
	const onDragOver = nodeType.prototype.onDragOver;
	nodeType.prototype.onDragOver = function (e, ...rest) {
		const types = e.dataTransfer?.types;
		if (this.bcvUpload && (types?.includes("Files") || types?.includes(ASSET_INFO))) return true;
		return onDragOver?.apply(this, [e, ...rest]) ?? false;
	};
	const onDragDrop = nodeType.prototype.onDragDrop;
	nodeType.prototype.onDragDrop = async function (e, ...rest) {
		if (this.bcvUpload) {
			const file = [...(e.dataTransfer?.files ?? [])].find(takes);
			if (file) return await upload(this, spec, file);
			const asset = draggedAsset(e, spec);
			if (asset) {
				select(this, spec, assetValue(asset));
				return true;
			}
		}
		return (await onDragDrop?.apply(this, [e, ...rest])) ?? false;
	};
}
