import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { viewUrl, widget } from "./player.js";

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

// {filename, subfolder, type} of a widget value, read as core reads it
// (folder_paths.annotated_filepath: a value ending in "[output]", "[input]" or "[temp]" loses that
// and the character before it; input/ without one); null for no value.
export function fileInfo(value) {
	if (!value) return null;
	const type = FOLDERS.find((folder) => value.endsWith(`[${folder}]`)) ?? "input";
	const path = value.endsWith(`[${type}]`) ? value.slice(0, -(type.length + 3)) : value;
	const cut = path.lastIndexOf("/");
	return { filename: path.slice(cut + 1), subfolder: cut < 0 ? "" : path.slice(0, cut), type };
}

export function fileUrl(value) {
	const info = fileInfo(value);
	return info ? viewUrl(info) : null;
}

function notify(summary, detail) {
	const toast = app.extensionManager?.toast;
	if (toast?.add) toast.add({ severity: "error", summary, detail, life: 6000 });
	else alert(`${summary}\n${detail}`);
}

// Adds `value` to the combo's choices when it is not one of them and selects it.
function select(node, spec, value) {
	const combo = widget(node, spec.widget);
	if (!combo.options.values.includes(value)) combo.options.values.push(value);
	combo.value = value;
	combo.callback?.(value);
	// the Vue node renderer repaints a canvas widget of its own only when asked, as it does after
	// a value set in the node
	node.widgets.forEach((w) => w.triggerDraw?.());
	node.setDirtyCanvas?.(true, false);
}

// Uploads `file` into input/, in `subfolder` ("" for input/ itself), with the endpoint the
// frontend's own uploads use: its widget value (its path in input/, as core names a file there; a
// name taken by another file gets core's " (n)"), or null after an error toast naming `label`.
export async function uploadInput(file, label, subfolder = "") {
	const body = new FormData();
	body.append("image", file);
	body.append("type", "input");
	if (subfolder) body.append("subfolder", subfolder);
	const resp = await api.fetchApi("/upload/image", { method: "POST", body });
	if (resp.status !== 200) {
		notify(`${label}: upload failed`, `${file.name}: ${resp.status} ${resp.statusText}`);
		return null;
	}
	const { name, subfolder: folder } = await resp.json();
	return folder ? `${folder}/${name}` : name;
}

// Uploads `file` into input/ and selects it.
async function upload(node, spec, file) {
	const value = await uploadInput(file, spec.label);
	if (value == null) return false;
	select(node, spec, value);
	return true;
}

// The asset info of a file of the spec's kind ({kind: a media_kind}) dragged from the queue or the
// media assets panel, or null.
export function draggedAsset(event, spec) {
	try {
		const asset = JSON.parse(event?.dataTransfer?.getData(ASSET_INFO) || "null");
		return asset?.filename && asset.media_kind === spec.kind && FOLDERS.includes(asset.type || "input") ? asset : null;
	} catch {
		return null; // not JSON
	}
}

// The widget value of an asset: its path in its folder, annotated outside input/ (as the
// frontend writes it for Load Image).
export function assetValue({ filename, subfolder, type }) {
	const path = subfolder ? `${subfolder}/${filename}` : filename;
	return type && type !== "input" ? `${path} [${type}]` : path;
}

function chooseFile(node, spec) {
	const input = document.createElement("input");
	input.type = "file";
	input.accept = spec.accept;
	input.onchange = () => input.files?.length && upload(node, spec, input.files[0]);
	input.click();
}

// spec: {widget: the combo's name, kind: the media_kind of the drags it takes ("video", "audio"),
// accept: the file chooser's filter and the MIME prefix of the files a drop takes ("video/*"),
// extensions: file name endings a drop also takes (a browser gives some audio files no MIME
// type), label: the node's name in an error, button: the button's text, canvasOnly: the button
// only on the classic canvas (the Vue nodes offer the upload in the combo itself for an input
// that declares one)}.
export function installFileInput(nodeType, spec) {
	const prefix = spec.accept.replace("*", "");
	const takes = (f) => f.type.startsWith(prefix) || (spec.extensions ?? []).some((end) => f.name.toLowerCase().endsWith(end));

	// The upload button after the inputs' widgets (so the saved widget values stay in input
	// order), unless the frontend added its own for this input.
	const onNodeCreated = nodeType.prototype.onNodeCreated;
	nodeType.prototype.onNodeCreated = function (...args) {
		const r = onNodeCreated?.apply(this, args);
		if (!widget(this, "upload")) {
			const options = { serialize: false, ...(spec.canvasOnly ? { canvasOnly: true } : {}) };
			const button = this.addWidget("button", spec.button, null, () => chooseFile(this, spec), options);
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
	nodeType.prototype.onDragOver = function (e) {
		const types = e?.dataTransfer?.types;
		if (this.bcvUpload && (types?.includes?.("Files") || types?.includes?.(ASSET_INFO))) return true;
		return onDragOver?.apply(this, arguments) ?? false;
	};
	const onDragDrop = nodeType.prototype.onDragDrop;
	nodeType.prototype.onDragDrop = async function (e) {
		if (this.bcvUpload) {
			const file = [...(e?.dataTransfer?.files ?? [])].find(takes);
			if (file) return await upload(this, spec, file);
			const asset = draggedAsset(e, spec);
			if (asset) {
				select(this, spec, assetValue(asset));
				return true;
			}
		}
		return (await onDragDrop?.apply(this, arguments)) ?? false;
	};
}
