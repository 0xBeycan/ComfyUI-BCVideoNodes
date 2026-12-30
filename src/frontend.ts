import type { LGraphNode } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";

// Everything the extensions take from inside ComfyUI's frontend: what it exposes to extensions but does not promise
// to keep (the undo history's own members, the Vue renderer's state, its layout of canvas widgets). An extension
// reaches for none of it itself, so a frontend release that moves one of them is met here, once, for every node that
// uses it, and the frontends that differ are told apart here. The documented hooks (app.registerExtension, a node's
// or a widget's own callbacks) are used where they are needed. Not an extension: it only exports.

// Whether the frontend is `major`.`minor` or newer, from the version it sets on the window (App.vue); false when it
// sets none.
function frontendFrom(major: number, minor: number): boolean {
	const version: unknown = Reflect.get(window, "__COMFYUI_FRONTEND_VERSION__");
	if (typeof version !== "string") return false;
	const [ma = 0, mi = 0] = version.split(".").map(Number);
	return ma > major || (ma === major && mi >= minor);
}

// Whether a canvas widget that is to grow with its node must have no computeSize: under Vue nodes from frontend 1.61,
// which takes a widget with computeSize as a fixed row, drawn and pressed only within its height, and one with
// computeLayoutSize alone as a row that grows. Up to 1.59 the Vue renderer reads computeLayoutSize first, and
// litegraph places a press in the row computeSize gives; the node canvas always reads computeSize first.
export function growsByLayoutSizeAlone(): boolean {
	return LiteGraph.vueNodesMode && frontendFrom(1, 61);
}

// The side of a node's resize corners on the node canvas.
export function resizeCorner(): number {
	return LiteGraph.LGraphNode.resizeHandleSize;
}

// The active workflow's change tracker (the frontend's undo history).
function changeTracker() {
	return app.extensionManager.workflow.activeWorkflow?.changeTracker;
}

// Has the undo history take the graph as it is now, as after a widget's own edit.
export function takeEdit(): void {
	changeTracker()?.captureCanvasState();
}

// Has the undo history act on a key it did not see itself: an undo or a redo when `e` is one.
export function undoOrRedo(e: KeyboardEvent): void {
	void changeTracker()?.undoRedo(e);
}

// Whether `value` is the change tracker's class, with the static member writeAsLoaded reads (comfy.d.ts).
function isTrackerClass(value: unknown): value is ChangeTrackerClass {
	return typeof value === "function" && "graphEqual" in value && typeof value.graphEqual === "function";
}

// Whether the tracker loads a graph, or null when neither place has the flag: a getter of the tracker from frontend
// 1.61 (its own workflow's graph), a static member of its class up to 1.59 (comfy.d.ts).
function isLoadingGraph(tracker: object, Tracker: object): boolean | null {
	for (const owner of [tracker, Tracker]) {
		if ("isLoadingGraph" in owner && typeof owner.isLoadingGraph === "boolean") return owner.isLoadingGraph;
	}
	return null;
}

// Runs `write`, what a server's answer sets on `node`, as part of the state the frontend's change
// tracker holds (frontend 1.59.15, src/scripts/changeTracker.ts). On a mouseup or a key the tracker takes any difference between the
// graph and its current state as an edit: an undo step, the redo history cleared
// (captureCanvasState). An answer lands after the tracker took a state it then changes (the graph as
// opened, afterLoadNewGraph -> reset; a state an undo or a redo restored, updateState; a file
// picked, taken as the menu closed), so the next mouseup marked a workflow just opened as modified,
// and after an undo dropped the redo history. When the graph is the tracker's current state just
// before the writes, that state becomes the graph with them and the history stays as it is (through
// the tracker's own reset() while it is also the initial state: the workflow unmodified since it was
// opened or saved); else the graph holds an edit the tracker has yet to take, and the writes go into
// that step with it. While the tracker loads or restores a graph (isLoadingGraph, _restoringState)
// its current state is not the graph yet: nothing is written and the answer is false, to be asked again.
export function writeAsLoaded(node: LGraphNode, write: () => void): boolean {
	const tracker = changeTracker();
	if (!tracker) {
		write();
		return true;
	}
	const Tracker: unknown = tracker.constructor;
	const loading = isTrackerClass(Tracker) ? isLoadingGraph(tracker, Tracker) : null;
	if (!isTrackerClass(Tracker) || loading === null) {
		throw new Error("[BCVideoNodes] the change tracker has no isLoadingGraph or graphEqual");
	}
	if (tracker._restoringState || loading) return false;
	const graph = app.rootGraph;
	// The graph as the tracker takes it: the serialized graph through the tracker's own clone, a JSON round-trip that
	// drops undefined keys (src/scripts/changeTracker.ts:40-42), so graphEqual compares like with like (a state
	// loaded from a file has none). Typed as its states, as its captureCanvasState casts the same object (:517-519).
	const state = () => {
		// LGraph.serialize is deprecated for asSerialisable, which returns another schema version; the tracker's own
		// captureCanvasState (changeTracker.ts:518) makes the states graphEqual compares with serialize.
		const json: unknown = JSON.parse(JSON.stringify(graph.serialize())); // deprecated-kept: the tracker's states are serialize's
		return json as ComfyWorkflowJSON;
	};
	const before = node.graph?.rootGraph === graph ? state() : null;
	const held = !!before && Tracker.graphEqual(tracker.activeState, before);
	const opened = held && Tracker.graphEqual(tracker.initialState, before);
	write();
	if (!held) return true;
	const after = state();
	if (Tracker.graphEqual(before, after)) return true;
	if (opened) tracker.reset(after);
	else tracker.activeState = after;
	tracker.updateModified();
	return true;
}
