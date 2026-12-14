// The ComfyUI frontend's types for the web extensions and the UI tests. The base is the published
// @comfyorg/comfyui-frontend-types (package.json); this file fills only what it lacks, on top of it. Each fill is the
// signature from ComfyUI_frontend's source at the version the CI image runs (comfyui-frontend-package in its ComfyUI's
// requirements.txt), with the source file and the reason it is here. When the package's version moves, a fill it
// comes to cover is removed (docs/architecture/stack.md, Frontend types).

// The module paths the extensions import: ComfyUI serves the frontend's scripts there; the package does not declare
// them as modules.

// src/scripts/app.ts
declare module "*/scripts/app.js" {
	import type { ComfyApp } from "@comfyorg/comfyui-frontend-types";
	export const app: ComfyApp;
}

// src/scripts/api.ts
declare module "*/scripts/api.js" {
	import type { ComfyApi } from "@comfyorg/comfyui-frontend-types";
	export const api: ComfyApi;
}

// The globals the frontend sets for extensions that the package declares only as optional members of Window.

// src/composables/useGlobalLitegraph.ts: `window.LiteGraph = LiteGraph`, set before any extension loads, so an
// extension's bare `LiteGraph` is always the instance (src/types/index.ts declares only `Window.LiteGraph?`).
declare var LiteGraph: import("@comfyorg/comfyui-frontend-types").LiteGraphGlobal;

// The change tracker's class: the package declares only the instance side (WorkflowChangeTracker), and neither it nor
// the states' type is exported. Load Video reads the static side through the active tracker's constructor, narrowed by
// a check (load_video.ts, isTrackerClass).

// src/platform/workflow/validation/schemas/workflowSchema.ts:693: the tracker's states. The package's own type,
// reached through ComfyApp.loadGraphData's parameter, as the package does not export its name.
type ComfyWorkflowJSON = NonNullable<
	Parameters<import("@comfyorg/comfyui-frontend-types").ComfyApp["loadGraphData"]>[0]
>;

// src/scripts/changeTracker.ts:828 (frontend 1.59.15), :957 (1.61.13): ChangeTracker's static graphEqual. Its
// isLoadingGraph is a static member up to 1.59 (:344) and a getter of each tracker from 1.61 (:426, each workflow has a
// graph of its own): read where it is (load_video.ts, isLoadingGraph).
interface ChangeTrackerClass {
	graphEqual(a: ComfyWorkflowJSON | null | undefined, b: ComfyWorkflowJSON | null | undefined): boolean;
}

// The packages the package imports that are not on npm (the frontend's own workspace packages), or whose published
// version asks for peers the frontend does not use (account-core: firebase 11, zod 3).

// packages/object-info-parser/src/schemas/nodeDefSchema.ts: the output types of its zod schemas, written out
// (`z.infer`). A `z.any()` there is `unknown` here, narrowed by a check where it is read.
// packages/object-info-parser/src/classifiers/nodeSource.ts: NodeBadgeMode.
declare module "@comfyorg/object-info-parser" {
	type ComboOption = string | number;
	type ControlAfterGenerate = boolean | "fixed" | "increment" | "decrement" | "randomize";

	interface RemoteWidgetConfig {
		route: string;
		refresh?: number;
		response_key?: string;
		query_params?: Record<string, string>;
		refresh_button?: boolean;
		control_after_refresh?: "first" | "last";
		timeout?: number;
		max_retries?: number;
	}

	// zBaseInputOptions is .passthrough(): its keys and any other.
	interface BaseInputOptions {
		[key: string]: unknown;
		default?: unknown;
		defaultInput?: boolean;
		display_name?: string;
		forceInput?: boolean;
		tooltip?: string;
		socketless?: boolean;
		hidden?: boolean;
		advanced?: boolean;
		widgetType?: string;
		rawLink?: boolean;
		lazy?: boolean;
	}

	interface IntInputOptions extends BaseInputOptions {
		min?: number;
		max?: number;
		step?: number;
		default?: number | number[];
		display?: "slider" | "number" | "knob" | "gradientslider" | "color";
		control_after_generate?: ControlAfterGenerate;
	}

	interface FloatInputOptions extends BaseInputOptions {
		min?: number;
		max?: number;
		step?: number;
		default?: number | number[];
		display?: "slider" | "number" | "knob" | "gradientslider";
		round?: number | false;
		gradient_stops?: { offset: number; color: [number, number, number] }[];
	}

	interface BooleanInputOptions extends BaseInputOptions {
		label_on?: string;
		label_off?: string;
		default?: boolean;
	}

	interface StringInputOptions extends BaseInputOptions {
		default?: string;
		multiline?: boolean;
		dynamicPrompts?: boolean;
		defaultVal?: string;
		placeholder?: string;
	}

	interface ComboInputOptions extends BaseInputOptions {
		control_after_generate?: ControlAfterGenerate;
		image_upload?: boolean;
		image_folder?: "input" | "output" | "temp";
		allow_batch?: boolean;
		video_upload?: boolean;
		audio_upload?: boolean;
		mesh_upload?: boolean;
		upload_subfolder?: string;
		animated_image_upload?: boolean;
		options?: ComboOption[];
		remote?: RemoteWidgetConfig;
		multi_select?: { placeholder?: string; chip?: boolean };
	}

	// zInputSpecTuple: the type alone, or the type and its options.
	type InputSpecTuple<T, O> = [T] | [T, O?];

	type WidgetInputSpec =
		| InputSpecTuple<"INT", IntInputOptions>
		| InputSpecTuple<"FLOAT", FloatInputOptions>
		| InputSpecTuple<"BOOLEAN", BooleanInputOptions>
		| InputSpecTuple<"STRING", StringInputOptions>
		| InputSpecTuple<ComboOption[], ComboInputOptions>
		| InputSpecTuple<"COMBO", ComboInputOptions>;

	type CustomInputSpec = InputSpecTuple<string, BaseInputOptions>;

	type DynamicGroupFields = Record<string, WidgetInputSpec | CustomInputSpec>;

	interface DynamicGroupOptions extends BaseInputOptions {
		template: { required?: DynamicGroupFields; optional?: DynamicGroupFields };
		min: number;
		max: number;
		group_name?: string;
	}

	type DynamicGroupInputSpec = ["COMFY_DYNAMICGROUP_V3", DynamicGroupOptions];

	export type InputSpec = WidgetInputSpec | DynamicGroupInputSpec | CustomInputSpec;

	interface ComfyInputsSpec {
		required?: Record<string, InputSpec>;
		optional?: Record<string, InputSpec>;
		hidden?: Record<string, unknown>;
	}

	interface PriceBadge {
		engine: "jsonata";
		depends_on: { widgets: { name: string; type: string }[]; inputs: string[]; input_groups: string[] };
		expr: string;
	}

	export interface ComfyNodeDef {
		input?: ComfyInputsSpec;
		output?: (string | ComboOption[])[];
		output_is_list?: boolean[];
		output_name?: string[];
		output_tooltips?: string[];
		output_matchtypes?: (string | undefined)[];
		name: string;
		display_name: string;
		description: string;
		help?: string;
		category: string;
		main_category?: string;
		output_node: boolean;
		python_module: string;
		deprecated?: boolean;
		experimental?: boolean;
		dev_only?: boolean;
		api_node?: boolean;
		input_order?: Record<string, string[]>;
		search_aliases?: string[];
		price_badge?: PriceBadge;
		essentials_category?: string;
		isGlobal?: boolean;
		fallbackWidgetsValuesNames?: string[];
	}

	export enum NodeBadgeMode {
		None = "None",
		ShowAll = "Show all",
		HideBuiltIn = "Hide built-in",
	}
}

// packages/account-core/src/core/billing/telemetry/vocabulary.ts
declare module "@comfyorg/account-core/billing" {
	export type BillingTierKey = "free" | "standard" | "creator" | "pro" | "founder";
	export type BillingCycle = "monthly" | "yearly";
}

// packages/layer-editor/src/mode.ts
declare module "@comfyorg/layer-editor/mode" {
	export type BlendFn =
		| "normal"
		| "multiply"
		| "screen"
		| "overlay"
		| "darken"
		| "lighten"
		| "color-dodge"
		| "color-burn"
		| "hard-light"
		| "soft-light"
		| "difference"
		| "exclusion"
		| "linear-dodge"
		| "linear-burn"
		| "vivid-light"
		| "pin-light"
		| "linear-light"
		| "hard-mix"
		| "subtract"
		| "divide"
		| "grain-extract"
		| "grain-merge"
		| "hue"
		| "saturation"
		| "color"
		| "luminosity";
}

// packages/layer-editor/src/node.ts
declare module "@comfyorg/layer-editor/node" {
	export interface Transform {
		x: number;
		y: number;
		w: number;
		h: number;
		rotation: number;
	}
}

// packages/viewport3d/src/lightInfo/types.ts
declare module "@comfyorg/viewport3d/lightInfo/types" {
	type LightInfoType = "directional" | "point" | "spot";

	interface Vec3 {
		x: number;
		y: number;
		z: number;
	}

	export interface LightInfoEntry {
		type: LightInfoType;
		color: string;
		intensity: number;
		position: Vec3;
		target?: Vec3;
		range?: number;
		innerConeAngle?: number;
		outerConeAngle?: number;
		radius?: number;
		castShadow?: boolean;
	}
}
