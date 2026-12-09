"""What the nodes share: their categories, the widget specs the samplers share, the config built from
a node's widget values and the config node base.

The preprocess nodes (pose, SAM 3.1 mask, face crop, guards) each call one function of
pipelines/ (the pose node also models/common/loader), imported inside the method on first use.
WanAnimate Preprocess calls the individual nodes, so it computes exactly what the chained nodes
compute; the WanAnimate Preprocess Guard runs the two guard groups (pipelines.guard: check_pose,
and check_mask on the final mask) and combines them, which no chain of the Pose Guard and the
Mask Guard reproduces (nodes/preprocess.py).
"""

from ..libs.config_widgets import config_inputs

PREPROCESS = "BCVideoNodes"
VIDEO = "BCVideoNodes/Video"
# the AV nodes' categories: Wan conditioning and the chunk loop; the audio-driven Wan nodes; the
# audio nodes (script, speech, voice, V2A, mix); Stand-In
WAN = "BCVideoNodes/Wan"
WAN_AUDIO = "BCVideoNodes/Wan/Audio"
AUDIO = "BCVideoNodes/Audio"
WAN_STAND_IN = "BCVideoNodes/Wan/Stand-In"

# the sampler widgets the long-video samplers share, one spec each: the same name, meaning, default and tooltip
# on every sampler that has them (the Wan Animate and SCAIL-2 samplers, nodes/sampler.py, and the AV samplers)
CHUNK_SEED = ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Noise seed of the first chunk; seed_mode says which seed each later chunk uses."})
DENOISE = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Below 1.0 the schedule is the last steps of a longer one (steps / denoise), as BasicScheduler builds it. Ignored when sigmas_override is connected."})
# sigmas_override on a sampler of one model, and on one of two (two experts, or a model and model_low)
SIGMAS_OVERRIDE = ("SIGMAS", {"tooltip": "Replaces the internal schedule; scheduler, steps and denoise are then ignored. shift still applies to the model."})
SIGMAS_OVERRIDE_MODELS = ("SIGMAS", {"tooltip": "Replaces the internal schedule; scheduler, steps and denoise are then ignored. shift still applies to the models."})
# where a speech input's speech comes from, after what the node does with it ({what}): the speech inputs' tooltip
SPEECH_SOURCES = ("{what}: from Speech Router, or an outside recording through Load Audio -> (Separate Audio's vocals) "
                  "-> Speech Segments -> speech.")


def _input_files(kind):
    """The files of ComfyUI's input folder whose content type is `kind` ("video", "image", "audio"), sorted."""
    import os

    import folder_paths

    folder = folder_paths.get_input_directory()
    files = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]
    return sorted(folder_paths.filter_files_content_types(files, [kind]))


def _missing_file(name, kind, input_name):
    """None when `name` is a file (of the input folder, or of the folder its annotation names:
    "name [output]", "name [temp]"), else the message ComfyUI shows; no name says that none is chosen
    (`input_name`: the node's input). "" names the input folder itself, which exists."""
    import os

    import folder_paths

    if not name:
        return f"No {kind} file is chosen: choose one in {input_name}'s list or upload one."
    if folder_paths.exists_annotated_filepath(name) and os.path.isfile(folder_paths.get_annotated_filepath(name)):
        return None
    return f"Invalid {kind} file: {name}"


def _chosen_file(name, kind, input_name):
    """The path of the file a loader's file input `name` names (core's annotated file path). A name that is
    not a file stops with _missing_file's message: VALIDATE_INPUTS gets a linked input as None (ComfyUI's
    execution.get_input_data), so a linked value, and null from a workflow saved before a file was chosen,
    are first checked here."""
    import folder_paths

    if missing := _missing_file(name, kind, input_name):
        raise ValueError(missing)
    return folder_paths.get_annotated_filepath(name)


def _annotated_path(name):
    """The path of the file `name` names as core's annotated file path does (Load Image's value): a file
    of ComfyUI's input folder, or of the output or temp folder its annotation names ("name [output]");
    None when `name` leaves that folder: an absolute path, a `..` (refused as core's /view refuses
    them), or a path that resolves outside the folder. A request's file (Load Video's plan route, the
    Prompt Timeline's thumbnails) goes through it."""
    import os

    import folder_paths

    bare, _ = folder_paths.annotated_filepath(name)
    if not bare or bare[0] in "/\\" or os.path.isabs(bare) or ".." in bare:
        return None
    try:
        return folder_paths.get_annotated_filepath(name)  # refuses a path that resolves outside the folder
    except ValueError:
        return None


def _file_changed(name):
    """IS_CHANGED of a node that loads the file `name` (annotated as _missing_file reads it): the
    file's modification time; None when no file is chosen (_chosen_file: the run stops in the node's
    load with the error naming its input)."""
    import os

    import folder_paths

    if name is None:
        return None
    return os.path.getmtime(folder_paths.get_annotated_filepath(name))


def _workflow_metadata(prompt, extra_pnginfo):
    """What a saver writes into its file so that dropping the file on ComfyUI loads the workflow:
    extra_pnginfo's entries (the workflow) and the prompt; None under ComfyUI's --disable-metadata."""
    from comfy.cli_args import args

    if args.disable_metadata:
        return None
    return {**(extra_pnginfo or {}), **({"prompt": prompt} if prompt is not None else {})}


def _config(config_cls, values):
    """`config_cls` built from the widget values that are its fields; the rest are left out."""
    import dataclasses

    names = {f.name for f in dataclasses.fields(config_cls)}
    return config_cls(**{k: v for k, v in values.items() if k in names})


class _ConfigNode:
    """A node that builds a config dataclass from its widgets; the widgets are generated from
    the dataclass, so a new field shows up here without touching this file."""

    FUNCTION = "build"
    CATEGORY = PREPROCESS

    @classmethod
    def _config_class(cls) -> type:
        """The config dataclass; each node names its own, imported on first use (the lazy rule)."""
        raise NotImplementedError(f"{cls.__name__} names no config dataclass: define its _config_class")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": config_inputs(cls._config_class())}

    def build(self, **values):
        return (self._config_class()(**values),)
