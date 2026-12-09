"""The execution tests' own nodes, as ComfyUI's tests/execution/testing_nodes: loaded by the test server beside the
pack (tests/execution/conftest.py), never by a user's ComfyUI. A node here gives a prompt what no core node gives (a
value of a pack type, a probe of what the pack passes on).

The test pack loads after the pack (its folder comes later in ComfyUI's custom_nodes paths) and adds an on_prompt
handler as it loads: it is the pack loaded after this one that the link stamp has to run after once the server has
started (nodes/unused_outputs.py)."""

import server


def prompt_server():
    """ComfyUI's PromptServer, made before any pack loads. Read by name: PromptServer.__init__ sets the class's
    `instance` at run time, which a type checker does not see."""
    return getattr(server.PromptServer, "instance")


def later_pack(json_data):
    """The on_prompt handler of a pack loaded after the pack under test; changes nothing."""
    return json_data


prompt_server().add_on_prompt_handler(later_pack)


class ServerProbe:
    """What the packs registered on ComfyUI's server, as the history shows it: the on_prompt handlers by name, in the
    order they run, and the full-clear hooks ComfyUI-BCNodes' full clear calls, by qualified name."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    @classmethod
    def IS_CHANGED(cls):
        return float("nan")  # read the server anew on every prompt

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "testing"

    def run(self):
        instance = prompt_server()
        hooks = getattr(instance, "bc_full_clear_hooks", None) or []
        return {"ui": {"on_prompt_handlers": [getattr(h, "__name__", type(h).__name__) for h in instance.on_prompt_handlers],
                       "full_clear_hooks": [hook.__qualname__ for hook in hooks]}}


class VideoInfo:
    """Load Video's video_info as the history shows it: every field but the audio, a tensor."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video_info": ("BCV_VIDEO_INFO",)}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "testing"

    def run(self, video_info):
        return {"ui": {"video_info": [{name: value for name, value in video_info.items() if name != "audio"}]}}


NODE_CLASS_MAPPINGS = {"BCVTestServerProbe": ServerProbe, "BCVTestVideoInfo": VideoInfo}
NODE_DISPLAY_NAME_MAPPINGS = {}
