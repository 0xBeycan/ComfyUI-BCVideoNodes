"""ComfyUI's PromptServer, as the pack reaches it: the nodes register their routes and hooks on it,
the samplers send the Prompt Timeline's editor their chunk seams through it."""
import sys


def prompt_server():
    """ComfyUI's PromptServer instance, read from sys.modules, never imported: importing `server`
    would load aiohttp with the package. None outside ComfyUI."""
    return getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
