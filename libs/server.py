"""ComfyUI's PromptServer, as the pack reaches it: the nodes register their routes and hooks on it,
the samplers send the Prompt Timeline's editor their chunk seams through it; and the temp files it serves
to the previews."""
import sys


def prompt_server():
    """ComfyUI's PromptServer instance, read from sys.modules, never imported: importing `server`
    would load aiohttp with the package. None outside ComfyUI."""
    return getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)


def temp_file(prefix, extension):
    """(path, file name) of a new preview file in ComfyUI's temp folder (created when missing), named
    <prefix>.<8 random hex digits>.<extension>. Not a counter: ComfyUI empties temp/ when it starts, so a
    counter gives a run's preview the name, and so the URL, of a preview from before the restart, and the
    frontend, which keeps a file per URL, keeps showing that one."""
    import os
    import uuid

    import folder_paths

    temp = folder_paths.get_temp_directory()
    os.makedirs(temp, exist_ok=True)
    name = f"{prefix}.{uuid.uuid4().hex[:8]}.{extension}"
    return os.path.join(temp, name), name
