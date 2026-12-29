"""ComfyUI model folders a loader registers on first use (folder_paths is imported inside the
function, so importing this module registers nothing): models/<name> under ComfyUI's models
directory, plus any extra path a user mapped to the same name."""
import os


def model_folder(name):
    """Registers ComfyUI's models/<name> as the model folder `name` (idempotent) and returns its path."""
    import folder_paths

    path = os.path.join(folder_paths.models_dir, name)
    folder_paths.add_model_folder_path(name, path)
    return path


def find_in_folder(name, *parts):
    """The first existing path of `parts` under any folder registered as `name` (models/<name> first
    registered), or None. Parts that lead out of the folder (an absolute path, a `..` above it) are refused:
    a file name over a link or in an API prompt reaches here unchecked (docs/process/security.md, Untrusted
    input). Checked on the names, not on resolved paths, so a model file that is a symlink stays readable."""
    import folder_paths

    relative = os.path.normpath(os.path.join(*parts))
    if os.path.isabs(relative) or relative == os.pardir or relative.startswith(os.pardir + os.sep):
        raise ValueError(f"{os.path.join(*parts)} leads out of ComfyUI's models/{name} folder; pick a file of its "
                         f"list.")
    model_folder(name)
    for folder in folder_paths.get_folder_paths(name):
        path = os.path.join(folder, *parts)
        if os.path.exists(path):
            return path
    return None
