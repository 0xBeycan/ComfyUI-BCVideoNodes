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
    registered), or None."""
    import folder_paths

    model_folder(name)
    for folder in folder_paths.get_folder_paths(name):
        path = os.path.join(folder, *parts)
        if os.path.exists(path):
            return path
    return None
