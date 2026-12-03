"""Binds the pack the way ComfyUI loads it: the repo root imported from its __init__.py as the
package `bcvideonodes`, so the tests import pack code as `bcvideonodes.<module>` and its relative
imports resolve. This is the root __init__'s only execution in a test process: tests/pytest.ini
anchors pytest's rootdir at tests/, so pytest itself never imports the repo root.

Standard library only at module level: tests/test_package.py and tests/libs/test_chunking.py run
with nothing but pytest installed. pytest puts this directory on sys.path, which is how the tests
import names.py and the *_fakes.py modules.

PyAV is imported first when it is installed, as ComfyUI does (its nodes.py imports comfy_api, which
imports av, before any custom node): an opencv-python that bundles its own FFmpeg and x265, loaded
before PyAV, makes PyAV's x265 crash the process at its slow presets.
"""
import importlib.util
import os
import sys

try:
    import av  # noqa: F401
except ImportError:
    pass

# ComfyUI started as `main.py --cpu`, as ComfyUI-BCNodes' runtime tests start it: the tests run the
# same on any machine, and on one without a GPU comfy.model_management does not import otherwise
if importlib.util.find_spec("comfy") is not None:
    import comfy.options

    _argv, sys.argv = sys.argv, ["comfy", "--cpu"]
    comfy.options.enable_args_parsing()
    import comfy.cli_args  # noqa: E402,F401  (parses --cpu here)

    sys.argv = _argv

# a standalone script, run as python tests/test_import_time.py
collect_ignore = ["test_import_time.py"]

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if "bcvideonodes" not in sys.modules:
    _spec = importlib.util.spec_from_file_location("bcvideonodes", os.path.join(PACK, "__init__.py"),
                                                   submodule_search_locations=[PACK])
    _package = importlib.util.module_from_spec(_spec)
    sys.modules["bcvideonodes"] = _package
    _spec.loader.exec_module(_package)
