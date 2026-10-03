"""The error an optional engine library raises when it is not installed: the pack imports such a
library inside the function that needs it, so a missing one never breaks the pack's import and
fails only the node that needs it, with the command that installs it."""


def missing_package(package, what):
    """The RuntimeError for `what` (a phrase: "the harvest f0 method") needing the pip package
    `package`; raise it from the ImportError."""
    return RuntimeError(f"{what} needs the Python package {package!r}, which is not installed. Install it into "
                        f"ComfyUI's Python: python -m pip install {package}")
