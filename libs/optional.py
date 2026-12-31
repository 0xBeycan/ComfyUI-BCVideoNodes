"""The error a library imported on use raises when it is not installed: the pack imports such a library
(an optional one: a TTS engine's Japanese or Spanish normaliser; or a requirement an install left out: faiss,
Silero VAD, pyloudnorm, zyphra-textnorm, wetext) inside the function that needs it, so a missing one never
breaks the pack's import and fails only the node that needs it, with the command that installs it."""


def missing_package(name, install, error):
    """The ImportError for the optional library `name` (with what needs it: "faiss-cpu (an RVC retrieval
    index)"), the import that failed (`error`) and the command that installs it (`install`); raise it
    from `error`."""
    return ImportError(f"{name} is not installed in ComfyUI's Python ({error}). Install it with: {install}")
