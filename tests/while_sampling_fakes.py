"""The `while_sampling` Names the test bodies read models/common/while_sampling.py through
(tests/names.py), and `sampling`: a body run as core's sampler runs, inside the SAMPLER_SAMPLE
wrappers, where the model's methods the pack replaces are set. Standard library only at module
level, but pytest."""
import types

from names import Names, refs

while_sampling = Names("while_sampling", refs("models.common.while_sampling", "WHILE_SAMPLING", "set_while_sampling",
                                              "replacements", "model_object"))


def sampling(patched, inside, devices=None):
    """``inside()`` run as core's CFGGuider runs its sampler on ``patched`` (comfy/samplers.py
    sample and inner_sample): within the SAMPLER_SAMPLE wrappers the sampling options take from the
    patcher (comfy/sampler_helpers.py prepare_model_patcher), on a guider sampling ``patched``.
    ``devices``, {device: patcher}, are core's multigpu clones, put in the options as
    prepare_model_patcher_multigpu_clones puts them. Core ComfyUI's own functions, where ComfyUI is
    importable; returns what ``inside`` returns."""
    import comfy.model_patcher
    import comfy.patcher_extension
    import comfy.sampler_helpers

    options = comfy.model_patcher.create_model_options_clone(patched.model_options)
    comfy.sampler_helpers.prepare_model_patcher(patched, {}, options)
    if devices:
        options["multigpu_clones"] = devices
    wrappers = comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, options,
                                                        is_model_options=True)
    sampler = types.SimpleNamespace(sample=lambda guider: inside())
    return comfy.patcher_extension.WrapperExecutor.new_class_executor(sampler.sample, sampler, wrappers).execute(
        types.SimpleNamespace(model_patcher=patched, model_options=options))
