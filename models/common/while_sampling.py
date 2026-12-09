"""A model's methods replaced only while a patcher samples, never as core's object patch.

Core's object patch of a method leaves the module in a reference cycle: a replacement that holds
the module it is set on (a wrapper of its bound method) makes one while it is set, and the restore
core does later (ModelPatcher.unpatch_model, on another patcher's load or an unload) writes back
what comfy.utils.set_attr read before, the module's own bound method, so the module holds itself.
Once ComfyUI drops the model, that module and its weights, in VRAM or RAM, outlive ComfyUI's
record of the loaded model until Python's garbage collector runs, and the next model load sees
that much less free memory (tests/unit/models/test_while_sampling.py).

set_while_sampling puts the replacements in a SAMPLER_SAMPLE wrapper on the patcher, which sets
them on the model (on every device's model under core's multigpu clones) around each sampling call
and leaves each module as it found it after. The replacements a patcher carries are its wrapper's:
a later call, on the patcher or on a clone of it (core's clone copies the wrapper lists, not the
wrappers), installs a new wrapper holding the merged replacements, so the patcher a clone was made
of keeps its own.

comfy.* is imported inside the functions that use it.
"""

# the key of the SAMPLER_SAMPLE wrapper set_while_sampling installs
WHILE_SAMPLING = "bcvideonodes_while_sampling"
_UNSET = object()  # an attribute the module did not hold of its own


class _WhileSampling:
    """The SAMPLER_SAMPLE wrapper: `objects` ({dotted name under the model: object}) set on the
    models the guider samples with while the sampler runs."""

    def __init__(self, objects):
        self.objects = objects

    def __call__(self, executor, guider, *args, **kwargs):
        import comfy.utils

        # the patchers the guider samples with: {device: patcher} under multigpu, else its own
        patchers = guider.model_options.get("multigpu_clones", {None: guider.model_patcher}).values()
        held = []
        try:
            for patcher in patchers:
                for name, value in self.objects.items():
                    module, attribute = comfy.utils.resolve_attr(patcher.model, name)
                    held.append((module, attribute, vars(module).get(attribute, _UNSET)))
                    setattr(module, attribute, value)
            return executor(guider, *args, **kwargs)
        finally:
            for module, attribute, before in reversed(held):
                if before is _UNSET:
                    delattr(module, attribute)
                else:
                    setattr(module, attribute, before)


def replacements(patcher):
    """{dotted name: replacement}: what set_while_sampling has given `patcher` (a copy)."""
    import comfy.patcher_extension

    wrappers = patcher.get_wrappers(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, WHILE_SAMPLING)
    return dict(wrappers[0].objects) if wrappers else {}


def model_object(patcher, name):
    """What `patcher`'s model holds as `name` while it samples: the replacement set_while_sampling
    gave it, else core's get_model_object (another node's object patch, or the model's own
    object). A replacement that wraps the method it replaces wraps this."""
    replaced = replacements(patcher)
    return replaced[name] if name in replaced else patcher.get_model_object(name)


def set_while_sampling(patcher, objects):
    """Sets `objects` ({dotted name under the model: object}, the names core's object patches
    take) on `patcher`'s model while it samples and takes them off after, over the replacements
    `patcher` carries already: a name given again is replaced, a name given None taken off. Each
    module is left as it was found: an attribute it held of its own (another node's object patch)
    put back, one it did not deleted, so its class's method shows again. Under core's multigpu
    clones they go on every device's model, as their copied object patches would."""
    import comfy.patcher_extension

    kind = comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE
    merged = {name: value for name, value in {**replacements(patcher), **objects}.items() if value is not None}
    patcher.remove_wrappers_with_key(kind, WHILE_SAMPLING)
    if merged:
        patcher.add_wrapper_with_key(kind, WHILE_SAMPLING, _WhileSampling(merged))
