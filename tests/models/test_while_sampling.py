"""set_while_sampling (models/common/while_sampling.py), the one way the pack replaces a model's
methods, against core ComfyUI's ModelPatcher, its SAMPLER_SAMPLE wrappers and its model management
(LoadedModel, load_models_gpu), on CPU where ComfyUI is importable:

- every family that replaces methods with it (the S2V patches, on a sampler's clone and on the
  model the S2V loader patched; CoInteract's FFN; Stand-In's self-attention and Prompt Relay's
  cross-attention, through attention.patch_blocks; the Animate adapters' in
  test_animate_model_record.py): once ComfyUI drops the model, still loaded or after an unload,
  every module of it is freed by reference counting, the garbage collector off. Core's object
  patch of a method keeps the module until the collector runs: while it is set, a replacement
  that holds the module; after core's restore, the module's own bound method on it;
- the replacements are on the model while it samples and nowhere else, never object patches, and
  each module is left as it was found (another node's object patch put back);
- a later call replaces or takes off a replacement on its own patcher only, the patcher a clone
  was made of keeping its own, and a replacement that wraps the method wraps what the model holds
  there while it samples (an earlier replacement, else another node's object patch).
"""
import gc
import weakref

import pytest

torch = pytest.importorskip("torch")
cli_args = pytest.importorskip("comfy.cli_args")
pytest.importorskip("comfy.ldm.wan.model")

import comfy.model_management  # noqa: E402
import comfy.utils  # noqa: E402

from cointeract_fakes import checkpoint, ci  # noqa: E402
from s2v_fakes import cpu_options, s2v, tiny_s2v, write_files  # noqa: E402
from stand_in_fakes import lora_blocks, relay, stand_in, tiny_wan  # noqa: E402
from while_sampling_fakes import sampling, while_sampling  # noqa: E402


@pytest.fixture(scope="module")
def s2v_file(tmp_path_factory):
    """The tiny Wan S2V model of tests/s2v_fakes.py as a full S2V file."""
    cli_args.args.disable_xformers = True
    return write_files(str(tmp_path_factory.mktemp("s2v")), tiny_s2v())["full"]


def s2v_loaded(path):
    """The S2V model core's Load Diffusion Model loads from `path`, on the CPU in float32."""
    import comfy.sd

    return comfy.sd.load_diffusion_model(path, model_options=dict(cpu_options(), dtype=torch.float32), disable_dynamic=True)


def s2v_names():
    return [s2v.INJECTOR_FORWARD, s2v.HEAD_FORWARD, s2v.FRAMEPACK_FORWARD, s2v.CONTEXT_FORWARD, s2v.AUDIO_ENCODER_FORWARD]


def block_names(name):
    """`name` ({} for the block index) of both blocks of the tiny models."""
    return [name.format(index) for index in range(2)]


# family: (the model the node was handed, made from the tiny S2V file; its run's one clone patched in place;
# the methods replaced on that clone)
FAMILIES = {
    "s2v": (s2v_loaded, lambda run: s2v.s2v_patched(run), s2v_names),
    "s2v loader": (lambda path: s2v.s2v_patched(s2v_loaded(path)),
                   lambda run: s2v.s2v_patched(run, framepack_rope="temporal", timestep_layout="core"), s2v_names),
    "cointeract": (s2v_loaded, lambda run: ci.cointeract_patched(run, *ci.split(checkpoint(tiny_s2v()))),
                   lambda: block_names(ci.FFN_FORWARD)),
    "stand_in": (lambda path: tiny_wan(), lambda run: stand_in.apply(run, torch.zeros(1, 16, 1, 4, 4), lora_blocks(), 1.0),
                 lambda: block_names("diffusion_model.blocks.{}.self_attn.forward")),
    "prompt_relay": (lambda path: tiny_wan(), lambda run: relay.apply(run, relay.PromptRelay([(1, 3)], 0.1)),
                     lambda: block_names("diffusion_model.blocks.{}.cross_attn.forward")),
}


@pytest.mark.parametrize("unloaded", [False, True], ids=["dropped while loaded", "unloaded, then dropped"])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_dropped_model_is_freed_without_the_garbage_collector(family, unloaded, s2v_file):
    """A run (its clone loaded as ComfyUI loads a model, and sampled), then ComfyUI drops the model
    the node was handed, still loaded or after ComfyUI unloaded it for another model: every module
    of it goes with it, and so does ComfyUI's record."""
    make, patch, _ = FAMILIES[family]
    handed = make(s2v_file)
    records = comfy.model_management.current_loaded_models
    before = {id(r) for r in records}
    gc.collect()
    gc.disable()
    try:
        patched = patch(handed.clone())
        comfy.model_management.load_models_gpu([patched])
        sampling(patched, lambda: None)
        modules = {name: weakref.ref(module) for name, module in handed.model.named_modules()}
        del patched  # the run is over: the record follows the clone to the handed model
        if unloaded:  # as free_memory unloads a model and drops its record
            record = next(r for r in records if r.model is handed)
            record.model_unload()
            records.remove(record)
        del handed  # ComfyUI's cache lets the handed model go
        assert [name for name, module in modules.items() if module() is not None] == []
        assert [r for r in records if id(r) not in before] == []
    finally:
        gc.enable()
        records[:] = [r for r in records if id(r) in before]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_replacements_are_on_the_model_only_while_it_samples(family, s2v_file):
    make, patch, names = FAMILIES[family]
    patched = patch(make(s2v_file).clone())
    replaced = while_sampling.replacements(patched)
    assert sorted(replaced) == sorted(names()) and not set(patched.object_patches) & set(replaced)
    patched.patch_model(load_weights=False)  # core sets the object patches as it loads the clone
    try:
        held = [comfy.utils.resolve_attr(patched.model, name) for name in replaced]
        during = sampling(patched, lambda: [vars(module).get(attribute) for module, attribute in held])
        assert during == list(replaced.values())
        assert not any(attribute in vars(module) for module, attribute in held)  # the class's method again
    finally:
        patched.unpatch_model(unpatch_weights=False)


NAME = "diffusion_model.blocks.0.cross_attn.forward"
OTHER = "diffusion_model.blocks.1.cross_attn.forward"


def replaced(*args, **kwargs):
    return "replaced"


def other_node(*args, **kwargs):  # another node's object patch
    return "other node"


def test_a_later_call_replaces_or_takes_off_a_replacement_on_its_own_patcher():
    handed = tiny_wan()
    while_sampling.set_while_sampling(handed, {NAME: replaced, OTHER: replaced})
    clone = handed.clone()
    while_sampling.set_while_sampling(clone, {NAME: other_node, OTHER: None})
    assert while_sampling.replacements(clone) == {NAME: other_node}
    assert while_sampling.replacements(handed) == {NAME: replaced, OTHER: replaced}  # the patcher cloned from keeps its own
    assert len(clone.get_wrappers("sampler_sample", while_sampling.WHILE_SAMPLING)) == 1
    while_sampling.set_while_sampling(clone, {NAME: None})
    assert while_sampling.replacements(clone) == {} and not clone.get_wrappers("sampler_sample", while_sampling.WHILE_SAMPLING)


def test_a_replacement_wraps_what_the_model_holds_while_it_samples():
    patcher = tiny_wan()
    own = patcher.get_model_object(NAME)
    assert while_sampling.model_object(patcher, NAME) == own  # the module's own forward
    patcher.add_object_patch(NAME, other_node)
    assert while_sampling.model_object(patcher, NAME) is other_node
    while_sampling.set_while_sampling(patcher, {NAME: replaced})
    assert while_sampling.model_object(patcher, NAME) is replaced


def test_another_nodes_object_patch_is_put_back_after_sampling():
    patcher = tiny_wan()
    patcher.add_object_patch(NAME, other_node)
    while_sampling.set_while_sampling(patcher, {NAME: replaced})
    module, attribute = comfy.utils.resolve_attr(patcher.model, NAME)
    patcher.patch_model(load_weights=False)
    try:
        assert sampling(patcher, lambda: getattr(module, attribute)()) == "replaced"
        assert vars(module)[attribute] is other_node
    finally:
        patcher.unpatch_model(unpatch_weights=False)
        vars(module).pop(attribute, None)  # core's restore leaves the bound method
