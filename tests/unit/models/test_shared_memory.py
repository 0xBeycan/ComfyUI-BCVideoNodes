"""The room a stage's activations get on the GPU beside its weights (models/shared/memory.py): core's
load_models_gpu(memory_required) under dynamic VRAM never unloads another idle dynamic model, so the room is made
again with core's free_memory as it runs for non-dynamic models, the stage's own models kept. The GPU is a
condition set by replacing model management's get_free_memory and free_memory (the free_memory calls recorded):
the room already there frees nothing, a short GPU frees the others to the room plus the stage's weights still to
come, and off CUDA nothing is read or freed."""
import pytest

from memory_fakes import memory

torch = pytest.importorskip("torch")
mm = pytest.importorskip("comfy.model_management")
model_patcher = pytest.importorskip("comfy.model_patcher")

GIB = 1 << 30
CUDA = torch.device("cuda")


def patcher(n, device=CUDA):
    """A ModelPatcher of n float32 weights that loads on `device`, its weights not moved there yet."""
    return model_patcher.ModelPatcher(torch.nn.Linear(n, 1, bias=False), load_device=device,
                                      offload_device=torch.device("cpu"))


@pytest.fixture
def gpu(monkeypatch):
    """(ours, other, the free_memory calls, the free figure [bytes]): two models ComfyUI holds, the figure model
    management's get_free_memory reads."""
    ours, other = patcher(1000), patcher(10)
    calls, free = [], [0]
    monkeypatch.setattr(mm, "current_loaded_models", [mm.LoadedModel(ours), mm.LoadedModel(other)])
    monkeypatch.setattr(mm, "get_free_memory", lambda dev=None, torch_free_too=False: free[0])
    monkeypatch.setattr(mm, "free_memory", lambda memory_required, device, keep_loaded=(), **kwargs: calls.append(
        (memory_required, device, [loaded.model for loaded in keep_loaded], kwargs)) or [])
    return ours, other, calls, free


def target(need, *patchers):
    """The figure the room needs: core's own target for memory_required (load_models_gpu's extra_mem) plus the
    weights of `patchers` not on the device yet."""
    return (max(mm.minimum_inference_memory(), need + mm.extra_reserved_memory())
            + sum(p.model_size() - p.loaded_size() for p in patchers))


def test_nothing_is_freed_when_the_room_is_there(gpu):
    ours, _, calls, free = gpu
    free[0] = target(2 * GIB, ours)
    memory.make_room([ours], 2 * GIB)
    assert calls == []


def test_a_short_gpu_frees_the_others_and_keeps_ours(gpu):
    ours, _, calls, free = gpu
    free[0] = target(2 * GIB, ours) - 1
    memory.make_room([ours], 2 * GIB)
    assert calls == [(target(2 * GIB, ours), CUDA, [ours], {})]  # for_dynamic left False: idle dynamic models go too


def test_the_weights_still_to_come_count_beside_the_room(gpu):
    ours, _, calls, free = gpu
    assert ours.model_size() > ours.loaded_size()
    free[0] = target(2 * GIB)  # the room alone: the weights not moved in yet would not fit
    memory.make_room([ours], 2 * GIB)
    assert [call[0] for call in calls] == [target(2 * GIB, ours)]


def test_a_small_room_asks_for_core_s_minimum(gpu):
    ours, _, calls, free = gpu
    free[0] = 0
    memory.make_room([ours], 1)
    assert calls[0][0] == mm.minimum_inference_memory() + ours.model_size() - ours.loaded_size()


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_off_cuda_nothing_is_read_or_freed(gpu, monkeypatch, device):
    _, _, calls, _ = gpu
    monkeypatch.setattr(mm, "get_free_memory", lambda *a, **k: pytest.fail("the free figure was read"))
    memory.make_room([patcher(1000, torch.device(device))], 2 * GIB)
    assert calls == []


def test_free_others_frees_to_the_target_with_the_given_models_kept(gpu):
    ours, other, calls, _ = gpu
    memory.free_others(CUDA, [ours], 5 * GIB)
    assert calls == [(5 * GIB, CUDA, [ours], {})]


def test_load_with_room_loads_as_core_then_makes_the_room(monkeypatch):
    ours = patcher(10, torch.device("cpu"))
    seen = []
    monkeypatch.setattr(mm, "load_models_gpu", lambda models, memory_required=0, force_full_load=False: seen.append(
        ("load", models, memory_required, force_full_load)))
    monkeypatch.setattr(memory, "make_room", lambda patchers, need: seen.append(("room", patchers, need)))
    memory.load_with_room([ours], 3 * GIB, force_full_load=True)
    assert seen == [("load", [ours], 3 * GIB, True), ("room", [ours], 3 * GIB)]
