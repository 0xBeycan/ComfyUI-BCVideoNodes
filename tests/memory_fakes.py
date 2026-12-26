"""The `memory` Names the GPU room tests read pack names through (tests/names.py): the room a stage's activations
get beside its weights, ComfyUI's other models freed for it (models/shared/memory.py).

Standard library only at module level.
"""
from names import Names, refs, seams

memory = Names("memory", {
    **refs("models.shared.memory", "free_others", "load_with_room"),
    **seams("models.shared.memory", "make_room"),
})


def record_rooms(monkeypatch):
    """(the loads, the rooms) a run asks for from here on: every model management load_models_gpu call that asks
    core for memory, as (its models, memory_required), and every make_room call, as (its patchers, need); each call
    still runs. A stage that relies on memory_required for its activations makes that room too: the two lists are
    equal."""
    import comfy.model_management as mm

    loads, rooms = [], []
    load, room = mm.load_models_gpu, memory.make_room

    def recorded_load(models, memory_required=0, **kwargs):
        if memory_required:
            loads.append((list(models), memory_required))
        return load(models, memory_required=memory_required, **kwargs)

    def recorded_room(patchers, need):
        rooms.append((list(patchers), need))
        return room(patchers, need)

    monkeypatch.setattr(mm, "load_models_gpu", recorded_load)
    monkeypatch.setattr(memory, "make_room", recorded_room)
    return loads, rooms
