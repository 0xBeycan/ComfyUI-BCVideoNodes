"""nodes/full_clear.py: the hook ComfyUI-BCNodes' full clear calls, in the server's
bc_full_clear_hooks list (the locked contract: a list on PromptServer.instance, created by whichever
pack registers first, of zero-argument callables returning {model name: bytes}), on ComfyUI's own
PromptServer (comfy_runtime's). How the root __init__ registers it as ComfyUI loads the pack runs on
the real server (tests/execution)."""
import types

import pytest
import torch

from full_clear_fakes import full_clear


@pytest.fixture
def server(comfy_runtime, monkeypatch):
    """ComfyUI's PromptServer instance with no hook list, as before the first pack registers; the
    test's list is gone after it."""
    instance = comfy_runtime.server
    monkeypatch.setattr(instance, full_clear.FULL_CLEAR_HOOKS, None, raising=False)
    monkeypatch.delattr(instance, full_clear.FULL_CLEAR_HOOKS)
    return instance


def test_registers_once_creating_the_list_when_first(server):
    hook = full_clear.register_full_clear_hook()
    assert full_clear.FULL_CLEAR_HOOKS == "bc_full_clear_hooks"
    assert server.bc_full_clear_hooks == [hook] and hook is full_clear.drop_cached_models
    full_clear.register_full_clear_hook()
    assert server.bc_full_clear_hooks == [hook]  # idempotent


def test_joins_the_list_another_pack_created(server, monkeypatch):
    def theirs():
        return {}

    monkeypatch.setattr(server, "bc_full_clear_hooks", [theirs], raising=False)
    full_clear.register_full_clear_hook()
    assert server.bc_full_clear_hooks == [theirs, full_clear.drop_cached_models]


def test_no_server_no_hook(monkeypatch):
    monkeypatch.setattr(full_clear, "prompt_server", lambda: None)
    assert full_clear.register_full_clear_hook() is None


def test_the_hook_drops_every_loader(monkeypatch):
    monkeypatch.setattr(full_clear, "_loaded", {"vitpose.safetensors": types.SimpleNamespace(net=torch.nn.Linear(10, 1, bias=False))})
    sam = full_clear.sam3_loaded
    monkeypatch.setitem(sam, "name", "sam.safetensors")
    monkeypatch.setitem(sam, "model", types.SimpleNamespace(model=torch.nn.Linear(20, 1, bias=False)))
    monkeypatch.setitem(sam, "clip", None)
    monkeypatch.setitem(full_clear.kandinsky_loaded, "vae",
                        ("kvae.safetensors", types.SimpleNamespace(module=torch.nn.Linear(30, 1, bias=False))))
    assert full_clear.drop_cached_models() == {"vitpose.safetensors": 40, "sam.safetensors": 80, "kvae.safetensors": 120}
    assert full_clear.drop_cached_models() == {}
