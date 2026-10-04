"""The pod A/B switches (nodes/ab.py): read from the node's own entry of the API prompt, inputs
`bcv_ab`; the defaults when there is nothing to read; unknown switches and wrong value types refused
with the allowed ones named; every non-default switch logged once as a warning. And the reason the
switches ride as an input: ComfyUI's own cache key holds every input key of a node, declared or not."""
import asyncio
import logging
import sys
import types

import pytest

from names import nodes

DEFAULTS = {"solver_carry": True, "film_direct_t": False, "stride": 81, "eta": 0.5, "kernel": "official"}


def prompt(job, node="9"):
    """An API prompt: node `node` carries the job's switches, another node carries none."""
    return {node: {"class_type": "Sampler", "inputs": {"seed": 3, nodes.AB_KEY: job}},
            "4": {"class_type": "Loader", "inputs": {"name": "x"}}}


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and r.name == "BCVideoNodes"]


@pytest.mark.parametrize("graph, unique_id", [(None, None), (None, "9"), ({}, "9"), (prompt({}), None),
                                              ({"9": {"class_type": "Sampler", "inputs": {"seed": 3}}}, "9"),
                                              (prompt({"stride": 80}), "4")])
def test_nothing_to_read_gives_the_defaults(graph, unique_id):
    switches = nodes.ab_switches(graph, unique_id, DEFAULTS)
    assert switches == DEFAULTS and switches is not DEFAULTS


def test_the_job_s_values_override_the_defaults(caplog):
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    switches = nodes.ab_switches(prompt({"solver_carry": False, "stride": 80, "eta": 1}), 9, DEFAULTS)
    assert switches == dict(DEFAULTS, solver_carry=False, stride=80, eta=1.0) and type(switches["eta"]) is float
    assert warnings(caplog) == ["[BCVideoNodes] A/B switch solver_carry=False (pod experiment)",
                                "[BCVideoNodes] A/B switch stride=80 (pod experiment)",
                                "[BCVideoNodes] A/B switch eta=1.0 (pod experiment)"]


def test_a_switch_set_to_its_default_is_not_logged(caplog):
    caplog.set_level(logging.INFO, logger="BCVideoNodes")
    assert nodes.ab_switches(prompt({"kernel": "official", "eta": 0.5}), "9", DEFAULTS) == DEFAULTS
    assert warnings(caplog) == []


def test_an_unknown_switch_is_refused_naming_the_allowed_ones():
    with pytest.raises(ValueError, match=r"Unknown A/B switch 'carry' in bcv_ab; allowed: solver_carry \(bool, default True\), "
                                         r"film_direct_t \(bool, default False\), stride \(int, default 81\), eta \(float, "
                                         r"default 0.5\), kernel \(str, default 'official'\)\."):
        nodes.ab_switches(prompt({"carry": False}), "9", DEFAULTS)
    with pytest.raises(ValueError, match="this node has no A/B switches"):
        nodes.ab_switches(prompt({"carry": False}), "9", {})


@pytest.mark.parametrize("name, value", [("solver_carry", 0), ("solver_carry", "false"), ("stride", 80.0), ("stride", True),
                                         ("eta", True), ("eta", "1"), ("kernel", 1)])
def test_a_value_of_another_type_is_refused(name, value):
    with pytest.raises(ValueError, match=rf"A/B switch {name} takes a {type(DEFAULTS[name]).__name__}, found "
                                         rf"{type(value).__name__}.*allowed: solver_carry"):
        nodes.ab_switches(prompt({name: value}), "9", DEFAULTS)


def test_switches_that_are_not_a_dict_are_refused():
    with pytest.raises(ValueError, match=r"bcv_ab must be a dict \{switch: value\}, found list"):
        nodes.ab_switches(prompt(["solver_carry", False]), "9", DEFAULTS)


def test_the_switches_are_part_of_comfyui_s_cache_key(monkeypatch):
    """ComfyUI's input signature (comfy_execution/caching.py) holds every input of the node's entry,
    an undeclared one included, so two jobs that differ only in a switch never share a cached output."""
    stub = types.ModuleType("nodes")
    stub.NODE_CLASS_MAPPINGS = {"Sampler": type("Sampler", (), {"INPUT_TYPES": classmethod(lambda cls: {"required": {}})}),
                                "Loader": type("Loader", (), {"INPUT_TYPES": classmethod(lambda cls: {"required": {}})})}
    monkeypatch.setitem(sys.modules, "nodes", stub)
    caching = pytest.importorskip("comfy_execution.caching")
    graph = pytest.importorskip("comfy_execution.graph")
    monkeypatch.setattr(caching, "nodes", stub)

    class Unchanged:
        async def get(self, node_id):
            return None

    def key(job):
        keys = caching.CacheKeySetInputSignature(graph.DynamicPrompt(prompt(job)), ["9"], Unchanged())
        asyncio.run(keys.add_keys(["9"]))
        return keys.get_data_key("9")

    assert key({"stride": 80}) == key({"stride": 80}) != key({"stride": 81}) != key({})
