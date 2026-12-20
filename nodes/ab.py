"""The pod A/B experiment switches. A setting that only brings back core's old behaviour, or picks
one of the pack's own candidate variants until a pod run decides, is not a widget: the pod harness
sets it per job, in the node's own entry of the API prompt, as the input `bcv_ab` (KEY), a dict
{switch: value}. ComfyUI never passes an input the node does not declare, but it puts every input
key into the node's cache key, so two jobs that differ only in a switch never share a cached output
(the link stamp, nodes/unused_outputs.py, rides the same way). The node reads its entry through the
hidden PROMPT and UNIQUE_ID inputs (unused_outputs.LINK_INPUTS) and hands the values to its pipeline
as keyword arguments: no globals, no environment variables."""

from ..libs import log

KEY = "bcv_ab"


def _allowed(defaults):
    if not defaults:
        return "this node has no A/B switches"
    return "allowed: " + ", ".join(f"{name} ({type(value).__name__}, default {value!r})" for name, value in defaults.items())


def _accepts(default, value):
    """Whether `value` may set a switch whose default is `default`: the same type, and an int for a
    float switch (JSON writes 2.0 as 2); a bool is never a number here."""
    if isinstance(default, float) and not isinstance(value, bool):
        return isinstance(value, (int, float))
    return type(value) is type(default)


def ab_switches(prompt_graph, unique_id, defaults):
    """`defaults` ({switch: default value}, each a bool, int, float or str) with the values the job
    sets in the node's own entry of `prompt_graph` (the hidden PROMPT), `inputs[KEY]`. No prompt (a
    direct call), no entry or no KEY: the defaults. KEY not a dict, a switch the node does not have or
    a value of another type than its default's raises ValueError naming the allowed switches. Every
    switch the job sets to another value than its default is logged once, as a warning: an
    experiment run never passes for a default one."""
    entry = None if prompt_graph is None or unique_id is None else prompt_graph.get(str(unique_id))
    inputs = entry.get("inputs") if isinstance(entry, dict) else None
    job = inputs.get(KEY) if isinstance(inputs, dict) else None
    switches = dict(defaults)
    if job is None:
        return switches
    if not isinstance(job, dict):
        raise ValueError(f"{KEY} must be a dict {{switch: value}}, found {type(job).__name__} {job!r}; {_allowed(defaults)}.")
    unknown = sorted(name for name in job if name not in defaults)
    if unknown:
        raise ValueError(f"Unknown A/B switch {', '.join(map(repr, unknown))} in {KEY}; {_allowed(defaults)}.")
    for name, value in job.items():
        default = defaults[name]
        if not _accepts(default, value):
            raise ValueError(f"A/B switch {name} takes a {type(default).__name__}, found {type(value).__name__} {value!r}; "
                             f"{_allowed(defaults)}.")
        switches[name] = float(value) if isinstance(default, float) else value
        if switches[name] != default:
            log.warning(f"A/B switch {name}={switches[name]} (pod experiment)")
    return switches
