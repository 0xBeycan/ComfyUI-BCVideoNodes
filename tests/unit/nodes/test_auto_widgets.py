"""-1 = auto (the owner's rule): every AV widget whose special value means automatic, from the source,
takes -1 for it, never 0: its range starts there and its tooltip says what -1 does; a widget that is
automatic by default defaults to -1.
An INT one steps by 1: ComfyUI's frontend snaps an INT widget to min + k * step, so a step of 32 from
-1 would turn 960 into 959. The S2V and CoInteract samplers' duration is the Prompt Timeline's."""
import pytest

from names import spec

pytest.importorskip("torch")

# (node, widget) -> (what its tooltip says -1 does, its default)
AUTO = {
    ("BCVAudioMix", "length_s"): ("-1: the speech's length", -1),
    ("BCVRVCConvert", "out_sample_rate"): ("-1: the input's", -1),
    ("BCVLTXFoley", "long_side"): ("-1: the clip's size", 960),  # the Foley LoRA's training size
}


@pytest.mark.parametrize("node_id, widget", sorted(AUTO))
def test_auto_is_minus_1(node_id, widget):
    kind, options = spec(node_id)["required"][widget]
    says, default = AUTO[node_id, widget]
    assert options["min"] == -1 and options["default"] == default
    assert says in options["tooltip"]
    if kind == "INT":
        assert options["step"] == 1
