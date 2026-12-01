"""A socket's name says what it carries: a socket named after one of the pack's types (`speech` for
BCV_SPEECH, `script` for BCV_SCRIPT, ...) carries exactly that type, never another one (an AUDIO named
`speech` reads as a BCV_SPEECH). Checked on every input and output of the audio nodes."""
import re

import pytest

from names import nodes

pytest.importorskip("torch")

# the socket name each pack type goes by -> that type
NAMED_TYPES = {
    "speech": "BCV_SPEECH",
    "script": "BCV_SCRIPT",
    "clock": "BCV_CLOCK",
    "av_plan": "BCV_AV_PLAN",
    "voice": "BCV_TTS_VOICE",
    "rvc_model": "BCV_RVC_MODEL",
    "dataset": "BCV_RVC_DATASET",
    "hunyuan_foley": "BCV_HUNYUAN_FOLEY",
    "bernini": "BCV_BERNINI",
    "stand_in": "BCV_STAND_IN",
    "keyframes": "BCV_KEYFRAMES",
}


def sockets(cls):
    """(direction, name, type) of every input and output of a node class; an input's numbered slot
    (voice_2) goes by its base name."""
    spec = cls.INPUT_TYPES()
    for group in ("required", "optional"):
        for name, options in spec.get(group, {}).items():
            yield "input", re.sub(r"_\d+$", "", name), options[0]
    for name, kind in zip(cls.RETURN_NAMES, cls.RETURN_TYPES):
        yield "output", name, kind


LOCKED = 22  # the first 22 keys: the locked Animate / SCAIL-2 / video nodes and Kandinsky Video Upscale
NODES = sorted(list(nodes.NODE_CLASS_MAPPINGS)[LOCKED:])


def test_every_av_node_is_checked():
    assert list(nodes.NODE_CLASS_MAPPINGS)[LOCKED] == "BCVAVClock"
    assert {"BCVSeparateAudio", "BCVRVCConvert", "BCVAudioMix", "BCVWanS2VLongVideoSampler",
            "BCVCoInteractLongVideoSampler", "BCVWanT2VSampler"} <= set(NODES)


@pytest.mark.parametrize("node_id", NODES)
def test_a_socket_named_after_a_pack_type_carries_it(node_id):
    wrong = [(direction, name, kind) for direction, name, kind in sockets(nodes.NODE_CLASS_MAPPINGS[node_id])
             if name in NAMED_TYPES and kind != NAMED_TYPES[name]]
    assert not wrong, f"{node_id}: {wrong} (a socket named after a pack type must carry exactly that type)"
