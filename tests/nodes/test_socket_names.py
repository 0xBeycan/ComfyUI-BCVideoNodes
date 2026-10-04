"""A socket's name says what it carries: a socket named after one of the pack's types (`speech` for
BCV_SPEECH, `script` for BCV_SCRIPT, ...) carries exactly that type, never another one (an AUDIO named
`speech` reads as a BCV_SPEECH). Checked on every input and output of the audio nodes."""
import re

import pytest

from names import nodes

pytest.importorskip("torch")

AUDIO_CATEGORY = "BCVideoNodes/Audio"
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


AUDIO_NODES = sorted(key for key, cls in nodes.NODE_CLASS_MAPPINGS.items() if cls.CATEGORY == AUDIO_CATEGORY)


def test_the_audio_nodes_are_checked():
    assert {"BCVSeparateAudio", "BCVRVCConvert", "BCVRVCDatasetPrep", "BCVAudioMix", "BCVSpeechRouter"} <= set(AUDIO_NODES)


@pytest.mark.parametrize("node_id", AUDIO_NODES)
def test_a_socket_named_after_a_pack_type_carries_it(node_id):
    wrong = [(direction, name, kind) for direction, name, kind in sockets(nodes.NODE_CLASS_MAPPINGS[node_id])
             if name in NAMED_TYPES and kind != NAMED_TYPES[name]]
    assert not wrong, f"{node_id}: {wrong} (a socket named after a pack type must carry exactly that type)"
