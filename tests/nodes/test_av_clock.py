"""The AV Clock node: its widgets and their defaults, the clock it outputs in both retime chains,
the out_fps output Save Video's fps takes, and the AV categories.
"""
import pytest

from av_fakes import av
from names import spec

WIDGETS = ["gen_fps", "multiplier", "out_fps", "retime"]


def defaults():
    return {name: options[1]["default"] for name, options in spec("BCVAVClock")["required"].items()}


def test_the_widgets():
    required = spec("BCVAVClock")["required"]
    assert list(required) == WIDGETS
    assert defaults() == {"gen_fps": 16.0, "multiplier": 2, "out_fps": 30.0, "retime": "interpolate"}
    assert [required[name][0] for name in WIDGETS[:3]] == ["FLOAT", "INT", "FLOAT"]
    assert required["retime"][0] == list(av.RETIMES) == ["interpolate", "resample"]
    assert all(options[1].get("tooltip") for options in required.values())


def test_the_defaults_make_the_15_fps_clock():
    clock, out_fps = av.BCVAVClock().clock(**defaults())
    assert clock == av.make_clock(16.0, 2, 30.0) and clock["audio_map_fps"] == 15.0
    assert out_fps == 30.0 and isinstance(out_fps, float)


def test_the_resample_chain():
    clock, out_fps = av.BCVAVClock().clock(gen_fps=25.0, multiplier=2, out_fps=30.0, retime="resample")
    assert clock["audio_map_fps"] == 25.0 and clock["retime"] == "resample" and out_fps == 30.0


def test_out_fps_feeds_save_video():
    cls = av.BCVAVClock
    assert cls.RETURN_TYPES == (av.CLOCK_TYPE, "FLOAT") and cls.RETURN_NAMES == ("clock", "out_fps")
    fps = spec("BCVSaveVideo")["required"]["fps"]
    assert fps[0] == "FLOAT"
    out_fps = spec("BCVAVClock")["required"]["out_fps"][1]
    assert fps[1]["min"] <= out_fps["min"] and out_fps["max"] <= fps[1]["max"]


def test_a_wrong_clock_raises():
    with pytest.raises(ValueError, match="retime"):
        av.BCVAVClock().clock(gen_fps=16.0, multiplier=2, out_fps=30.0, retime="relabel")


def test_the_categories():
    assert av.BCVAVClock.CATEGORY == av.VIDEO == "BCVideoNodes/Video"
    assert (av.WAN, av.WAN_AUDIO, av.AUDIO, av.WAN_STAND_IN) == (
        "BCVideoNodes/Wan", "BCVideoNodes/Wan/Audio", "BCVideoNodes/Audio", "BCVideoNodes/Wan/Stand-In")
