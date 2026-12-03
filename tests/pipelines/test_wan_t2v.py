"""The Wan T2V Sampler's clip (pipelines/wan_t2v.py) on stubbed core nodes: its frames from the duration
and the clock, sampled on the 4k+1 grid from an empty latent by the two experts and cut to the
duration; the decode skipped when images is not linked; Stand-In on both experts only when stand_in
is connected, each expert with its own official file (the download mocked), on the toy Wan trunk; a
Prompt Timeline's blocks on both experts."""
import pytest

from stand_in_fakes import same_blocks, stand_in, stand_in_files, tiny_wan  # noqa: F401  (stand_in_files is a fixture)
from timeline_fakes import chunk_bounds, note, positive_with, server, timeline, timeline_calls  # noqa: F401  (fixtures)
from wan_fakes import PixelVAE, core, wan  # noqa: F401  (core is a fixture)

torch = pytest.importorskip("torch")

WIDTH, HEIGHT = 32, 24  # latent 4 x 3


def run(duration=1.0, high="high", low="low", stand_in=None, decode=True, vae=None, **overrides):
    kwargs = dict(node_name="Test", high_model=high, low_model=low, positive=[["pos", {}]], negative=[["neg", {}]],
                  vae=vae or PixelVAE(), clock=wan.make_clock(16.0, 1, 16.0), width=WIDTH, height=HEIGHT,
                  duration=duration, shift=5.0, sampler_name="euler", scheduler="simple", steps=4, denoise=1.0,
                  split_step=2, cfg=1.0, cfg_low=-1.0, seed=11, stand_in=stand_in, decode=decode)
    kwargs.update(overrides)
    return wan.t2v(**kwargs)


@pytest.mark.parametrize("duration, frames, latents", [(1.0, 16, 5), (5.0, 80, 21), (5.0625, 81, 21), (0.1, 2, 2)])
def test_the_clip_covers_the_duration_on_the_grid_and_is_cut_to_it(core, duration, frames, latents):
    images, latent = run(duration)
    high, low = core.of("SamplerCustom")
    # one chunk from an empty latent: 4k+1 frames, the fewest that hold the duration's
    empty = high["latent_image"]["samples"]
    assert empty.shape == (1, 16, latents, 3, 4) and not empty.any()
    assert latent["samples"].shape == (1, 16, latents, 3, 4)
    assert images.shape == (frames, HEIGHT, WIDTH, 3)
    # T2V: no image conditioning
    assert high["positive"] == [["pos", {}]] and "concat_latent_image" not in high["positive"][0][1]


def test_the_experts_their_split_and_the_seed(core):
    run(denoise=0.75, split_step=3)
    calls = core.of("SamplerCustom")
    assert [call["model"] for call in calls] == [("shifted", "high", 5.0), ("shifted", "low", 5.0)]
    assert [call["noise_seed"] for call in calls] == [11, 11] and [call["add_noise"] for call in calls] == [True, False]
    assert [len(call["sigmas"]) for call in calls] == [4, 2]
    (schedule,) = core.of("BasicScheduler")
    assert schedule["model"] == ("shifted", "high", 5.0) and schedule["denoise"] == 0.75


def test_no_decode_when_images_is_not_wanted(core):
    images, latent = run(decode=False)
    assert core.of("VAEDecode") == [] and images.shape == (0, HEIGHT, WIDTH, 3) and latent["samples"].shape[2] == 5


def test_stand_in_runs_only_when_connected(core, monkeypatch):
    calls = []
    monkeypatch.setattr(wan, "t2v_patched_experts", lambda *args: calls.append(args) or ("high+", "low+"))
    run()
    assert calls == [] and [call["model"][1] for call in core.of("SamplerCustom")] == ["high", "low"]
    vae, identity = PixelVAE(), {"reference": torch.rand(1, 16, 16, 3), "strength": 1.0}
    run(stand_in=identity, vae=vae)
    # on the experts' one clones (the stub ModelSamplingSD3's), in place
    assert calls == [(("shifted", "high", 5.0), ("shifted", "low", 5.0), vae, identity)]
    assert [call["model"] for call in core.of("SamplerCustom")[2:]] == ["high+", "low+"]


def test_stand_in_patches_each_expert_with_its_own_file(core, stand_in_files):
    pytest.importorskip("comfy.ldm.wan.model")
    high, low = tiny_wan(seed=0), tiny_wan(seed=3)
    run(high=high, low=low, stand_in={"reference": torch.rand(1, 16, 16, 3), "strength": 0.5})
    url = "https://huggingface.co/beycanai/video-models/resolve/main/stand_in/"
    assert stand_in_files["calls"] == [(stand_in.FOLDER, stand_in.HIGH, url + stand_in.HIGH),
                                       (stand_in.FOLDER, stand_in.LOW, url + stand_in.LOW)]
    for call, original, filename in zip(core.of("SamplerCustom"), (high, low), (stand_in.HIGH, stand_in.LOW)):
        patched = call["model"]  # ModelSamplingSD3's clone, the expert's one clone, Stand-In on it in place
        state = patched.get_wrappers("diffusion_model", stand_in.KEY)[0].__self__
        assert same_blocks(state.blocks, stand_in_files[filename]) and state.strength == 0.5
        assert patched.parent is original and patched.stub_shift == 5.0
        assert not original.get_wrappers("diffusion_model", stand_in.KEY)


def split_and_cfgs(core):
    return [(len(call["sigmas"]), call["cfg"]) for call in core.of("SamplerCustom")]


def test_split_step_minus_1_is_the_t2v_boundary_and_the_preset_s_2(core):
    run(split_step=2)
    preset = split_and_cfgs(core)
    core.calls.clear()
    run(split_step=-1)
    assert split_and_cfgs(core) == preset == [(3, 1.0), (3, 1.0)]  # the lightx2v preset: 2, the same run
    core.calls.clear()
    # T2V A14B's boundary 0.875: 0.88 is the high expert's, 0.87 the low one's
    run(split_step=-1, sigmas_override=torch.tensor([1.0, 0.88, 0.87, 0.5, 0.0]), cfg=4.0, cfg_low=3.0)
    assert split_and_cfgs(core) == [(3, 4.0), (3, 3.0)]


def test_carry_reaches_the_split(core):
    labels = []

    def labelled(**kwargs):
        labels.append(kwargs["sampler"].label)
        return (kwargs["latent_image"], kwargs["latent_image"])

    core.mappings["SamplerCustom"] = core.node("SamplerCustom", labelled)
    run(sampler_name="wan_unipc")
    run(sampler_name="wan_unipc", solver_carry=False)
    assert labels == ["T2V high", "T2V low", "T2V high", "T2V low (solver restarted)"]


def test_a_timeline_s_blocks_on_both_experts(core, timeline_calls, server, monkeypatch):
    """2.5 s at 16 fps: 40 frames, sampled as 41 (11 latents). Blocks 0-1 s and 1-2.5 s: frames 0, 16, 40,
    latents 0, 5, 11, set before the experts sample; both experts patched with one Prompt Relay, after
    Stand-In; one chunk, so no seam: the editor's old seams are cleared."""
    monkeypatch.setattr(wan, "t2v_patched_experts", lambda *args: ("high+", "low+"))
    positive = positive_with(note((0.0, 1.0, [(1, 2)]), (1.0, 2.5, [(2, 4)])))
    run(2.5, positive=positive, stand_in={"reference": torch.rand(1, 16, 16, 3), "strength": 1.0})
    assert [model for model, _ in timeline_calls] == ["high+", "low+"] and timeline_calls[0][1] is timeline_calls[1][1]
    assert chunk_bounds(core) == [([(0, 5), (5, 11)], 2)]
    assert [call["model"] for call in core.of("SamplerCustom")] == [("relay", "high+"), ("relay", "low+")]
    assert server.sent == [(timeline.CHUNKS_EVENT, {"node": "7", "seconds": []})]
    timeline_calls.clear()
    server.sent.clear()
    run(2.5)
    assert timeline_calls == [] and server.sent == []
