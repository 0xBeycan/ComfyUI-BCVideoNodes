"""Frame Interpolate and Frame Resample (pipelines/frame_resample.py) with core's own frame
interpolation models, RIFE (IFNet) and FILM, built small with seeded random weights in core's
model patcher on the CPU: Frame Interpolate is core FrameInterpolate at the clock's multiplier;
Frame Resample at an integer ratio equals it, and at any ratio copies the whole positions and
interpolates the fractional ones at their fraction, as the model's forward written out gives it;
with the model on the GPU it writes the model's frames into its CPU output."""
import sys

import pytest

from wan_fakes import wan

torch = pytest.importorskip("torch")
model_patcher = pytest.importorskip("comfy.model_patcher")
interpolation = pytest.importorskip("comfy_extras.nodes_frame_interpolation")
ifnet = pytest.importorskip("comfy_extras.frame_interpolation_models.ifnet")
film_net = pytest.importorskip("comfy_extras.frame_interpolation_models.film_net")


def patched(model, device="cpu"):
    torch.manual_seed(0)
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.05)
    return model_patcher.CoreModelPatcher(model.eval(), load_device=torch.device(device), offload_device=torch.device("cpu"))


MODELS = {
    "rife": lambda device="cpu": patched(ifnet.IFNet(head_ch=4, channels=(16, 16, 16, 16, 16)), device),
    "film": lambda device="cpu": patched(film_net.FILMNet(filters=4, flow_convs=(1, 1, 1, 1), flow_filters=(4, 4, 4, 4)),
                                         device),
}


def accelerator():
    """The device ComfyUI loads the model on while the frames it outputs stay on the intermediate device,
    the CPU: this machine's GPU. A machine without one runs everything on the CPU, and so does the test."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@pytest.fixture
def core_interpolate(monkeypatch):
    """`nodes` stubbed with core's own FrameInterpolate."""
    import types

    stub = types.ModuleType("nodes")
    stub.NODE_CLASS_MAPPINGS = {"FrameInterpolate": interpolation.FrameInterpolate}
    monkeypatch.setitem(sys.modules, "nodes", stub)


def clip(count, seed=1):
    return torch.rand(count, 64, 72, 3, generator=torch.Generator().manual_seed(seed))


def core(model, images, multiplier):
    with torch.inference_mode():
        return interpolation.FrameInterpolate.execute(model, images, multiplier).args[0]


def forward(model, images, i, t):
    """The model's frame between frames i and i + 1 at timestep t, as core runs one pair: each frame
    padded (reflect) to the model's alignment, its features extracted, the output cut back."""
    from comfy.ldm.common_dit import pad_to_patch_size

    net = model.model
    align = getattr(net, "pad_align", 1)
    img0, img1 = (images[k:k + 1].movedim(-1, 1) for k in (i, i + 1))
    if align > 1:
        img0, img1 = (pad_to_patch_size(img, (align, align), padding_mode="reflect") for img in (img0, img1))
    cache = {"img0": net.extract_features(img0), "img1": net.extract_features(img1)}
    with torch.inference_mode():
        timestep = torch.full((1, 1, img0.shape[2], img0.shape[3]), t)
        out = net(img0, img1, timestep=timestep, cache=cache)
    return out[0, :, :images.shape[1], :images.shape[2]].movedim(0, -1).clamp(0, 1)


@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("multiplier", [1, 2, 3])
def test_interpolate_is_core_at_the_clock_multiplier(core_interpolate, name, multiplier):
    model, images = MODELS[name](), clip(4)
    with torch.inference_mode():
        out = wan.interpolate(model, images, wan.make_clock(16.0, multiplier, 30.0))
    assert out.shape[0] == wan.interpolated_count(4, multiplier)
    assert torch.equal(out, core(model, images, multiplier) if multiplier > 1 else images)


def test_each_node_refuses_the_other_retime(core_interpolate):
    model, images = MODELS["rife"](), clip(3)
    with pytest.raises(ValueError, match="Frame Resample"):
        wan.interpolate(model, images, wan.make_clock(25.0, 2, 30.0, "resample"))
    with pytest.raises(ValueError, match="Frame Interpolate"):
        wan.resample(model, images, wan.make_clock(16.0, 2, 30.0))


@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("multiplier", [2, 3])
def test_resample_at_a_whole_ratio_is_core_interpolation(name, multiplier):
    model, images = MODELS[name](), clip(5)
    with torch.inference_mode():
        out = wan.resample(model, images, wan.make_clock(16.0, 2, 16.0 * multiplier, "resample"))
    assert torch.allclose(out, core(model, images, multiplier), atol=1e-6)


@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("fps_in, fps_out", [(25.0, 30.0), (30.0, 25.0), (24.0, 30.0)])
def test_resample_copies_whole_positions_and_interpolates_at_the_fraction(name, fps_in, fps_out):
    model, images = MODELS[name](), clip(7)
    with torch.inference_mode():
        out = wan.resample(model, images, wan.make_clock(fps_in, 1, fps_out, "resample"))
    assert out.shape == (wan.resample_count(7, fps_in, fps_out), 64, 72, 3)
    for index in range(out.shape[0]):
        source, t = wan.resample_source(index, fps_in, fps_out)
        expected = images[source] if t == 0.0 else forward(model, images, source, t)
        assert torch.allclose(out[index], expected, atol=1e-5), (index, source, t)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_resample_writes_a_model_on_the_gpu_into_the_cpu_output(name):
    """The model on the GPU, the output on the intermediate device (the CPU, ComfyUI's default): every
    model frame is written across devices, and the frames equal the model's on the CPU."""
    images, clock = clip(5), wan.make_clock(25.0, 1, 30.0, "resample")
    with torch.inference_mode():
        expected = wan.resample(MODELS[name](), images, clock)
        out = wan.resample(MODELS[name](accelerator()), images, clock)
    assert out.device == torch.device("cpu") and out.shape == expected.shape
    assert torch.allclose(out, expected, atol=1e-4)


def test_25_to_30_by_hand():
    # positions j x 5/6: frames 0 and 5 copied, the others between their neighbours at 5/6, 2/3, 1/2, 1/3, 1/6
    assert [wan.resample_source(j, 25, 30) for j in range(7)] == [
        (0, 0.0), (0, pytest.approx(5 / 6)), (1, pytest.approx(2 / 3)), (2, 0.5), (3, pytest.approx(1 / 3)),
        (4, pytest.approx(1 / 6)), (5, 0.0)]
    assert wan.resample_count(81, 25, 30) == 97


def test_a_half_clip_s_copied_frames_are_its_float32_levels():
    levels = torch.randint(0, 256, (3, 64, 72, 3), generator=torch.Generator().manual_seed(2)).float() / 255
    with torch.inference_mode():
        out = wan.resample(MODELS["rife"](), levels.half(), wan.make_clock(25.0, 1, 30.0, "resample"))
    assert torch.equal(out[0], levels[0])
