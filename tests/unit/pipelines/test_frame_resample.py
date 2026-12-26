"""Frame Interpolate and Frame Resample (pipelines/frame_resample.py) with core's own frame
interpolation models, RIFE (IFNet) and FILM, built small with seeded random weights in core's
model patcher on the CPU: Frame Interpolate is core FrameInterpolate at the clock's multiplier;
Frame Resample at an integer ratio equals it, and at any ratio copies the whole positions and
interpolates the fractional ones at their fraction, as the model's forward written out gives it;
with the model on the GPU it writes the model's frames into its CPU output. FILM runs its official
regime (google-research/frame-interpolation): midpoints at t = 0.5 only, recursively, on frames
zero-padded to a multiple of 64, centred (written out below); core's direct t only as the pod
experiment film_direct_t, which reproduces everything above."""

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
    """Core's own FrameInterpolate in ComfyUI's node registry (comfy_extras, which a test process does not load)."""
    import nodes as core_nodes

    monkeypatch.setitem(core_nodes.NODE_CLASS_MAPPINGS, "FrameInterpolate", interpolation.FrameInterpolate)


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
    """RIFE as it is; FILM with film_direct_t (and at multiplier 1, where nothing is interpolated)."""
    model, images = MODELS[name](), clip(4)
    with torch.inference_mode():
        out = wan.interpolate(model, images, wan.make_clock(16.0, multiplier, 30.0), film_direct_t=True)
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
        out = wan.resample(model, images, wan.make_clock(16.0, 2, 16.0 * multiplier, "resample"), film_direct_t=True)
    assert torch.allclose(out, core(model, images, multiplier), atol=1e-6)


@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("fps_in, fps_out", [(25.0, 30.0), (30.0, 25.0), (24.0, 30.0)])
def test_resample_copies_whole_positions_and_interpolates_at_the_fraction(name, fps_in, fps_out):
    model, images = MODELS[name](), clip(7)
    with torch.inference_mode():
        out = wan.resample(model, images, wan.make_clock(fps_in, 1, fps_out, "resample"), film_direct_t=True)
    assert out.shape == (wan.resample_count(7, fps_in, fps_out), 64, 72, 3)
    for index in range(out.shape[0]):
        source, t = wan.resample_source(index, fps_in, fps_out)
        expected = images[source] if t == 0.0 else forward(model, images, source, t)
        assert torch.allclose(out[index], expected, atol=1e-5), (index, source, t)


@pytest.mark.parametrize("name, fps_in", [("rife", 25.0), ("film", 15.0)])
def test_resample_makes_the_room_it_loads_the_model_with(name, fps_in, monkeypatch):
    """The interpolation model's forward room asked of core is made (models/shared/memory.py): under dynamic VRAM
    memory_required alone frees nothing."""
    from memory_fakes import record_rooms

    loads, rooms = record_rooms(monkeypatch)
    model = MODELS[name]()
    with torch.inference_mode():
        wan.resample(model, clip(5), wan.make_clock(fps_in, 1, 30.0, "resample"))
    assert [models for models, _ in loads] == [[model]]
    assert rooms == loads


@pytest.mark.parametrize("name", sorted(MODELS))
def test_resample_writes_a_model_on_the_gpu_into_the_cpu_output(name):
    """The model on the GPU, the output on the intermediate device (the CPU, ComfyUI's default): every
    model frame is written across devices, and the frames equal the model's on the CPU."""
    # FILM in its official regime at a ratio it reaches
    images, clock = clip(5), wan.make_clock(25.0, 1, 30.0, "resample") if name == "rife" else wan.make_clock(15.0, 1, 30.0, "resample")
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


# --- FILM in its official regime ---------------------------------------------------------------------------------

def film_clip(count, seed=1):
    """Frames 40 x 72: FILM pads them to 64 x 128, 12 rows above and below, 28 columns either side."""
    return torch.rand(count, 40, 72, 3, generator=torch.Generator().manual_seed(seed))


def official_pad(frame):
    """eval/interpolator.py _pad_to_align at align 64: zeros, half the padding before (rounded down)."""
    height, width = frame.shape[-2:]
    pad_h, pad_w = -height % 64, -width % 64
    return torch.nn.functional.pad(frame, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))


def official_mid(net, frame0, frame1):
    """The official interpolator's frame at t = 0.5 between two [1, 3, H, W] frames: both padded, the
    model run, the output cropped back."""
    height, width = frame0.shape[-2:]
    img0, img1 = official_pad(frame0), official_pad(frame1)
    out = net(img0, img1, timestep=0.5, cache={"img0": net.extract_features(img0), "img1": net.extract_features(img1)})
    top, left = (-height % 64) // 2, (-width % 64) // 2
    return out[:, :, top:top + height, left:left + width]


def test_film_x4_is_the_official_recursion_written_out(core_interpolate):
    """eval/util.py _recursive_generator, times_to_interpolate 2: M = mid(A, B), then mid(A, M) and mid(M, B)."""
    model, images = MODELS["film"](), film_clip(3)
    net = model.model
    with torch.inference_mode():
        out = wan.interpolate(model, images, wan.make_clock(16.0, 4, 30.0))
        assert out.shape == (9, 40, 72, 3)
        for i in range(2):
            a, b = (images[k:k + 1].movedim(-1, 1) for k in (i, i + 1))
            mid = official_mid(net, a, b)
            expected = [a, official_mid(net, a, mid), mid, official_mid(net, mid, b)]
            for j, frame in enumerate(expected):
                assert torch.allclose(out[4 * i + j], frame[0].movedim(0, -1).clamp(0, 1), atol=1e-5), (i, j)
        assert torch.equal(out[8], images[2])


def test_film_resample_at_a_ratio_it_reaches_is_the_official_midpoint():
    model, images = MODELS["film"](), film_clip(4)
    with torch.inference_mode():
        out = wan.resample(model, images, wan.make_clock(15.0, 1, 30.0, "resample"))
        assert out.shape == (7, 40, 72, 3)
        for i in range(3):
            a, b = (images[k:k + 1].movedim(-1, 1) for k in (i, i + 1))
            assert torch.equal(out[2 * i], images[i])
            assert torch.allclose(out[2 * i + 1], official_mid(model.model, a, b)[0].movedim(0, -1).clamp(0, 1), atol=1e-5)


class Recording:
    """FILM's forward replaced by the mean of its two frames, recording every call's frames and t, and
    its feature extraction counted: the pair tree and the padding, observable."""

    def __init__(self, net):
        self.calls, self.extracted = [], 0
        extract = net.extract_features

        def forward(img0, img1, timestep=0.5, cache=None):
            self.calls.append((img0.clone(), img1.clone(), timestep))
            return (img0 + img1) / 2

        def counted(img):
            self.extracted += 1
            return extract(img)

        net.forward, net.extract_features = forward, counted


def test_film_x4_calls_the_model_only_at_t_0_5_on_padded_frames_in_the_pair_tree(core_interpolate):
    model, images = MODELS["film"](), film_clip(3)
    recording = Recording(model.model)
    with torch.inference_mode():
        out = wan.interpolate(model, images, wan.make_clock(16.0, 4, 30.0))
    frames = [images[k].movedim(-1, 0) for k in range(3)]
    tree = []
    for a, b in zip(frames, frames[1:]):
        mid = (a + b) / 2
        tree += [(a, b), (a, mid), (mid, b)]  # the midpoint first, then each half
    assert len(recording.calls) == len(tree) == 6 and {t for _, _, t in recording.calls} == {0.5}
    picture = torch.zeros(1, 3, 64, 128, dtype=torch.bool)
    picture[:, :, 12:52, 28:100] = True
    for (img0, img1, _), (a, b) in zip(recording.calls, tree):
        for img, frame in ((img0, a), (img1, b)):
            assert img.shape == (1, 3, 64, 128)  # padded to a multiple of 64, centred, zeros outside the picture
            assert torch.allclose(img[0, :, 12:52, 28:100], frame, atol=1e-6) and not img[~picture].any()
    # every frame's features once: the first frame, then each pair's second frame and its midpoint
    assert recording.extracted == 1 + 2 * 2
    # the mean, recursively: the linear blend, cropped back
    for j in range(9):
        i, f = min(j // 4, 1), j / 4 - min(j // 4, 1)
        assert torch.allclose(out[j], images[i] + f * (images[i + 1] - images[i]), atol=1e-6), j


@pytest.mark.parametrize("call, asks", [
    (lambda model, images: wan.interpolate(model, images, wan.make_clock(16.0, 3, 30.0)), "multiplier 3 needs t = 0.3333"),
    (lambda model, images: wan.interpolate(model, images, wan.make_clock(16.0, 6, 30.0)), "multiplier 6 needs t = 0.1667"),
    (lambda model, images: wan.resample(model, images, wan.make_clock(25.0, 1, 30.0, "resample")), "25 -> 30 fps needs t = 0.8333"),
])
def test_film_refuses_a_position_its_midpoints_never_reach(core_interpolate, call, asks):
    model = MODELS["film"]()
    recording = Recording(model.model)
    with pytest.raises(ValueError, match=r"FILM interpolates only at t = 0\.5 \(recursively\): use RIFE \(rife_v4\.25\)\..*" + asks):
        with torch.inference_mode():
            call(model, film_clip(3))
    assert not recording.calls and not recording.extracted  # refused before the model runs


def test_the_nodes_take_film_direct_t_from_the_pod_harness_only(core_interpolate):
    model, images = MODELS["film"](), clip(3)  # a size core's unpadded FILM runs at
    clock = wan.make_clock(16.0, 2, 30.0)
    prompt = {"9": {"class_type": "BCVFrameInterpolate", "inputs": {"bcv_ab": {"film_direct_t": True}}}}
    with torch.inference_mode():
        (official,) = wan.BCVFrameInterpolate().interpolate(model, images, clock)
        (direct,) = wan.BCVFrameInterpolate().interpolate(model, images, clock, prompt_graph=prompt, unique_id="9")
        assert torch.equal(direct, core(model, images, 2))
        assert not torch.allclose(official, direct, atol=1e-4)  # the padding changes FILM's frame
        resample = wan.make_clock(15.0, 1, 30.0, "resample")
        (resampled,) = wan.BCVFrameResample().resample(model, images, resample, prompt_graph=prompt, unique_id="9")
        assert torch.equal(resampled, wan.resample(model, images, resample, film_direct_t=True))
    for cls in (wan.BCVFrameInterpolate, wan.BCVFrameResample):
        assert cls.INPUT_TYPES()["hidden"] == {"prompt_graph": "PROMPT", "unique_id": "UNIQUE_ID"}


def test_film_s_recursion_leaves_no_reference_cycle():
    """The pair's frames, their feature pyramids, the made midpoints and the model are freed by refcount
    as soon as FILM's recursion returns: its self-calling closure would keep them in a reference cycle
    (on the device, at video sizes) until Python's collector runs."""
    import gc
    import weakref
    from fractions import Fraction

    class Model:
        def __call__(self, img0, img1, timestep, cache):
            return (img0 + img1) / 2

        def extract_features(self, image):
            return [image * 2], [image * 3]

    model = Model()
    ends = [[torch.zeros(1, 3, 4, 4), ([torch.zeros(1)], [torch.zeros(1)])],
            [torch.ones(1, 3, 4, 4), ([torch.ones(1)], [torch.ones(1)])]]
    held = [weakref.ref(model), weakref.ref(ends[0][0]), weakref.ref(ends[0][1][0][0])]
    gc.disable()
    try:
        wan._film_frames(model, ends, [(0, Fraction(1, 4)), (1, Fraction(1, 2)), (2, Fraction(3, 4))], slice(0, 4),
                         slice(0, 4), lambda index, frame: held.append(weakref.ref(frame)))
        del model, ends
        assert len(held) == 6 and all(ref() is None for ref in held)
    finally:
        gc.enable()
