"""The segment colour match maths of libs/color.py: the Monge-Kantorovich linear transfer against
hand-written expectations on synthetic pixels (a diagonal covariance, a known symmetric map), the
batched moments against torch's own mean and covariance, the Reinhard transfer from moments
against lab_transfer, and the per-segment match. Runs without ComfyUI or any model."""
import pytest

from wan_fakes import wan

torch = pytest.importorskip("torch")


def pixels(count, seed, mean=(0.5, 0.5, 0.5), std=(0.05, 0.05, 0.05)):
    """`count` frames [count, 8, 6, 3] of Gaussian pixels around `mean`, per-channel `std`, in 0..1."""
    noise = torch.randn(count, 8, 6, 3, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return (noise * torch.tensor(std, dtype=torch.float64) + torch.tensor(mean, dtype=torch.float64)).float()


def moments_of(images):
    flat = images.reshape(-1, 3).double()
    return flat.mean(dim=0), torch.cov(flat.T, correction=0)


def test_moments_are_the_population_mean_and_covariance_across_batches():
    images = pixels(wan.BATCH * 2 + 3, 1)
    mean, cov = wan.moments(images, lab=False)
    expected_mean, expected_cov = moments_of(images)
    assert torch.allclose(mean, expected_mean, atol=1e-12) and torch.allclose(cov, expected_cov, atol=1e-12)
    lab_mean, lab_cov = wan.moments(images, lab=True)
    expected_mean, expected_cov = moments_of(wan.srgb_to_lab(images))
    assert torch.allclose(lab_mean, expected_mean, atol=1e-6) and torch.allclose(lab_cov, expected_cov, atol=1e-5)


def test_mkl_of_diagonal_covariances_scales_each_channel_by_its_std_ratio():
    # source covariance diag(a^2, b^2, c^2), target diag(d^2, e^2, f^2): T = diag(d/a, e/b, f/c)
    source = (torch.tensor([0.4, 0.5, 0.6], dtype=torch.float64), torch.diag(torch.tensor([0.04, 0.09, 0.01], dtype=torch.float64)))
    target = (torch.tensor([0.5, 0.45, 0.55], dtype=torch.float64), torch.diag(torch.tensor([0.0625, 0.0324, 0.0081], dtype=torch.float64)))
    transfer = wan.mkl_transfer(source, target)
    assert torch.allclose(transfer.matrix, torch.diag(torch.tensor([0.25 / 0.2, 0.18 / 0.3, 0.09 / 0.1])), atol=1e-6)
    assert transfer.source_mean.tolist() == pytest.approx([0.4, 0.5, 0.6])
    assert transfer.target_mean.tolist() == pytest.approx([0.5, 0.45, 0.55])
    # a colour moves by T (x - source mean) + target mean
    x = torch.tensor([[0.6, 0.2, 0.5]])
    assert transfer.map(x).tolist()[0] == pytest.approx([1.25 * 0.2 + 0.5, 0.6 * -0.3 + 0.45, 0.9 * -0.1 + 0.55], abs=1e-6)


def test_mkl_recovers_a_symmetric_positive_definite_map():
    # target pixels = A (source pixels - m) + m', A symmetric positive definite: the optimal linear map is A itself
    a = torch.tensor([[1.2, 0.3, 0.0], [0.3, 0.9, 0.1], [0.0, 0.1, 1.4]], dtype=torch.float64)
    source = pixels(4, 2, std=(0.06, 0.04, 0.05)).double()
    shift = torch.tensor([0.45, 0.5, 0.52], dtype=torch.float64)
    target = (source - 0.5) @ a.T + shift
    transfer = wan.mkl_transfer(wan.moments(source, lab=False), wan.moments(target.float(), lab=False))
    assert torch.allclose(transfer.matrix.double(), a, atol=1e-4)
    assert torch.allclose(transfer.matrix, transfer.matrix.T)


def test_mkl_maps_the_source_moments_onto_the_target_moments():
    source = pixels(3, 3, mean=(0.45, 0.5, 0.55), std=(0.06, 0.03, 0.05))
    mixed = torch.tensor([[0.8, 0.2, 0.1], [0.1, 0.9, 0.2], [0.0, 0.3, 0.7]])
    target = ((pixels(5, 4) - 0.5) @ mixed.T * 1.3 + torch.tensor([0.5, 0.48, 0.52])).clamp(0, 1)
    goal = wan.moments(target, lab=False)
    mapped = wan.apply_transfer(source, wan.mkl_transfer(wan.moments(source, lab=False), goal), 1.0)
    mean, cov = wan.moments(mapped, lab=False)
    assert torch.allclose(mean, goal[0], atol=1e-5) and torch.allclose(cov, goal[1], atol=1e-5)


def test_mkl_scales_are_clamped_for_a_flat_source():
    flat = (torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64), torch.zeros(3, 3, dtype=torch.float64))
    target = (torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64), torch.eye(3, dtype=torch.float64) * 0.01)
    values = torch.linalg.eigvalsh(wan.mkl_transfer(flat, target).matrix.double())
    assert values.tolist() == pytest.approx([wan.RATIO_LIMITS[1]] * 3)


def test_reinhard_from_moments_is_lab_transfer():
    source, target = pixels(3, 5, std=(0.05, 0.07, 0.04)), pixels(2, 6, mean=(0.45, 0.55, 0.5))
    expected = wan.lab_transfer(source, target)
    got = wan.reinhard_transfer(wan.moments(source, lab=True), wan.moments(target, lab=True))
    for a, b in zip(got, expected):
        assert torch.allclose(a, b, atol=1e-4)


def test_apply_transfer_in_place_equals_a_new_tensor():
    images = pixels(wan.BATCH + 2, 7)
    transfer = wan.mkl_transfer(wan.moments(images, lab=False), wan.moments(pixels(2, 8, mean=(0.4, 0.5, 0.6)), lab=False))
    new = wan.apply_transfer(images, transfer, 0.7)
    in_place = images.clone()
    assert wan.apply_transfer(in_place, transfer, 0.7, out=in_place) is in_place
    assert torch.equal(new, in_place)


# --- segments ---------------------------------------------------------------------------------------------------

def test_fixed_segments():
    assert wan.fixed_segments(233, 81, 76) == [(0, 81), (81, 76), (157, 76)]
    assert wan.fixed_segments(200, 81, 76) == [(0, 81), (81, 76), (157, 43)]
    assert wan.fixed_segments(50, 81, 76) == [(0, 50)]
    with pytest.raises(ValueError):
        wan.fixed_segments(10, 0, 5)


@pytest.mark.parametrize("method", ["reinhard", "mkl"])
def test_each_segment_is_matched_to_the_reference_on_its_own(method):
    clip = torch.cat([pixels(4, 9, mean=(0.5, 0.5, 0.5)), pixels(4, 10, mean=(0.56, 0.5, 0.44), std=(0.07, 0.05, 0.04)),
                      pixels(3, 11, mean=(0.44, 0.52, 0.58))])
    reference = pixels(2, 12, mean=(0.48, 0.49, 0.5), std=(0.04, 0.05, 0.06))
    out = torch.full_like(clip, -1.0)
    done = wan.match_segments(clip, reference, [(4, 4), (8, 3)], method, 1.0, out)
    assert [(start, count) for start, count, _ in done] == [(4, 4), (8, 3)]
    assert bool((out[:4] == -1).all())  # outside every segment: not written
    lab = method == "reinhard"
    goal_mean, goal_cov = wan.moments(reference, lab)
    for start, count in ((4, 4), (8, 3)):
        mean, cov = wan.moments(out[start:start + count], lab)
        assert torch.allclose(mean, goal_mean, atol=1e-2 if lab else 1e-4)
        if lab:
            assert torch.allclose(cov.diagonal().sqrt(), goal_cov.diagonal().sqrt(), atol=1e-2)
        else:
            assert torch.allclose(cov, goal_cov, atol=1e-5)


def test_an_unknown_method_raises():
    with pytest.raises(ValueError, match="method"):
        wan.match_segments(pixels(1, 1), pixels(1, 2), [(0, 1)], "lut", 1.0, pixels(1, 1))
