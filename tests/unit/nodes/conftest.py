"""The fixture more than one node test module uses, `fake_models`: here, beside test_nodes_wiring.py,
whose FakeSAM3 it installs, rather than in tests/conftest.py, from which that module is not importable.
Like tests/conftest.py, pytest only at module level: the fakes are imported inside the fixture.
"""
import pytest


@pytest.fixture
def fake_models(monkeypatch):
    from pose_fakes import FakeDetector, FakePose, loader, pose
    from sam3_1_multiplex_fakes import sam3
    from test_nodes_wiring import FakeSAM3

    monkeypatch.setattr(pose, "_to_device", lambda *models: None)
    monkeypatch.setattr(loader, "load_pose_models", lambda detector=True: (FakeDetector() if detector else None, FakePose()))
    fake = FakeSAM3()
    monkeypatch.setattr(sam3, "track", fake)
    monkeypatch.setattr(sam3, "load_sam3", lambda *args: ("model", "clip"))
    return fake
