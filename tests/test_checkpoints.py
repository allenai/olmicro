import os

import pytest

from olmicro import checkpoints
from olmicro.checkpoints import checkpoint, released_steps

# A few branches of the 275m repo (the real list comes from the Hub); the logic below does not depend on the rest.
FAKE = ("main", "stage1-step0000000", "stage1-step0001000", "stage1-step0161186",
        "stage2-step0001000", "stage2-step0038147", "stage3-step0005000", "stage3-step0047684")


@pytest.fixture
def fake_branches(monkeypatch):
    monkeypatch.setattr(checkpoints, "_branches", lambda repo: FAKE)


def test_checkpoint_paths(fake_branches):
    c = checkpoint("275m", 1, 0)
    assert c.revision == "stage1-step0000000"
    assert c.bucket_url == "hf://buckets/allenai/olmicro-275m-base/stage1/checkpoints/step0000000"
    assert checkpoint("275m", 3, "final").step == 47684
    assert checkpoint("275m", 2, "first").step == 1000


def test_released_steps(fake_branches):
    assert released_steps("275m", 2) == [1000, 38147]
    assert released_steps("275m", 1) == [0, 1000, 161186]


def test_unknown_step_is_rejected(fake_branches):
    with pytest.raises(ValueError, match="nearest"):
        checkpoint("275m", 1, 1234)


def test_unknown_size_is_rejected():
    with pytest.raises(ValueError, match="unknown size"):
        checkpoint("3b", 1, 0)


@pytest.mark.skipif(not os.environ.get("OLMICRO_HUB_TESTS"), reason="needs the Hub; set OLMICRO_HUB_TESTS=1")
def test_released_checkpoints_on_the_hub():
    """The released suite: 1,707 checkpoints; final steps as published."""
    total = sum(len(released_steps(s, k)) for s in checkpoints.SIZES for k in (1, 2, 3))
    assert total == 1707
    assert checkpoint("275m", 3, "final").step == 47684
    assert checkpoint("2.7b", 1, "final").step == 604266
