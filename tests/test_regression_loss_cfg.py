import pytest
from omegaconf import OmegaConf

from vernier.train import resolve_regression_loss


@pytest.mark.parametrize(
    "value, kind", [(None, "l1"), ("l1", "l1"), ("L1", "l1"), ("mae", "l1"), ("l2", "l2"), ("mse", "l2")]
)
def test_regression_loss_accepted(value, kind):
    cfg = OmegaConf.create({} if value is None else {"regression_loss": value})
    assert resolve_regression_loss(cfg) == kind


@pytest.mark.parametrize("value", ["l1 ", "huber", "fair_crps", ""])
def test_regression_loss_typo_raises(value):
    # used to fall through to L2 silently
    with pytest.raises(ValueError, match="regression_loss"):
        resolve_regression_loss(OmegaConf.create({"regression_loss": value}))
