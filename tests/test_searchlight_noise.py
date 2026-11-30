"""Searchlight member noise across lead times (``noise_key``): what seeds each member's latent and its dropout mask."""

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from tests.test_domain_inference import INITS, make_checkpoint
from tests.test_searchlight import LARGE, _paths, _region
from vernier.inference.model import Predictor
from vernier.inference.searchlight import SearchlightPredictor
from vernier.inference.searchlight_forecast import member_context, member_noise, noise_seed_index, run_forecast
from vernier.models.member_dropout import MemberDropout


@pytest.fixture(autouse=True)
def no_boundary_downloads(monkeypatch):
    monkeypatch.setattr("vernier.inference.plots.add_boundaries", lambda ax: None)


def test_noise_seed_index_frame_is_the_schedule_index():
    opt = OmegaConf.create({"noise_key": "frame"})
    assert noise_seed_index(opt, 7, "region", pd.Timestamp("2025-01-07T12")) == 7
    assert noise_seed_index(opt, 3, None, pd.Timestamp("2025-01-07T12")) == 3


def test_noise_seed_index_defaults_to_init():
    t = pd.Timestamp("2025-01-07T12")
    init = OmegaConf.create({"noise_key": "init"})
    assert noise_seed_index(OmegaConf.create({}), 7, "region", t) == noise_seed_index(init, 0, "region", t)


def test_noise_seed_index_init_is_shared_by_every_lead_of_a_forecast():
    opt = OmegaConf.create({"noise_key": "init"})
    a = noise_seed_index(opt, 0, "region", pd.Timestamp("2025-01-07T12"))
    assert a == noise_seed_index(opt, 23, "region", pd.Timestamp("2025-01-07T12"))  # another lead, same forecast
    assert a != noise_seed_index(opt, 0, "region", pd.Timestamp("2025-01-07T18"))  # another initialisation
    assert a != noise_seed_index(opt, 0, "other", pd.Timestamp("2025-01-07T12"))  # another domain
    assert 0 <= a < 2**31


def test_noise_seed_index_domain_is_shared_by_every_init():
    opt = OmegaConf.create({"noise_key": "domain"})
    assert noise_seed_index(opt, 0, "region", pd.Timestamp("2025-01-07T12")) == noise_seed_index(
        opt, 9, "region", pd.Timestamp("2025-01-08T06")
    )
    with pytest.raises(ValueError):
        noise_seed_index(OmegaConf.create({"noise_key": "lead"}), 0, "region", pd.Timestamp("2025-01-07T12"))


def _dropout(model) -> MemberDropout:
    """A live member-dropout layer of the model (the release Vernier-Prob configs drop with p = 0.1 at evaluation)."""
    model.eval()
    return next(m for m in model.modules() if isinstance(m, MemberDropout) and m.config.p > 0)


def _mask(layer, context) -> torch.Tensor:
    """The keep mask the layer applies to ``(K, 1, 6, 5)`` activations under ``context``."""
    k = context.members
    return layer(torch.ones(k, 6, 5), context).reshape(k, 6, 5) > 0


def test_init_key_gives_two_leads_the_same_member_noise_and_dropout_masks(tmp_path):
    """The default ``noise_key=init``: member k of a forecast has ONE latent and ONE dropout mask for all its leads.
    ``frame`` draws both afresh for every lead. Under ``init`` two initialisations still differ. ``domain`` shares the
    draw between initialisations too."""
    checkpoint, _ = make_checkpoint(tmp_path)
    p = Predictor(checkpoint, device="cpu")
    layer = _dropout(p.model)
    members = 4
    # the schedule of two initialisations with two leads each: (index, init)
    lead_a, lead_b, other_init = (0, INITS[0]), (1, INITS[0]), (2, INITS[1])

    def draw(key, product):
        opt = OmegaConf.create({"noise_key": key, "seed": 0})
        latents, context, _ = member_noise(opt, p.model, p.rank, product[0], product[1], members, "cpu")
        assert latents.shape == (members, 1, p.rank) and context.members == members
        return latents, _mask(layer, context)

    z_a, m_a = draw("init", lead_a)
    z_b, m_b = draw("init", lead_b)
    z_c, m_c = draw("init", other_init)
    assert torch.equal(z_a, z_b) and torch.equal(m_a, m_b)  # two leads of one initialisation: identical
    assert not torch.equal(z_a, z_c) and not torch.equal(m_a, m_c)  # another initialisation: another draw
    assert not torch.equal(z_a[0], z_a[1]) and not torch.equal(m_a[0], m_a[1])  # members differ from each other
    assert 0.8 < float(m_a.float().mean()) < 1.0  # a real mask: about 10 % dropped

    f_a, fm_a = draw("frame", lead_a)
    f_b, fm_b = draw("frame", lead_b)
    assert not torch.equal(f_a, f_b) and not torch.equal(fm_a, fm_b)  # frame: the two leads differ

    d_a, dm_a = draw("domain", lead_a)
    d_c, dm_c = draw("domain", other_init)
    assert torch.equal(d_a, d_c) and torch.equal(dm_a, dm_c)  # domain: one draw for every initialisation

    # Member numbers are global: a chunk (or a second checkpoint) that generates members 2..3 gets exactly the
    # latents and masks those members have in the whole ensemble.
    opt = OmegaConf.create({"noise_key": "init", "seed": 0})
    z_tail, context_tail, _ = member_noise(opt, p.model, p.rank, 0, INITS[0], members, "cpu", first=2, last=4)
    assert torch.equal(z_tail, z_a[2:]) and torch.equal(_mask(layer, context_tail), m_a[2:])
    # Another seed is another ensemble.
    z_seed, _, _ = member_noise(
        OmegaConf.create({"noise_key": "init", "seed": 1}), p.model, p.rank, 0, INITS[0], 4, "cpu"
    )
    assert not torch.equal(z_seed, z_a)


def test_a_model_without_member_dropout_only_has_the_noise(tmp_path):
    det, _ = make_checkpoint(tmp_path, "vernier_det_operational")
    p = Predictor(det, device="cpu")
    assert member_context(p.model, [0], 0, 1, "cpu", member_offset=0) is None and p.rank == 0
    latents, context, _ = member_noise(OmegaConf.create({"seed": 0}), p.model, p.rank, 0, INITS[0], 1, "cpu")
    assert latents.shape == (1, 1, 0) and context is None


@pytest.mark.parametrize("key", ["init", "frame"])
def test_the_forecast_driver_feeds_the_model_that_noise(tmp_path, monkeypatch, key):
    """End to end: what the driver hands the model for every product (two initialisations, two leads)."""
    checkpoint, cfg = make_checkpoint(tmp_path)
    calls = []
    forward = SearchlightPredictor.__call__

    def spy(self, sample, physics, latents, **kwargs):
        calls.append((latents.clone(), _mask(_dropout(self.model), kwargs["dropout_context"])))
        return forward(self, sample, physics, latents, **kwargs)

    monkeypatch.setattr(SearchlightPredictor, "__call__", spy)
    opt = OmegaConf.create({"inits": [str(t) for t in INITS], "leads": "2,5", "members": 2, "member_batch": 2})
    opt.noise_key = key
    seen = []
    region = _region(tmp_path, LARGE)
    run_forecast(
        [(checkpoint, 1.0)], _paths(cfg), region, tmp_path / key, opt, torch.device("cpu"), field_sink=seen.append
    )
    assert len(calls) == 4  # one forward per product: (init 0, lead 2), (init 0, lead 5), (init 1, lead 2), ...
    (z00, m00), (z01, m01), (z10, m10), (z11, m11) = calls
    if key == "init":
        assert torch.equal(z00, z01) and torch.equal(m00, m01)  # the leads of one initialisation
        assert torch.equal(z10, z11) and torch.equal(m10, m11)
        assert seen[0]["noise_index"] == seen[1]["noise_index"]
    else:
        assert not torch.equal(z00, z01) and not torch.equal(m00, m01)
        assert [s["noise_index"] for s in seen] == [0, 1, 2, 3]
    assert not torch.equal(z00, z10) and not torch.equal(m00, m10)  # two initialisations differ under both keys
    # The fields of the two leads differ either way (the HRRR input and the lead embedding change).
    assert not torch.equal(seen[0]["pred_z"], seen[1]["pred_z"])
