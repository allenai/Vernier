"""regress_predict (objective=regression eval path, PR #32): zeros for every
noise stream, constant t, single forward, sampler kwargs accepted-and-ignored."""

import torch

from vernier.sample import regress_predict


class Recorder(torch.nn.Module):
    """Echoes deterministic outputs and records exactly what it was fed."""

    def __init__(self, n_streams=1):
        super().__init__()
        self.n_streams = n_streams
        self.calls = 0

    def forward(self, x, t, metadata=None, **streams):
        self.calls += 1
        self.seen = {"x": x, "t": t, "metadata": metadata, **streams}
        outs = [x + 7.0] + [v + 7.0 for k, v in streams.items() if k.startswith("s")]
        return outs if self.n_streams > 1 else outs[0]


def test_regress_predict_zeros_input_and_constant_t():
    model = Recorder()
    x0 = torch.randn(4, 3, 1, 8, 8)
    out = regress_predict(model, x0, t_value=0.0, nfe=100, progress=True, t_start=0.3, clamp=5.0)
    assert model.calls == 1  # single forward, no ODE steps despite nfe=100
    assert not model.seen["x"].any()  # x0 used for shape only — model sees ZEROS
    assert torch.equal(model.seen["t"], torch.zeros(4))
    assert isinstance(out, torch.Tensor)  # tensor in → tensor out
    assert torch.equal(out, torch.zeros_like(x0) + 7.0)
    assert out.shape == x0.shape and out.dtype == x0.dtype


def test_regress_predict_dict_streams_and_cond():
    model = Recorder(n_streams=2)
    x0 = {"xt": torch.randn(2, 3, 1, 8, 8), "s2": torch.randn(2, 1, 1, 8, 8)}
    cond = {"hrrr": torch.randn(2, 3, 1, 3, 3)}
    out = regress_predict(model, x0, metadata={"hour": torch.zeros(2)}, cond_streams=cond)
    assert set(out) == {"xt", "s2"}  # dict in → dict out, same keys
    assert not model.seen["s2"].any()  # every noise stream zeroed
    assert torch.equal(model.seen["hrrr"], cond["hrrr"])  # conditioning passes through untouched
    assert torch.equal(model.seen["metadata"]["hour"], torch.zeros(2))


def test_regress_predict_t_value():
    model = Recorder()
    regress_predict(model, torch.randn(3, 1, 1, 4, 4), t_value=0.5)
    assert torch.equal(model.seen["t"], torch.full((3,), 0.5))
