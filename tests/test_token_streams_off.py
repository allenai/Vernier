"""``token_streams_off``: drop a conditioning stream from the transformer but keep the input."""

from omegaconf import OmegaConf

from vernier.train import _apply_token_streams_off


def _cfg():
    return OmegaConf.create(
        {
            "token_streams_off": ["hrrr"],
            "model": {
                "inputs": {
                    "xt": {"size": [4, 1, 8, 8]},
                    "hrrr": {"size": [4, 1, 3, 3]},
                    "terrain": {"size": [4, 1, 8, 8]},
                },
                "nodes": {
                    "patchify_0": {"type": "patchify", "inputs": ["xt"]},
                    "patchify_2": {"type": "patchify", "inputs": ["hrrr"]},
                    "patchify_3": {"type": "patchify", "inputs": ["terrain"]},
                },
                "streams": ["patchify_0", "patchify_2", "patchify_3"],
            },
        }
    )


def test_drops_node_and_stream_but_keeps_input():
    cfg = _cfg()
    _apply_token_streams_off(cfg)
    assert list(cfg.model.streams) == ["patchify_0", "patchify_3"]
    assert "patchify_2" not in cfg.model.nodes
    assert "hrrr" in cfg.model.inputs  # the field still ships and stays in cond_streams
    _apply_token_streams_off(cfg)  # idempotent
    assert list(cfg.model.streams) == ["patchify_0", "patchify_3"]


def test_unknown_name_raises():
    import pytest

    cfg = _cfg()
    cfg.token_streams_off = ["nope"]
    with pytest.raises(ValueError):
        _apply_token_streams_off(cfg)


def test_noop_when_unset():
    cfg = _cfg()
    del cfg["token_streams_off"]
    _apply_token_streams_off(cfg)
    assert list(cfg.model.streams) == ["patchify_0", "patchify_2", "patchify_3"]
