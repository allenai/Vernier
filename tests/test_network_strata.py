"""Station-network axis of the validator's station strata (val.trainprox_strat.network)."""

from vernier.train import _PROX_LABELS, station_network


def test_station_network_categories():
    ids = [
        "KSEA",
        "NonFedAWOS:K0S9@47.10_-122.60",
        "RAWS:ABCC1@39.74_-105.02",
        "APRSWXNET:D7608@33.58_-117.25",
        "MesoWest:SE937@33.58_-117.25",
        "OHDOT:X1@40.00_-83.00",
        "ITD:Y@43.00_-116.00",
        "HADS:Z@30.00_-90.00",
    ]
    labels = [_PROX_LABELS["net"][station_network(s)] for s in ids]
    assert labels == ["airport", "airport", "raws", "cwop", "mesowest", "dot", "dot", "other"]
