import numpy as np

from scripts.analyze_results import build_parser
from traffic_retrieval.data import make_splits, normalized_adjacency


def test_normalized_adjacency_shape_and_diagonal():
    adjacency = normalized_adjacency(np.array([[0, 1], [1, 0]], dtype=np.float32))
    assert adjacency.shape == (2, 2)
    assert np.all(np.diag(adjacency) > 0)


def test_chronological_splits_are_nonempty():
    values = np.random.default_rng(0).normal(size=(200, 5, 2)).astype(np.float32)
    train, val, test, _ = make_splits(values, history=12, horizon=3)
    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    assert train.indices.max() < val.indices.min() < test.indices.min()


def test_parser_accepts_run_dir_alias():
    parser = build_parser()
    args = parser.parse_args(["--run-dir", "runs/synthetic_check"])
    assert args.runs == ["runs/synthetic_check"]
