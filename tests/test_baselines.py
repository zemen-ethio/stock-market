import numpy as np
from pipeline.baselines import vol_cone, naive
from pipeline.model import passes_guards, synthetic_walks


def test_vol_cone_shape_and_order():
    px = synthetic_walks(1)["SYN000"]
    q = vol_cone(px)
    assert q.shape == (63, 9)
    assert (np.diff(q, axis=1) > 0).all()
    assert (np.diff(q[:, -1] - q[:, 0]) > 0).all()  # cone widens with horizon


def test_naive():
    assert naive(np.array([1.0, 2.0, 3.0])).tolist()[:2] == [3.0, 3.0]


def test_guards():
    last = 100.0
    q = np.tile(np.linspace(95, 105, 10), (63, 1))
    assert passes_guards(last, q)
    bad = q.copy(); bad[0, 3] = -1
    assert not passes_guards(last, bad)
    assert not passes_guards(last, q * 5)
