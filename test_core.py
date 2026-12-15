import numpy as np
import pytest

import neuralsymbol as m


def test_safe():
    for s in ['["open","x"]', '["+",1]', '"__import__"', '["exp","z"]']:
        with pytest.raises(ValueError):
            m.decode(s)
    assert (m.evaluate(("/", 1, "x"), np.zeros(2)) == 0).all()


def test_equivalence():
    assert m.simplify(("-", ("square", "x"), ("*", "x", "x"))) == 0


def test_search():
    x = np.linspace(-1, 1, 20)
    r = m.search(x, x * 2 + 3, budget=50)
    assert r["best"]["mse"] < 1e-12
    assert r["evaluations"] == 50
