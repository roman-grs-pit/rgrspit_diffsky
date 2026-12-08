""""""

import numpy as np
from jax import random as jran

from ..oiii import get_observed_OIII


def test_get_observed_OII():
    ran_key = jran.key(0)
    O_III_4959 = np.logspace(1, 2, 500)
    O_III_5007 = np.logspace(1, 2, 500)

    _res = get_observed_OIII(O_III_4959, O_III_5007, ran_key)
    O_III_4959_obs, O_III_5007_obs = _res
    assert np.all(np.isfinite(O_III_4959_obs))
    assert np.all(np.isfinite(O_III_5007_obs))
