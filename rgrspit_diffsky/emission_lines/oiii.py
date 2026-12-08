""""""

from jax import numpy as jnp
from jax import random as jran

OIII_RESCALING = 1.0
OIII_LOGNOISE = 0.19


def get_observed_OIII(
    O_III_4959,
    O_III_5007,
    ran_key,
    *,
    rescaling_factor=OIII_RESCALING,
    noise=OIII_LOGNOISE,
):
    """Calculate observed [OIII] luminosity with empirical correction.

    Parameters
    ----------
    lum : array, shape (n, )

    ran_key : jax.random.seed()

    rescaling_factor : float

    noise : float
        Lognormal noise added to the rescaled line luminosity

    Returns
    -------
    O_III_4959, O_III_5007 : array, shape (n,)

    Notes
    -----
    Credit to Wei Liu for the calibration of the empirical correction.

    """
    loglum_noise = jran.normal(ran_key, shape=O_III_4959.shape) * noise

    log_O_III_4959 = jnp.log10(O_III_4959 * rescaling_factor)
    log_O_III_5007 = jnp.log10(O_III_5007 * rescaling_factor)

    log_O_III_5007_obs = loglum_noise + log_O_III_4959
    log_O_III_5007_obs = loglum_noise + log_O_III_5007

    O_III_4959_obs = 10**log_O_III_5007_obs
    O_III_5007_obs = 10**log_O_III_5007_obs

    return O_III_4959_obs, O_III_5007_obs
