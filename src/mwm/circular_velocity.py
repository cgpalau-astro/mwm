import pandas as pd
import numpy as np

import mwm
import invi
import fnc

pd.set_option('future.no_silent_downcasting', True)

#-----------------------------------------------------------------------------

def load(file_path):
    """Return circular velocity and uncertainties [kpc/Myr] at R [kpc]."""
    df = pd.read_csv(file_path)

    vc = df['vc'].values #[km/s]
    vc_e = df['vc_e'].values #[km/s]

    return {'R': df['R'].values,
            'vc': invi.units.kms_to_kpcMyr(vc),
            'vc_unc': invi.units.kms_to_kpcMyr(vc_e)}


def load_eilers(file_path):
    """Return circular velocity and uncertainties [kpc/Myr] at R [kpc]."""
    df = pd.read_csv(file_path)

    R = df['R'].values #[kpc]

    vc = df['vc'].values #[km/s]

    vc_en = df['vc_en'].values #[km/s]
    vc_ep = df['vc_ep'].values #[km/s]
    vc_unc = np.sqrt( (0.5*(vc_en + vc_ep))**2.0 + (0.03*vc)**2.0 ) #[km/s]

    #Select inner curve to avoid biases caused by the warp, LMC, etc.
    sel = R <= np.inf #17.0 #[kpc]

    return {'R': R[sel],
            'vc': invi.units.kms_to_kpcMyr(vc[sel]),
            'vc_unc': invi.units.kms_to_kpcMyr(vc_unc[sel])}


def load_ou(file_path):
    """Return circular velocity and uncertainties [kpc/Myr] at R [kpc]."""
    df = pd.read_csv(file_path)

    vc = df['vc'].values #[km/s]
    vc_e_plus = df['vc_e_plus'].values #[km/s]
    vc_e_minus = df['vc_e_minus'].values #[km/s]
    vc_e = np.sqrt(vc_e_plus**2.0 + vc_e_minus**2.0) #!!!!!!!!!!!!!!!Is this correct?

    return {'R': df['R'].values,
            'vc': invi.units.kms_to_kpcMyr(vc),
            'vc_unc': invi.units.kms_to_kpcMyr(vc_e)}


def load_zhou(file_path):
    """Return circular velocity and uncertainties [kpc/Myr] at R [kpc]."""
    df = pd.read_csv(file_path)

    R = df['R'].values #[kpc]
    vc = df['vc'].values #[km/s]
    vc_e = df['vc_e'].values #[km/s]

    vc_unc = np.sqrt( vc_e**2.0 + (0.01*vc)**2.0 ) #[km/s]

    #Select central curve to avoid biases caused by the bar, warp, LMC, etc.
    sel = fnc.numeric.within_equal(R, 5.25, 17.0) #[kpc]

    return {'R': R[sel],
            'vc': invi.units.kms_to_kpcMyr(vc[sel]),
            'vc_unc': invi.units.kms_to_kpcMyr(vc_unc[sel])}


#-----------------------------------------------------------------------------

def milky_way(R, grav_field, par, prm):
    """Evaluate circular velocity Milky Way.

    Note
    ----
    1)  Only valid for approximately R < 80 kpc due to disc integration limits."""
    if R >= 70.0:
        return np.nan
    return np.sqrt(-R*grav_field(1, R, 0.0, 0.0, par, prm)) #[kpc/Myr]

#-----------------------------------------------------------------------------

def eval_intersection(data, grav_field, par, prm):
    """Evaluate circular velocity at the positions given by the data.

    Note
    ----
    1)  The strength of this prior is proportional to the number of multiplied
        Gaussians. This number is arbitrary. If the evaluated Gaussians are
        added up, and the result divided by the number of Gaussians, this is
        equivalent to a single Gaussian. In this case, the prior has no
        strength to constrain the potential of the Milky Way because the
        stream stars are multiplied. Therefore, they dominate the fit."""

    n_ev = len(data['vc']['R'])
    ev = 1.0
    for i in range(n_ev):
        ev *= mwm.misc.gaussian(milky_way(data['vc']['R'][i], grav_field, par, prm),
                                data['vc']['vc'][i],
                                data['vc']['vc_unc'][i])
    return ev

#-----------------------------------------------------------------------------

def MOND_BTFR(par, prm):
    """Asymptotic rotational velocity according to MOND Baryonic Tully-Fisher relation [kpc/Myr]."""
    return (mwm.mass.milky_way_baryonic(par, prm)*mwm.gravitation.GN*mwm.gravitation.a0)**(1.0/4.0)

#-----------------------------------------------------------------------------
