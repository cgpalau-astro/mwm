import asdf
import pandas as pd
import numpy as np
import scipy
import pygaia.errors as pygaia_errors

import fnc
import invi
import invi.units as un

#-----------------------------------------------------------------------------

def photometry(file_name, st_plxICRS_dict):
    #Number stars
    n_stars = len(st_plxICRS_dict['parallax'])

    #Load simulated stars
    M68 = asdf.open(file_name, lazy_load=True)
    BPRP = np.asarray(M68['stars']['photometry']['BPRP'])
    G = np.asarray(M68['stars']['photometry']['G'])

    #Stars within the observable range
    selection = M68['stars']['mock']['selection']
    sel = selection & fnc.numeric.within_equal(G, 3.0, 5.0) #[mag]

    #Check that there are enough simulated stars
    if len(sel[sel]) < n_stars:
        raise ValueError('Number of simulated stars is smaller than the required number of stars.')

    #Definition dictionary
    st_phot = {}

    #Absolute magnitude
    st_phot['G'] = G[sel][0:n_stars]
    st_phot['BPRP'] = BPRP[sel][0:n_stars]

    #Apparent magnitude
    r = 1.0/st_plxICRS_dict['parallax']
    st_phot['g'] = invi.photometry.magnitudes.M_to_m(st_phot['G'], r)
    st_phot['bprp'] = st_phot['BPRP']

    #Mock reddening
    cmd37_correction = 0.0175 #[mag]
    red = invi.mock.reddening(st_plxICRS_dict, st_phot, cmd37_correction)
    st_phot['g_red'] = red['g_red']
    st_phot['bprp_red'] = red['bprp_red']

    #Close file
    M68.close()

    return st_phot

#-----------------------------------------------------------------------------

def _interpolation_data(name_file, bins=65, rng=np.array([[0.5, 1.2], [16.0, 21.0]])):

    #Load Loa catalogue
    df = pd.read_csv(name_file)

    #Gaia
    BPRP_red = df['BPRP_red'].values
    g_red = df['g_red'].values
    mu_r_unc =df['mu_r_unc'].values
    sel = np.isfinite(BPRP_red) & np.isfinite(g_red) & np.isfinite(mu_r_unc)

    #Cut nan
    BPRP_red = BPRP_red[sel]
    g_red = g_red[sel]
    mu_r_unc = mu_r_unc[sel]

    values, x_edges, y_edges, _binnumber = scipy.stats.binned_statistic_2d(BPRP_red,
                                                                           g_red,
                                                                           mu_r_unc,
                                                                           statistic='median',
                                                                           bins=bins,
                                                                           range=rng)

    assert np.all(np.isfinite(values))
    x_centers = (x_edges[:-1] + x_edges[1:])/2.0
    y_centers = (y_edges[:-1] + y_edges[1:])/2.0
    points = np.array([x_centers, y_centers])

    return points, values


def desi_loa_mu_r_unc(bprp, g, points, values):
    x = np.asarray([bprp, g]).T
    return scipy.interpolate.interpn(points, values, x, method='pchip')

#-----------------------------------------------------------------------------

def uncertainties(name_file, gdr, s_plxICRS, s_phot):
    """Gaia catalogue uncertainty simulation: gdr = 'dr3', 'dr4', 'dr5'.
    DESI Loa radial velocity uncertainty.

    Note
    ----
    1)  The uncertainties are computed for g_red an bprp_red."""
    #-----------------------------------------------------------
    #Data
    dec = s_plxICRS['delta']
    bprp_red = s_phot['bprp_red']
    g_red = s_phot['g_red']

    #Definition dictionaries
    plxICRS = {}

    #Parallax
    parallax_uas = pygaia_errors.astrometric.parallax_uncertainty(g_red, release=gdr) #[micro-arcseconds]
    plxICRS['parallax'] = un.micro_to_milli( parallax_uas ) #[mas]

    #Sky coordinates
    ra_cosdelta_unc, delta_unc = pygaia_errors.astrometric.position_uncertainty(g_red, release=gdr) #[micro-arcseconds]
    plxICRS['alpha'] = un.mas_to_deg( un.micro_to_milli( ra_cosdelta_unc / np.cos(un.deg_to_rad(dec)) ) ) #[deg]
    plxICRS['delta'] = un.mas_to_deg( un.micro_to_milli( delta_unc ) ) #[deg]

    #Proper motion
    mu_alpha_cosdelta_unc, mu_delta_unc = pygaia_errors.astrometric.proper_motion_uncertainty(g_red, release=gdr) #[micro-arcseconds/yr]
    plxICRS['mu_alpha_str'] = un.micro_to_milli( mu_alpha_cosdelta_unc ) #[mas/yr]
    plxICRS['mu_delta'] = un.micro_to_milli( mu_delta_unc ) #[mas/yr]

    #DESI radial velocity
    points, values =  _interpolation_data(name_file)
    plxICRS['mu_r'] = desi_loa_mu_r_unc(bprp_red, g_red, points, values)

    return plxICRS

#-----------------------------------------------------------------------------

def _norm_rvs(arr_loc, arr_scale, random_state):
    """Generate random samples when loc or scale are arrays including np.nan.

    Note
    ----
    1)  scipy.stats.norm.rvs is not defined for np.nan"""
    loc = np.copy(arr_loc)
    scale = np.copy(arr_scale)

    sel = np.isnan(arr_loc) | np.isnan(arr_scale)
    loc[sel] = 0.0
    scale[sel] = 0.0

    rvs = scipy.stats.norm.rvs(loc=loc, scale=scale, random_state=random_state)
    rvs[sel] = np.nan

    return rvs


def sample(s_plxICRS, s_unc, random_state):
    rng = np.random.default_rng(random_state)

    parallax = _norm_rvs(s_plxICRS['parallax'], s_unc['parallax'], invi.misc.seed(rng))
    delta = _norm_rvs(s_plxICRS['delta'], s_unc['delta'], invi.misc.seed(rng))
    alpha = _norm_rvs(s_plxICRS['alpha'], s_unc['alpha'], invi.misc.seed(rng))
    mu_r = _norm_rvs(s_plxICRS['mu_r'], s_unc['mu_r'], invi.misc.seed(rng))
    mu_delta = _norm_rvs(s_plxICRS['mu_delta'], s_unc['mu_delta'], invi.misc.seed(rng))
    mu_alpha_str = _norm_rvs(s_plxICRS['mu_alpha_str'], s_unc['mu_alpha_str'], invi.misc.seed(rng))

    return np.array([parallax, delta, alpha, mu_r, mu_delta, mu_alpha_str])

#-----------------------------------------------------------------------------
