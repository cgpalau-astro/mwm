import asdf
import numpy as np
import pandas as pd

import fnc
import invi
import mwm

pd.set_option('future.no_silent_downcasting', True)

#-----------------------------------------------------------------------------

def walkers(name):
    return np.load(name)["walkers"]


def sample(name):
    return fnc.monte_carlo.markov_chain.get_sample( walkers(name) )

#-----------------------------------------------------------------------------

def simulated_stream_FSR(file_name, prm):
    """Load simulated stream stars from an ASDF file in FSR [kpc]."""

    #Load petar simulation
    M68 = asdf.open(file_name, lazy_load=True)
    s_FSR = invi.dicts.dict_to_array(M68['stars']['phase_space']['FSR']['car'])

    #Leading arm
    l = np.asarray(M68['stars']['components']['leading'])

    #Cut stream
    phi_1 = np.asarray(M68['stars']['phase_space']['phi']['phi_1'])
    phi_1[phi_1>=200.0] -= 360.0 #[deg]
    phi_cut = fnc.numeric.within_equal(phi_1, *prm['metropolis']['density_model']['phi_1'])

    #Selection leading arm within phi_1 limits
    sel = l & phi_cut

    #Number of stars used in the density model
    n_stars = prm['metropolis']['density_model']['n_stars']

    #Close file
    M68.close()

    return s_FSR.T[sel][0:n_stars].T


def simulated_stream_FS(file_name, prm):
    #Load orbit and define splines
    orb_FSR = simulated_orbit_FSR(file_name, prm)
    spls = mwm.stream.define_splines(orb_FSR)

    #Load simulated stream stars and compute their l_min and positions in
    #Frenet-Serret reference frames
    st_FSR = simulated_stream_FSR(file_name, prm)
    l_min = mwm.stream.l_minimum_distance(st_FSR, spls)
    st_FS = mwm.stream.FSR_to_FS(st_FSR, l_min, spls)

    #l_min, st_FS = mwm.stream.convert_to_FS(st_FSR, spls)

    return l_min, st_FS

#-----------------------------------------------------------------------------

def simulated_orbit_FSR(file_name, prm):
    """Load globular cluster orbit in FSR coordinates from an ASDF file in FSR [kpc]."""

    #Load petar simulation
    M68 = asdf.open(file_name, lazy_load=True)

    #Globular cluster orbit
    ti = prm['metropolis']['orbit']['ti'] #[Myr]
    tf = prm['metropolis']['orbit']['tf'] #[Myr]
    orb_FSR = invi.dicts.dict_to_array(M68['gc']['orbit']['frw']['FSR']['car'])

    #Close file
    M68.close()

    #+1 included to finish at tf
    return orb_FSR.T[ti:tf+1].T


def simulated_orbit_ICRS(file_name, prm):
    """Load globular cluster orbit in ICRS coordinates from an ASDF file."""

    #Load petar simulation
    M68 = asdf.open(file_name, lazy_load=True)

    #Globular cluster orbit
    ti = prm['metropolis']['orbit']['ti'] #[Myr]
    tf = prm['metropolis']['orbit']['tf'] #[Myr]
    orb_ICRS = invi.dicts.dict_to_array(M68['gc']['orbit']['frw']['ICRS'])

    #Close file
    M68.close()

    #+1 included to finish at tf
    return orb_ICRS.T[ti:tf+1].T

#-----------------------------------------------------------------------------

def selection_phi(file_name, prm):
    df = pd.read_csv(file_name)

    lim_phi_1 = prm['stream']['phi_1']
    lim_phi_2 = prm['stream']['phi_2']

    phi_1 = df['phi_1'].values
    phi_1[phi_1>=200.0] -= 360.0 #[deg]

    phi_2 = df['phi_2'].values

    sel = fnc.numeric.within_equal(phi_1, *lim_phi_1) & fnc.numeric.within_equal(phi_2, *lim_phi_2) #[deg]

    return sel


def observed_stream_plxICRS_mean(file_name):
    """Load stream Gaia data.

    Note
    ----
    1)  [parallax, delta, alpha, mu_r, mu_delta, mu_alpha_str]
        [mas, deg, deg, km/s, mas/yr, mas/yr]

    2)  The following columns include a factor cos(delta) multiplied, but this is not indicated in the name:
        pmra = pmra* = pmra_str"""

    df = pd.read_csv(file_name)

    #Replace NAN to 0.0
    df.replace({'radial_velocity': {'NAN': 0.0}}, inplace=True)

    #Select columns
    df = df.filter(['parallax', 'dec', 'ra', 'radial_velocity', 'pmdec', 'pmra'])

    return df.to_numpy(dtype='float64').T


def observed_stream_plxICRS_covariance_matrix(file_name):
    """Load covariance matrix uncertainties for Gaia stars.

    Note
    ----
    1)  [parallax, delta, alpha, mu_r, mu_delta, mu_alpha_str]
        [mas, deg, deg, km/s, mas/yr, mas/yr]

    2)  https://gea.esac.esa.int/archive/documentation/GDR3/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html#gaia_source-visibility_periods_used

    3)  mu_alpha_str = mu_alpha * cos(delta)

    4)  The following columns include a factor cos(delta) multiplied, but this is not indicated in the name:
        ra_error = ra_error* = ra_error_str
        pmra_error = pmra_error* = pmra_error_str"""

    df = pd.read_csv(file_name)

    #Replace NAN to 0.0
    df.replace({'radial_velocity': {'NAN': 0.0}}, inplace=True)
    df.replace({'radial_velocity_error': {'NAN': 1000.0}}, inplace=True)

    df['dec_error'] = invi.units.mas_to_deg(df['dec_error'])
    df['ra_error'] = invi.units.mas_to_deg(df['ra_error'])/np.cos(invi.units.deg_to_rad(df['dec']))

    n = len(df)
    S = [[]]*n
    for i in range(n):

        S00 = df['parallax_error'][i]**2.0
        S01 = df['dec_error'][i] * df['parallax_error'][i] * df['dec_parallax_corr'][i]
        S02 = df['ra_error'][i] * df['parallax_error'][i] * df['ra_parallax_corr'][i]
        S03 = 0.0
        S04 = df['parallax_error'][i] * df['pmdec_error'][i] * df['parallax_pmdec_corr'][i]
        S05 = df['parallax_error'][i] * df['pmra_error'][i] * df['parallax_pmra_corr'][i]

        S11 = df['dec_error'][i]**2.0
        S12 = df['ra_error'][i] * df['dec_error'][i] * df['ra_dec_corr'][i]
        S13 = 0.0
        S14 = df['dec_error'][i] * df['pmdec_error'][i] * df['dec_pmdec_corr'][i]
        S15 = df['dec_error'][i] * df['pmra_error'][i] * df['dec_pmra_corr'][i]

        S22 = df['ra_error'][i]**2.0
        S23 = 0.0
        S24 = df['ra_error'][i] * df['pmdec_error'][i] * df['ra_pmdec_corr'][i]
        S25 = df['ra_error'][i] * df['pmra_error'][i] * df['ra_pmra_corr'][i]

        S33 = df['radial_velocity_error'][i]**2.0
        S34 = 0.0
        S35 = 0.0

        S44 = df['pmdec_error'][i]**2.0
        S45 = df['pmra_error'][i] * df['pmdec_error'][i] * df['pmra_pmdec_corr'][i]

        S55 = df['pmra_error'][i]**2.0

        Sds = np.array([[0.0, S01, S02, S03, S04, S05],
                        [0.0, 0.0, S12, S13, S14, S15],
                        [0.0, 0.0, 0.0, S23, S24, S25],
                        [0.0, 0.0, 0.0, 0.0, S34, S35],
                        [0.0, 0.0, 0.0, 0.0, 0.0, S45],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

        Sdi = Sds.T
        Sd = np.diag([S00, S11, S22, S33, S44, S55])
        S[i] = Sds + Sdi + Sd

    return np.array(S)


def observed_stream_phot(file_name):
    """Load stream photometric Gaia data.

    Note
    ----
    1)  [g_red, bprp_red]
        [mag, mag]"""

    df = pd.read_csv(file_name)

    #Select columns
    df = df.filter(['bp_rp', 'phot_g_mean_mag'])

    return df.to_numpy(dtype='float64').T

#-----------------------------------------------------------------------------

def _print_info(st_sim_FS, st_obs_m_plxICRS):
    print(f"[Info] Number stars density model = {len(st_sim_FS[0])}")
    print(f"[Info] Number observed stars = {len(st_obs_m_plxICRS[0])}")


def data(name_folder, prm, info=True):
    #Load MW circular velocity curve [kpc/Myr]
    vc = mwm.circular_velocity.load_zhou(f"{name_folder}/{prm['data']['circular_velocity']}")

    #Load simulated stream stars in Frenet-Serret reference frame
    l_min, st_sim_FS = simulated_stream_FS(f"{name_folder}/{prm['data']['stream_simulated']}", prm)

    #Load observed stream stars
    st_obs_folder = f"{name_folder}/{prm['data']['stream_observed']}"
    st_obs_m_plxICRS = observed_stream_plxICRS_mean(st_obs_folder)
    st_obs_S_plxICRS = observed_stream_plxICRS_covariance_matrix(st_obs_folder)

    #Select stars within phi_1 and phi_2 limits
    sel = selection_phi(st_obs_folder, prm)
    st_obs_m_plxICRS = st_obs_m_plxICRS.T[sel].T
    st_obs_S_plxICRS = st_obs_S_plxICRS[sel]

    if info:
        _print_info(st_sim_FS, st_obs_m_plxICRS)

    return {'vc': vc,
            'l_min': l_min,
            'st_sim_FS': st_sim_FS,
            'st_obs_m_plxICRS': st_obs_m_plxICRS,
            'st_obs_S_plxICRS': st_obs_S_plxICRS}

#-----------------------------------------------------------------------------
