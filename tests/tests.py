"""Definition of tests.

Note
----
1)  Run pytest from 'mw_model' folder: 'python3.11 -m pytest -Wall -vs --durations=0 lib/mw_model/tests/tests.py'

    -Wall : show all warnings
    -x : stops after first failure
    -v : verbose output
    -s : prints output from print()
    --durations=0 : Print elapsed time for each test

    -k 'name_test_1 and name_test_2' : Run name_test_1 and name_test_2 only.
    -k 'not name_test_1 and not name_test_2' : Exclude name_test_1 and name_test_2.

2)  Name of the test functions has to start with 'test_'.

3)  Decorator to skip test: import pytest ; @pytest.mark.skip(reason="")

4)  pylint tests/tests.py --disable={C0301,C0103,C0116,C0415}"""

#import pytest

#-----------------------------------------------------------------------------

import copy
import tomllib
import hashlib
import numpy as np
import scipy
import pandas as pd

import agama
import galpy.potential

import fnc
import invi
import invi.units as un
import mwm


#Load parameters file
with open("data/parameters.toml", "rb") as f:
    prm = tomllib.load(f)


#Set units Agama [M_sun, kpc, Kpc/Myr]
agama.setUnits(mass=1.0, length=1.0, velocity=invi.units.kpcMyr_to_kms(1.0))


def compute_checksums(files):
    checksum = []
    for item in files:
        with open(item, "rb") as f:
            digest = hashlib.file_digest(f, "sha256")
            checksum.append(digest.hexdigest())
    return checksum


def rnd_psdm(rng, dim=6):
    """Random positive semi-definite matrix."""
    M = rng.random((dim,dim))
    return np.dot(M, M.T)


def rnd_v(rng, dim=6):
    """Random vector"""
    return rng.random(dim)

#-----------------------------------------------------------------------------

"""def test_mcmc():

    #Equality elements
    sample = mwm.load.sample("data/results/walkers.npz")
    sample_original = mwm.load.sample("tests/results_reference/walkers.npz")

    dim = len(sample)
    for i in range(dim):
        assert np.all( sample[i] == sample_original[i] )

    #Equality files
    checksums = compute_checksums(['data/results/walkers.npz',
                                   'tests/results_reference/walkers.npz'])
    assert checksums[0] == checksums[1]"""

#-----------------------------------------------------------------------------

def test_data_files():

    files = ["data/M68/observations_stream_GDR3.csv",
             "data/M68/observations_stream_GDR3_DESI.csv",
             "data/M68/M68_3040_mwm.asdf",
             "data/M68/observations_globular_cluster_GDR3.zip",
             #"data/circular_velocity/eilers.csv",
             #"data/circular_velocity/huang.csv",
             #"data/circular_velocity/jiao.csv",
             #"data/circular_velocity/ou.csv",
             #"data/circular_velocity/wang.csv",
             "data/circular_velocity/zhou.csv"]

    checksums = ['bf4196b848e2414c154c5633027b02372c1f40e3e0c028860b2d6b841bba2f0f',
                 '5d7244479ed44d62543f9782c99b53e3849db420b1d4c9f7e2d7864553c5eccc',
                 '2a0b96681d5f0acf743256a26a60bf530ba59ac7aa31a2e0d329cebaf4d50cf1',
                 '50dbeb6cefaf5611d1c69fbe3e5d48db951e157e6a6e22fd57aefd76badbfb54',
                 #'03ee84c5b3b22bc4d8b483969c381d60b4108eca2c7d52e640863905998655a2',
                 #'a17eb0f51abd6d68d23ea24cfad6711bded43e6dc3323f84698b241ace09905c',
                 #'ee64a6fb5c5fd77cb94e36cf75f52860b6d7d4f49fb7e24a6cb6a789404552bc',
                 #'aa07278a5beb32d9e4c1ac30b1e88123b18a84a84475dc6a74a8eb90fe768774',
                 #'baf724c18db5b8d4061473ab319265e5ce9035557220b9e0f8f4928018f1d2b6',
                 'aa2778dd58ba6f3b9b0e68c8202b184d9673d071d2b58d436bcd524e4c7e6181']

    assert compute_checksums(files) == checksums

#-----------------------------------------------------------------------------

def _pdf(x, mean, std, bounds):
    if fnc.monte_carlo.markov_chain.within_bounds(x, bounds):
        return mwm.misc.gaussian(x, mean, std)
    return 0.0


def test_markov_chain():
    #Definition Gaussian distribution
    mean = 1.0
    std = np.sqrt(0.05)

    options = {'seed': 0,
               'number_steps': 50_000,
               'init_steps': 10_000,
               'x0': (1.4,),
               'std_x0': (0.0,),
               'step_size': (0.06,),
               'bounds': ((-0.5, 2.5), )}

    #Run mcmc
    walkers = fnc.monte_carlo.markov_chain.run(options, _pdf, args=(mean, std, options['bounds']), progress=False, n_walkers=4, n_cpus=4)
    sample = fnc.monte_carlo.markov_chain.get_sample(walkers)

    #Kolmogorov-Smirnov test
    cdf = scipy.stats.norm(loc=mean, scale=std).cdf
    ks_stat = fnc.stats.kolmogorov_smirnov.test(sample[0], cdf)
    assert fnc.stats.kolmogorov_smirnov.result(sample[0], ks_stat)

#-----------------------------------------------------------------------------

def test_gaussian():

    loc = 1.23
    scale = 0.56

    x = 0.89124

    assert scipy.stats.norm(loc, scale).pdf(x) == mwm.misc.gaussian(x, loc, scale)


def test_multivariate_gaussian():

    rng = np.random.default_rng(128)

    x = rnd_v(rng)
    m = rnd_v(rng)
    S = rnd_psdm(rng)

    res = mwm.exp.multiple_multivariate_gaussian(x, [m,], [S,])
    res_scipy = scipy.stats.multivariate_normal(m, S).pdf(x)

    assert np.isclose(res_scipy, res)


def test_eval_density_star():

    rng = np.random.default_rng(124)

    n = 100

    den_m = np.array([rnd_v(rng) for _ in range(n)])
    den_S = np.array([rnd_psdm(rng) for _ in range(n)])

    s_m = rnd_v(rng)
    s_S = rnd_psdm(rng)

    res_scipy = 0.0
    for i in range(n):
        res_scipy += scipy.stats.multivariate_normal(den_m[i], s_S + den_S[i]).pdf(s_m)
    res_scipy /= n

    res = mwm.exp.eval_density_star(s_m, s_S, den_m, den_S)

    assert np.isclose(res_scipy, res)

#-----------------------------------------------------------------------------

def test_covariance_matrix():
    #Random sample with weights
    n = 1000
    seed = 775
    sample = scipy.stats.norm(loc=1.0, scale=0.1).rvs(size=(6,n), random_state=seed)
    aweights = scipy.stats.norm(loc=0.3, scale=0.04).rvs(size=n, random_state=seed+1)

    ratio = mwm.stream.cov(sample, aweights=aweights)/np.cov(sample, aweights=aweights)
    assert np.all( np.isclose(ratio, 1.0) )


def test_distance_matrix():
    #p = [x, y, z]
    p0 = np.array([0.0, 0.0, 0.0])
    p1 = np.array([1.0, 1.0, 0.0])
    p2 = np.array([1.0, 0.0, 0.0])
    data = np.array([p0, p1, p2])
    d = mwm.stream._distance_matrix(data, data)

    assert np.all(np.diag(d) == 0.0)
    assert np.all(d == d.T)
    assert d[0,1] == np.sqrt(2.0)
    assert d[0,2] == 1.0
    assert d[1,2] == 1.0

#-----------------------------------------------------------------------------

def test_frenet_serret():

    #Load orbit M68
    orb_FSR = mwm.load.simulated_orbit_FSR("data/M68/M68_3040_mwm.asdf", prm)
    spls = mwm.stream.define_splines(orb_FSR)

    #Load stream simulation
    st_FSR = mwm.load.simulated_stream_FSR("data/M68/M68_3040_mwm.asdf", prm)

    l_min = mwm.stream.l_minimum_distance(st_FSR, spls)
    w_FS = mwm.stream.FSR_to_FS(st_FSR, l_min, spls)
    w_FSR = mwm.stream.FS_to_FSR(w_FS, l_min, spls)
    assert np.all(np.isclose(st_FSR, w_FSR))

    l_min = mwm.stream.l_minimum_distance(st_FSR, spls)
    st_FS = mwm.stream.FSR_to_FS(st_FSR, l_min, spls)
    w_FSR = mwm.stream.FS_to_FSR(st_FS, l_min, spls)
    assert np.all(np.isclose(st_FSR, w_FSR))


def test_orbit_splines():

    #Copy prm
    prm_mod = copy.deepcopy(prm)

    #Reference orbit computed with Galpy
    orb_ref_ICRS = mwm.load.simulated_orbit_ICRS("data/M68/M68_3040_mwm.asdf", prm_mod)

    #Parameters
    sun = {'R': 8.275, 'U': 11.1, 'V': 12.24, 'W': 7.25}
    b = {'rho_0': 5.3E6, 'a': 8.0, 'q': 1.0, 'beta': 1.8, 'gamma': 1.8, 'xi': 2.0, 'rcut': 1.9}
    d = {'M': 6.8E10, 'a': 3.0, 'h': 0.28}
    dh = {'rho_0': 1.05E7, 'beta': 3.0, 'gamma': 1.0, 'a': 16.0, 'q': 1.0}
    M68 = {'r': 10.404, 'vr': -92.07, 'mu_delta': 1.779, 'mu_alpha_str': -2.739}

    par = {'sun': sun, 'd': d, 'dh': dh, 'M68': M68}

    #Bulge
    prm_mod['bulge'] = b

    #Disc
    prm_mod['d'] = {'a': d['a'], 'h': d['h']}

    #Orbit integration time
    prm_mod['metropolis']['orbit']['ti'] = 0 #[Myr]
    prm_mod['metropolis']['orbit']['tf'] = 60 #[Myr]

    #Velocity Local Standard of Rest
    v_LSR = mwm.circular_velocity.milky_way(par['sun']['R'], mwm.validation.gravitation.g_mw, par, prm_mod)

    #Sun position
    sun = copy.deepcopy(par['sun'])
    sun['z'] = prm_mod['sun']['z']

    #Initial position globular cluster
    gc_ICRS = np.array([par['M68']['r'],
                        prm_mod['M68']['delta'],
                        prm_mod['M68']['alpha'],
                        par['M68']['vr'],
                        par['M68']['mu_delta'],
                        par['M68']['mu_alpha_str']])
    gc_FSR = invi.coordinates.ICRS_to_FSR(gc_ICRS, sun, v_LSR)

    #Orbit
    orb_FSR = mwm.orbit.integrate(gc_FSR, mwm.validation.gravitation.g_mw, par, prm_mod)
    orb_ICRS = invi.coordinates.FSR_to_ICRS(orb_FSR, sun, v_LSR)

    #The orbits are compared at the beginning and at the end because they are
    #not evaluated at the same points.

    #Initial condition
    assert np.all( np.isclose(orb_ref_ICRS.T[0].T/orb_ICRS.T[0].T, 1.0) )

    #End position
    assert np.all( np.isclose(orb_ref_ICRS.T[-1].T/orb_ICRS.T[-1].T, 1.0, rtol=2E-3) )

    #Define splines
    spls = mwm.stream.define_splines(orb_ICRS)

    #Evaluate splines
    n_eval = prm_mod['metropolis']['orbit']['n_steps']
    l = np.linspace(0.0, 1.0, n_eval)
    orb_spls_ICRS = []
    for i in range(6):
        orb_spls_ICRS.append(scipy.interpolate.splev(l, spls[i], der=0))

    assert np.all( np.isclose(orb_ICRS/orb_spls_ICRS, 1.0) )


def test_l_minim():

    #Reference orbit computed with Galpy
    orb_FSR = mwm.load.simulated_orbit_FSR("data/M68/M68_3040_mwm.asdf", prm)

    #Splines  orbit
    spls = mwm.stream.define_splines(orb_FSR)

    n = 40
    l = np.linspace(0.0, 1.0, n)
    w_FSR = [[]]*n
    for i in range(n):
        x_FSR = mwm.stream.evaluate_splines_x(l[i], spls)
        v_FSR = mwm.stream.evaluate_splines_v(l[i], spls)
        w_FSR[i] = np.concatenate((x_FSR, v_FSR))
    w_FSR = np.array(w_FSR).T

    l_min = mwm.stream.l_minimum_distance(w_FSR, spls)

    #The first element is np.nan
    assert np.all( np.isclose(l_min[1:-1]/l[1:-1], 1.0) )

#-----------------------------------------------------------------------------

def test_dict():

    x0_dict = prm['metropolis']['x0']
    x0_arr = mwm.dicts.dict_to_array(x0_dict)

    assert x0_dict == mwm.dicts.array_to_dict(x0_arr)

#-----------------------------------------------------------------------------

def test_c_integral():
    z = np.pi
    a = mwm.misc.gamma(z)
    b = scipy.special.gamma(z)
    assert np.isclose(a, b)

#-----------------------------------------------------------------------------

def test_agama_units():
    #Gravitational constant
    assert np.isclose(agama.G, mwm.gravitation.GN)

#-----------------------------------------------------------------------------

def exp_disc_galpy(x, y, z, sigma, a, h):

    a = un.kpc_to_uL(a)
    h = un.kpc_to_uL(h)
    sigma = un.Msuninvkpc2_to_uMinvuL2(sigma)

    x = un.kpc_to_uL(x)
    y = un.kpc_to_uL(y)
    z = un.kpc_to_uL(z)
    R = np.sqrt(x**2 + y**2)

    potential = galpy.potential.DoubleExponentialDiskPotential(amp=sigma*0.5/h, hr=a, hz=h)

    density = un.uMinvuL3_to_Msuninvkpc3(potential.dens(R, z))

    mass = un.uM_to_Msun(potential.mass(1_000_000))

    fR = un.uLinvUT2_to_kpcinvMyr2(potential.Rforce(R, z))
    fx = fR/R*x
    fy = fR/R*y
    fz = un.uLinvUT2_to_kpcinvMyr2(potential.zforce(R, z))

    return density, mass, np.array([fx, fy, fz])


def exp_disc_agama(x, y, z, sigma, a, h):

    potential = agama.Potential(type="Disk",
                                surfaceDensity=sigma,
                                scaleRadius=a,
                                scaleHeight=h,
                                sersicIndex=1,
                                innerCutoffRadius=0.0)

    density = potential.density([x, y, z])
    mass = potential.totalMass()
    g = potential.force([x, y, z])

    return density, mass, g


def test_exp_disc():

    sigma = 1.15E9
    a = 3.0
    h = 0.3

    x = 0.5
    y = 0.75
    z = 0.3

    density = mwm.mass.density_exp_disc(x, y, z, sigma, a, h)
    mass = mwm.mass.exp_disc(sigma, a)
    g_c = np.array([mwm.gravitation.g_exp_disc(i, x, y, z, sigma, a, h) for i in range(1,4,1)])
    g_py = np.array([mwm.gravitation.g_exp_disc_python(i, x, y, z, sigma, a, h) for i in range(1,4,1)])

    density_galpy, mass_galpy, g_galpy = exp_disc_galpy(x, y, z, sigma, a, h)
    density_agama, mass_agama, g_agama = exp_disc_agama(x, y, z, sigma, a, h)

    rtol = 9E-5

    for item in [mass_galpy/mass, density_galpy/density, g_galpy/g_c, g_galpy/g_py]:
        assert np.all( np.isclose(item, 1.0, rtol) )

    rtol = 5E-4

    for item in [mass_agama/mass, density_agama/density, g_agama/g_c, g_agama/g_py]:
        assert np.all( np.isclose(item, 1.0, rtol) )

    assert np.all( np.isclose(g_py/g_c, 1.0) )

#-----------------------------------------------------------------------------

def test_miyamoto_nagai_disc():

    #Disc properties
    mass = 6.8E10
    a = 3.0
    h = 0.28

    #Definition Agama disc
    disc_agama = agama.Potential(type="MiyamotoNagai",
                                 mass=mass,
                                 scaleRadius=a,
                                 scaleHeight=h)

    #Position [x, y, z] kpc
    x = np.array([8.0, 1.0, 0.05])

    g_agama = disc_agama.force(x)

    g = np.array([mwm.gravitation.g_mn_disc(i, x[0], x[1], x[2], mass, a, h) for i in range(1,4,1)])

    assert np.all( np.isclose(g_agama, g, rtol=5E-5) )

#-----------------------------------------------------------------------------

def dh_galpy(x, y, z, a, q, beta, gamma, rho_0):

    a = un.kpc_to_uL(a)
    rho_0 = un.Msuninvkpc3_to_uMinvuL3(rho_0)

    x = un.kpc_to_uL(x)
    y = un.kpc_to_uL(y)
    z = un.kpc_to_uL(z)
    R = np.sqrt(x**2 + y**2)

    potential = galpy.potential.TwoPowerTriaxialPotential(amp=rho_0*4.0*np.pi*a**3, a=a, b=1.0, c=q, beta=beta, alpha=gamma)

    mass = un.uM_to_Msun(potential.mass(un.kpc_to_uL(215.31)))

    fR = un.uLinvUT2_to_kpcinvMyr2(potential.Rforce(R, z))
    fx = fR/R*x
    fy = fR/R*y
    fz = un.uLinvUT2_to_kpcinvMyr2(potential.zforce(R, z))

    return mass, np.array([fx, fy, fz])


def dh_agama(x, y, z, a, q, beta, gamma, rho_0, xi, rcut):

    #Definition Agama dark halo
    potential = agama.Potential(type="Spheroid",
                                densityNorm=rho_0,
                                scaleRadius=a,
                                alpha=1.0,
                                beta=beta,
                                gamma=gamma,
                                cutoffStrength=xi,
                                outerCutoffRadius=rcut,
                                q=q)

    mass = potential.enclosedMass(215.31)

    return mass, potential.force([x, y, z])


def test_dark_halo():

    #Dark halo properties
    rho_0 = 2.2E7
    a = 18.0
    gamma = 0.25
    beta = 3.0
    q = 0.8
    rcut = np.inf
    xi = 2.0

    #Position [x, y, z] kpc
    x = np.array([8.0, 1.0, 0.05])


    _mass_agama, g_agama = dh_agama(x[0], x[1], x[2], a, q, beta, gamma, rho_0, xi, rcut)
    mass_galpy, g_galpy = dh_galpy(x[0], x[1], x[2], a, q, beta, gamma, rho_0)

    mass = mwm.mass.dark_halo(215.31, a, q, beta, gamma, rho_0)
    g_c = np.array([mwm.gravitation.g_dark_halo(i, x[0], x[1], x[2], a, q, beta, gamma, rho_0) for i in range(1,4,1)])
    g_py = np.array([mwm.gravitation.g_spheroid(i, x[0], x[1], x[2], a, q, beta, gamma, rho_0, xi, rcut) for i in range(1,4,1)])

    rtol = 1E-4

    #assert np.isclose(mass, mass_agama, rtol) #Agama does no pass this test
    assert np.isclose(mass, mass_galpy)

    assert np.all( np.isclose(g_agama, g_c, rtol) )
    assert np.all( np.isclose(g_agama, g_py, rtol) )

    assert np.all( np.isclose(g_galpy, g_c, rtol) )
    assert np.all( np.isclose(g_galpy, g_py, rtol) )

    assert np.all( np.isclose(g_py, g_c, rtol) )

#-----------------------------------------------------------------------------

def test_bulge():

    #Bulge properties
    rho_0 = prm['bulge']['rho_0']
    a = prm['bulge']['a']
    rcut = prm['bulge']['rcut']
    gamma = prm['bulge']['gamma']
    beta = prm['bulge']['beta']
    xi = prm['bulge']['xi']
    q = prm['bulge']['q']

    #Definition Agama bulge
    b_agama = agama.Potential(type="Spheroid",
                              densityNorm=rho_0,
                              scaleRadius=a,
                              alpha=1.0,
                              beta=beta,
                              gamma=gamma,
                              cutoffStrength=xi,
                              outerCutoffRadius=rcut,
                              q=q)

    #Position [x, y, z] kpc
    x = np.array([8.0, 1.0, 0.05])

    #Gravitational force
    g_agama = b_agama.force(x)
    g_c = np.array([mwm.gravitation.g_bulge(i, x[0], x[1], x[2], a, q, beta, gamma, rho_0, xi, rcut) for i in range(1,4,1)])
    g_py = np.array([mwm.gravitation.g_spheroid(i, x[0], x[1], x[2], a, q, beta, gamma, rho_0, xi, rcut) for i in range(1,4,1)])

    assert np.all( np.isclose(g_agama, g_c, rtol=1E-4) )
    assert np.all( np.isclose(g_c, g_py) )

    #Mass
    mass_agama = b_agama.enclosedMass(100.0) #[kpc]
    mass_integral = mwm.mass.bulge(a, q, beta, gamma, rho_0, xi, rcut)
    mass_exact = mwm.mass.bulge_exact(a, q, beta, gamma, rho_0, xi, rcut)

    assert np.isclose(mass_integral/mass_agama, mass_exact/mass_agama)

#-----------------------------------------------------------------------------

def test_globular_cluster_position():
    #Load globular cluster data
    df = pd.read_csv('data/M68/observations_globular_cluster_GDR3.zip')

    ra = np.mean(df['dec'])/prm['M68']['delta']
    dec = np.mean(df['ra'])/prm['M68']['alpha']
    pmdec = np.mean(df['pmdec'])/prm['metropolis']['prior']['M68']['mu_delta'][0]
    pmra = np.mean(df['pmra'])/prm['metropolis']['prior']['M68']['mu_alpha_str'][0]

    assert np.all( np.isclose([ra, dec, pmdec, pmra], 1.0, rtol=6E-3) )


def test_gaia_covariance_matrix():

    import pygaia.utils

    #Load GDR3-DESI stream stars
    df = pd.read_csv("data/M68/observations_stream_GDR3.csv")
    df.replace({'radial_velocity': {'NAN': 0.0}}, inplace=True)
    df.replace({'radial_velocity_error': {'NAN': 0.0}}, inplace=True)

    cols = ['ra_error', 'dec_error', 'parallax_error',
            'pmra_error', 'pmdec_error', 'ra_dec_corr',
            'ra_parallax_corr', 'ra_pmra_corr', 'ra_pmdec_corr',
            'dec_parallax_corr', 'dec_pmra_corr', 'dec_pmdec_corr',
            'parallax_pmra_corr', 'parallax_pmdec_corr', 'pmra_pmdec_corr']

    cvec = []
    for col in cols:
        cvec.append(df[col].values)
    cvec = np.array(cvec).T

    #[ra*, dec, parallax, pmra*, pmdec, vr]
    #[mas, mas, mas, mas/yr, mas/yr, km/s]
    S_pygaia = pygaia.utils.construct_covariance_matrix(cvec,
                                                        df['parallax'].values,
                                                        df['radial_velocity'].values,
                                                        df['radial_velocity_error'].values)
    #Pygaia gives ra* = ra_str
    cosd = np.cos(invi.units.deg_to_rad(df['dec'].values))
    #------------------------------------------------------
    #[parallax, delta, alpha, mu_r, mu_delta, mu_alpha_str]
    #[mas, deg, deg, km/s, mas/yr, mas/yr]
    S_ICRS = mwm.load.observed_stream_plxICRS_covariance_matrix("data/M68/observations_stream_GDR3.csv")
    #------------------------------------------------------
    for i in range(len(S_ICRS)):
        #------------------------------------
        #Parallax [mas^2]
        S00 = S_ICRS[i][0,0]/S_pygaia[i][2,2]

        #Parallax-delta [deg*mas]
        S01 = S_ICRS[i][0,1]/invi.units.mas_to_deg(S_pygaia[i][2,1])

        #Parallax-alpha [deg*mas]
        S02 = S_ICRS[i][0,2]/invi.units.mas_to_deg(S_pygaia[i][2,0]/cosd[i])

        #Parallax-mu_delta [mas^2/yr]
        S04 = S_ICRS[i][0,4]/S_pygaia[i][2,4]

        #Parallax-mu_alpha_str [mas^2/yr]
        S05 = S_ICRS[i][0,5]/S_pygaia[i][2,3]
        #------------------------------------
        #delta [deg^2]
        S11 = S_ICRS[i][1,1]/invi.units.mas_to_deg(invi.units.mas_to_deg(S_pygaia[i][1,1]))

        #delta-alpha [deg^2]
        S12 = S_ICRS[i][1,2]/invi.units.mas_to_deg(invi.units.mas_to_deg(S_pygaia[i][1,0]/cosd[i]))

        #delta-mu_delta [deg*mas/yr]
        S14 = S_ICRS[i][1,4]/invi.units.mas_to_deg(S_pygaia[i][1,4])

        #delta-mu_alpha_str [deg*mas/yr]
        S15 = S_ICRS[i][1,5]/invi.units.mas_to_deg(S_pygaia[i][1,3])
        #------------------------------------
        #alpha [deg^2]
        S22 = S_ICRS[i][2,2]/invi.units.mas_to_deg(invi.units.mas_to_deg(S_pygaia[i][0,0]/cosd[i]/cosd[i]))

        #alpha-mu_delta [deg*mas/yr]
        S24 = S_ICRS[i][2,4]/invi.units.mas_to_deg(S_pygaia[i][0,4]/cosd[i])

        #alpha-mu_alpha_str [deg*mas/yr]
        S25 = S_ICRS[i][2,5]/invi.units.mas_to_deg(S_pygaia[i][0,3]/cosd[i])
        #------------------------------------
        #mu_delta [mas^2/yr^2]
        S44 = S_ICRS[i][4,4]/S_pygaia[i][4,4]

        #mu_delta-mu_alpha_str [mas^2/yr^2]
        S45 = S_ICRS[i][4,5]/S_pygaia[i][4,3]
        #------------------------------------
        #mu_alpha_str [mas^2/yr^2]
        S55 = S_ICRS[i][5,5]/S_pygaia[i][3,3]
        #------------------------------------

        assert np.all( np.isclose([S00, S01, S02, S04, S05, S11, S12, S14, S15, S22, S24, S25, S44, S45, S55], 1.0) )

#-----------------------------------------------------------------------------

def test_posterior():
    #Copy parameters to test immutability
    prm_copy = copy.deepcopy(prm)

    #Load stream stars
    data = mwm.load.data('data', prm, info=False)

    #Load options for MCMC
    options = mwm.misc.get_options(prm)

    x0 = options['x0']
    bounds = options['bounds']

    #x0 is within bounds and finite
    p = mwm.posterior.pdf(x0, prm, bounds, data)
    assert (p != 0.0) & np.isfinite(p)

    #Test out of bounds
    x_new = None
    for i in range(len(x0)):
        x_new = x0[i]
        x0[i] = bounds[i][0] - 0.2
        assert mwm.posterior.pdf(x0, prm, bounds, data) == 0.0
        x0[i] = bounds[i][1] + 0.2
        assert mwm.posterior.pdf(x0, prm, bounds, data) == 0.0
        x0[i] = x_new

    #Test immutability prm
    options['number_steps'] = 5

    _walkers = fnc.monte_carlo.markov_chain.run(options,
                                                mwm.posterior.pdf,
                                                args=(prm, options['bounds'], data),
                                                progress=False,
                                                n_cpus=4)

    assert prm == prm_copy

#-----------------------------------------------------------------------------
