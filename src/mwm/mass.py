import scipy
import numpy as np

import fnc

#----------------------------------------------------------------------------------

def density_exp_disc(x, y, z, sigma, a, h):
    R = np.sqrt(x**2 + y**2)
    return 0.5*sigma/h * np.exp(- R/a - np.abs(z)/h)


def exp_disc(sigma, a):
    return 2.0*np.pi*sigma*a**2.0

#----------------------------------------------------------------------------------

"""def fraction_thick_thin(sun, sigma_n, a_n, h_n, sigma_k, a_k, h_k):
    x = sun['R']
    y = 0.0
    z = sun['z']
    rho_n = density_exp_disc(x, y, z, sigma_n, a_n, h_n)
    rho_k = density_exp_disc(x, y, z, sigma_k, a_k, h_k)
    return rho_k/rho_n


def fraction_sigma(sun, sigma_n, a_n, h_n, sigma_k, a_k, h_k):
    return fraction_thick_thin(sun, sigma_n, a_n, h_n, sigma_k, a_k, h_k)*h_k/h_n"""

#----------------------------------------------------------------------------------

def _integral_spheroid(s, a, beta, gamma, rho_0, xi, rcut):
    return rho_0 * (s/a)**(-gamma) * (1.0 + s/a)**(gamma-beta) * np.exp(-(s/rcut)**xi) * s**2.0


def spheroid(R, a, q, beta, gamma, rho_0, xi, rcut):
    intg = scipy.integrate.quad(_integral_spheroid,
                                a=0.0,
                                b=R,
                                args=(a, beta, gamma, rho_0, xi, rcut),
                                limit=10_000)

    res, err = intg[0], intg[1]

    err_rel = err/res*100.0

    if err_rel > 1.0E-4:
        print(f"[Warning]: err_rel > 1.0E-4 for rho_0={rho_0} a={a} q={q} gamma={gamma} beta={beta} xi={xi} rcut={rcut}")

    return 4.0*np.pi*q*res

#----------------------------------------------------------------------------------

def dark_halo(R, a, q, beta, gamma, rho_0):
    return spheroid(R, a, q, beta, gamma, rho_0, 2.0, np.inf)

#----------------------------------------------------------------------------------

def bulge(a, q, beta, gamma, rho_0, xi, rcut):
    return spheroid(np.inf, a, q, beta, gamma, rho_0, xi, rcut)


def bulge_exact(a, q, beta, gamma, rho_0, xi, rcut):
    """Exact integral for gamma=0.0 and xi=2.0"""

    if gamma != 0.0:
        raise ValueError(f"gamma = {gamma} and it must be = 0.0")
    if xi != 2.0:
        raise ValueError(f"xi = {xi} and it must be = 2.0")

    f0 = -a**2.0/rcut**2.0
    f1 = 2.0*a**3.0*fnc.numeric.HypergeometricPFG([3.0/2.0, 2.0], [2.0 - beta/2.0, 5.0/2.0 - beta/2.0], f0)
    f2 = (beta - 3.0)*(beta - 2.0)*(beta - 1.0)
    f3 = a**beta*rcut**(2.0 - beta)/2.0
    f4 = -a*beta*scipy.special.gamma(1.0 - beta/2.0)
    f5 = fnc.numeric.HypergeometricPFG([1.0/2.0 + beta/2.0, 1.0 + beta/2.0], [3.0/2.0, beta/2.0], f0)
    f6 = rcut*scipy.special.gamma(3.0/2.0 - beta/2.0)
    f7 = fnc.numeric.HypergeometricPFG([1.0/2.0 + beta/2.0, beta/2.0], [1.0/2.0, beta/2.0 - 1.0/2.0], f0)

    return 4.0*np.pi*q*rho_0*(f1/f2 + f3*(f4*f5 + f6*f7))

#----------------------------------------------------------------------------------

def milky_way_enclosed(R, par, prm):
    """For R >> a_disc, a_bulge [kpc]"""
    prm_b = prm['bulge']
    mass_bulge = bulge_exact(prm_b['a'], prm_b['q'], prm_b['beta'], prm_b['gamma'], prm_b['rho_0'], prm_b['xi'], prm_b['rcut'])

    return dark_halo(R, par['dh']['a'], par['dh']['q'], prm['dh']['beta'], par['dh']['gamma'], par['dh']['rho_0']) + mass_bulge + exp_disc(par['d']['sigma'], par['d']['a'])


def milky_way_215_31(par, prm):
    """For R >> a_disc, a_bulge [kpc]"""
    prm_b = prm['bulge']
    mass_bulge = bulge_exact(prm_b['a'], prm_b['q'], prm_b['beta'], prm_b['gamma'], prm_b['rho_0'], prm_b['xi'], prm_b['rcut'])

    return dark_halo(215.31, par['dh']['a'], par['dh']['q'], prm['dh']['beta'], par['dh']['gamma'], par['dh']['rho_0']) + mass_bulge + exp_disc(par['d']['sigma'], par['d']['a'])

#----------------------------------------------------------------------------------

def milky_way_baryonic(par, prm):
    prm_b = prm['bulge']
    mass_bulge = bulge_exact(prm_b['a'], prm_b['q'], prm_b['beta'], prm_b['gamma'], prm_b['rho_0'], prm_b['xi'], prm_b['rcut'])

    return mass_bulge + exp_disc(par['d']['sigma'], par['d']['a'])

#----------------------------------------------------------------------------------
