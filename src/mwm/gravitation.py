import pathlib
import ctypes as c
import numpy as np
import scipy

import mwm

#----------------------------------------------------------------------------------

#Universal Gravitational Constant
GN = 4.4987E-12 #[kpc**3/M_sun/Myr**2]

#MOND constant (1.2E-10 [m/s^2])
a0 = 0.003872920970590559 #[kpc/Myr^2]

#----------------------------------------------------------------------------------

#Absolute path to master.so:
base_path = pathlib.Path(__file__).parent
file_path = (base_path / "lib.so").resolve()

C = c.CDLL(file_path)

#C implementations spheroid
C.g_spheroid.argtypes = [c.c_int, c.c_double, c.c_double, c.c_double, c.c_double, c.c_double, c.c_double, c.c_double, c.c_double, c.c_double, c.c_double]
C.g_spheroid.restype = c.c_double

#C implementations exponential disc
C.g_exp_disc.argtypes = [c.c_int, c.c_double, c.c_double, c.c_double, c.c_double, c.c_double, c.c_double]
C.g_exp_disc.restype = c.c_double

#C implementations Miyamoto-Nagai disc
C.g_mn_disc.argtypes = [c.c_int, c.c_double, c.c_double, c.c_double, c.c_double, c.c_double, c.c_double]
C.g_mn_disc.restype = c.c_double

#----------------------------------------------------------------------------------

def g_dark_halo(i, x, y, z, a, q, beta, gamma, rho_0):
    """Dark halo gravitational field in Cartesian coordinates implemented in c.

    Note
    ----
    1)  i={1, 2, 3} = {x, y, z}"""
    return C.g_spheroid(i, x, y, z, a, q, beta, gamma, rho_0, 2.0, 0.0)


def g_bulge(i, x, y, z, a, q, beta, gamma, rho_0, xi, rcut):
    """Bulge gravitational field in Cartesian coordinates implemented in c.

    Note
    ----
    1)  i={1, 2, 3} = {x, y, z}"""
    return C.g_spheroid(i, x, y, z, a, q, beta, gamma, rho_0, xi, rcut)


def g_exp_disc(i, x, y, z, sigma, a, h):
    """Exponential disc gravitational field in Cartesian coordinates implemented in c.

    Note
    ----
    1)  i={1, 2, 3} = {x, y, z}
    2)  Only valid for approximately R<80 kpc"""
    return C.g_exp_disc(i, x, y, z, sigma, a, h)


def g_mn_disc(i, x, y, z, M, a, h):
    """Miyamoto-Nagai disc gravitational filed in Cartesian coordinates implemented in c.

    Note
    ----
    1)  i={1, 2, 3} = {x, y, z}"""
    return C.g_mn_disc(i, x, y, z, M, a, h)

#----------------------------------------------------------------------------------

def g_mw(i, x, y, z, par, prm):
    """Milky Way gravitational force."""

    d = g_exp_disc(i, x, y, z, par['d']['sigma'], par['d']['a'], par['d']['h'])

    dh = g_dark_halo(i, x, y, z,
                     par['dh']['a'],
                     par['dh']['q'],
                     prm['dh']['beta'],
                     par['dh']['gamma'],
                     par['dh']['rho_0'])

    b = g_bulge(i, x, y, z,
                prm['bulge']['a'],
                prm['bulge']['q'],
                prm['bulge']['beta'],
                prm['bulge']['gamma'],
                prm['bulge']['rho_0'],
                prm['bulge']['xi'],
                prm['bulge']['rcut'])

    return d + dh + b


def g_mw_baryons(i, x, y, z, par, prm):
    """Milky Way baryonic gravitational force."""

    d = g_exp_disc(i, x, y, z, par['d']['sigma'], par['d']['a'], par['d']['h'])

    b = g_bulge(i, x, y, z,
                prm['bulge']['a'],
                prm['bulge']['q'],
                prm['bulge']['beta'],
                prm['bulge']['gamma'],
                prm['bulge']['rho_0'],
                prm['bulge']['xi'],
                prm['bulge']['rcut'])

    return d + b

#----------------------------------------------------------------------------------

def Kz(R, z, par, prm):
    """Total surface mass density at R and z."""
    K_z = g_mw(3, R, 0.0, z, par, prm) #[kpc/Myr^2]

    f = (2.0*np.pi*GN)*1000.0**2 #[kpc*pc^2/M_sun/Myr^2]

    return -K_z/f #M_sun/pc


def Kz_baryons(R, z, par, prm):
    """Baryonic surface mass density at R and z."""
    K_z = g_mw_baryons(3, R, 0.0, z, par, prm) #[kpc/Myr^2]

    f = (2.0*np.pi*GN)*1000.0**2 #[kpc*pc^2/M_sun/Myr^2]

    return -K_z/f #M_sun/pc

#----------------------------------------------------------------------------------
#
#
#
#
#
#----------------------------------------------------------------------------------
#Python implementations for testing purpose

def _integral_spheroid(tau, i, x, y, z, a, q, beta, gamma, xi, rcut):

    c1 = 1.0 + tau
    c2 = 1.0 + tau
    c3 = q*q + tau

    S = np.sqrt(x*x/c1 + y*y/c2 + z*z/c3)

    P = (S/a)**(-gamma) * (1.0 + S/a)**(gamma-beta) * np.exp(-(S/rcut)**xi)

    f = P/np.sqrt(c1*c2*c3)

    if i == 1:
        return f/c1
    if i == 2:
        return f/c2
    if i == 3:
        return f/c3

    return -1


def g_spheroid(i, x, y, z, a, q, beta, gamma, rho_0, xi, rcut):
    """It is equivalent to the c implementation."""

    intg = scipy.integrate.quad(_integral_spheroid,
                                a=0.0,
                                b=np.inf,
                                args=(i, x, y, z, a, q, beta, gamma, xi, rcut),
                                limit=10_000,
                                #full_output=1,
                                epsrel=1E-18)

    f = -2.0*np.pi*1.0*q*rho_0*GN *intg[0]

    if i == 1:
        return f*x
    if i == 2:
        return f*y
    if i == 3:
        return f*z

    return -1


def _integral_exp_disc_R(tau, R, z, a, h):
    f0 = scipy.special.j1(tau*R)
    f1 = tau/(1.0 + a**2.0*tau**2.0)**(3.0/2.0)
    f2 = np.exp(-tau*np.abs(z)) - h*tau*np.exp(-np.abs(z)/h)
    f3 = 1.0 - tau**2.0*h**2.0
    return f0*f1*f2/f3


def _integral_exp_disc_z(tau, R, z, a, h):
    f0 = scipy.special.j0(tau*R)
    f1 = tau/(1.0 + a**2.0*tau**2.0)**(3.0/2.0)
    f2 = np.exp(-tau*np.abs(z)) - np.exp(-np.abs(z)/h)
    f3 = 1.0 - tau**2.0*h**2.0
    return f0*f1*f2/f3


def g_exp_disc_python(i, x, y, z, sigma, a, h):
    """It is equivalent to the c implementation."""

    R = np.sqrt(x**2.0 + y**2.0)
    f0 = -mwm.mass.exp_disc(sigma, a)*GN

    if i == 1:
        integral = _integral_exp_disc_R
        f1 = x/R

    elif i == 2:
        integral = _integral_exp_disc_R
        f1 = y/R

    elif i == 3:
        integral = _integral_exp_disc_z
        f1 = np.sign(z)

    else:
        raise ValueError(f'i = {i}: It must be i=(1,2,3)')

    intg = scipy.integrate.quad(integral,
                                a=0.0,
                                b=np.inf,
                                args=(R, z, a, h),
                                limit=10_000,
                                epsrel=1E-18)

    return f0*f1*intg[0]

#----------------------------------------------------------------------------------
