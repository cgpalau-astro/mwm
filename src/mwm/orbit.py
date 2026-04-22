import scipy
import numpy as np

#-----------------------------------------------------------------------------

def edo(w, t, grav_field, par, prm):
    """Hamilton equations in Cartesian coordinates."""
    x, y, z, px, py, pz = w

    dx = px
    dy = py
    dz = pz
    dpx = grav_field(1, x, y, z, par, prm)
    dpy = grav_field(2, x, y, z, par, prm)
    dpz = grav_field(3, x, y, z, par, prm)

    return dx, dy, dz, dpx, dpy, dpz

#-----------------------------------------------------------------------------

def integrate(w0_FSR, grav_field, par, prm):

    #Integration time
    t = np.linspace(prm['metropolis']['orbit']['ti'],
                    prm['metropolis']['orbit']['tf'],
                    prm['metropolis']['orbit']['n_steps'])

    #Solve system of differential equations
    orb_FSR = scipy.integrate.odeint(edo,
                                     y0=w0_FSR,
                                     t=t,
                                     args=(grav_field, par, prm),
                                     atol=prm['metropolis']['orbit']['atol'])

    #Orbit in FSR [kpc, kpc/Myr]
    return orb_FSR.T

#-----------------------------------------------------------------------------
