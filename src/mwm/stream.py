import numpy as np
import scipy

import mwm

#-----------------------------------------------------------------------------

def define_splines(w):
    """Define a spline for each phase-space coordinate 'w' as a function of a
    parameter 'l'."""
    dim = len(w)
    l = np.linspace(0.0, 1.0, len(w[0]))

    spls = [[]]*dim
    for i in range(dim):
        spls[i] = scipy.interpolate.splrep(l, w[i], s=0, k=3)

    return spls


def evaluate_splines_x(l, spls):
    x = scipy.interpolate.splev(l, spls[0], der=0)
    y = scipy.interpolate.splev(l, spls[1], der=0)
    z = scipy.interpolate.splev(l, spls[2], der=0)
    return np.array([x, y, z])


def evaluate_splines_v(l, spls):
    vx = scipy.interpolate.splev(l, spls[3], der=0)
    vy = scipy.interpolate.splev(l, spls[4], der=0)
    vz = scipy.interpolate.splev(l, spls[5], der=0)
    return np.array([vx, vy, vz])


def evaluate_splines_a(l, spls):
    ax = scipy.interpolate.splev(l, spls[3], der=1)
    ay = scipy.interpolate.splev(l, spls[4], der=1)
    az = scipy.interpolate.splev(l, spls[5], der=1)
    return np.array([ax, ay, az])

#-----------------------------------------------------------------------------

def _euclidean_distance(l, spls, w):
    x = mwm.stream.evaluate_splines_x(l[0], spls)
    return np.linalg.norm(x - w[0:3])


def _l_minimum_distance(w, spls):
    """Determine the 'l' that minimises the Euclidean distance between the
    spatial components of 'w' and the splines 'spls'."""

    #Determine initial condition
    l_ref = [0.0, 0.5, 1.0]
    k = np.argmin([_euclidean_distance([l], spls, w) for l in l_ref])

    res = scipy.optimize.minimize(_euclidean_distance,
                                  args=(spls, w),
                                  x0=l_ref[k],
                                  bounds=((0.0, 1.0),),
                                  method='Nelder-Mead',
                                  options={'xatol': 1.0E-10, 'disp': False, 'maxiter': 1000})

    return res.x[0]


def l_minimum_distance(st_FSR, spls):
    """Vectorisation of _l_minimum_distance"""

    n = len(st_FSR[0])
    l_min = np.zeros(n)

    for i in range(n):
        l_min[i] = _l_minimum_distance(st_FSR.T[i], spls)

    return l_min

#-----------------------------------------------------------------------------

def cross(u, v):
    """Faster than np.cross"""
    return np.array([u[1]*v[2] - u[2]*v[1],
                     u[2]*v[0] - u[0]*v[2],
                     u[0]*v[1] - u[1]*v[0]])


def norm(v):
    """Faster than np.linalg.norm"""
    return np.sqrt(v[0]**2.0 + v[1]**2.0 + v[2]**2.0)


def FS_basis(v, a):
    """Frenet-Serret basis vectors."""
    e1 = v/norm(v)
    e2 = a/norm(a)

    #Cross product
    b = cross(e1, e2)

    e3 = b/norm(b)
    return e1, e2, e3


def jacobian_inverse(v, a):
    e1, e2, e3 = FS_basis(v, a)

    Jinv = np.array([[e1[0], e2[0], e3[0]],
                     [e1[1], e2[1], e3[1]],
                     [e1[2], e2[2], e3[2]]])
    return Jinv

#-----------------------------------------------------------------------------

def _FSR_to_FS(w, x, v, a):

    Jinv = jacobian_inverse(v, a)
    J = np.linalg.inv(Jinv)

    xb = np.dot(J, w[0:3]-x)
    vb = np.dot(J, w[3:6]-v)

    return np.concatenate((xb, vb))


def _FS_to_FSR(w, x, v, a):

    Jinv = jacobian_inverse(v, a)

    xb = np.dot(Jinv, w[0:3])
    vb = np.dot(Jinv, w[3:6])

    return np.concatenate((x+xb, v+vb))


def FSR_to_FS(w_FSR, l, spls):
    """Vectorisation of _FSR_to_FS."""

    x = evaluate_splines_x(l, spls)
    v = evaluate_splines_v(l, spls)
    a = evaluate_splines_a(l, spls)

    n = len(w_FSR[0])
    w_FS = [[]]*n

    for i in range(n):
        w_FS[i] = _FSR_to_FS(w_FSR.T[i], x.T[i], v.T[i], a.T[i])

    return np.array(w_FS).T


def FS_to_FSR(w_FS, l, spls):
    """Vectorisation of _FS_to_FSR."""

    x = evaluate_splines_x(l, spls)
    v = evaluate_splines_v(l, spls)
    a = evaluate_splines_a(l, spls)

    n = len(w_FS[0])
    w_FSR = [[]]*n

    for i in range(n):
        w_FSR[i] = _FS_to_FSR(w_FS.T[i], x.T[i], v.T[i], a.T[i])

    return np.array(w_FSR).T

#-----------------------------------------------------------------------------

def _distance_matrix(a, b):
    """Compute the pairwise distance matrix between two sets of points."""
    diff = a[:, np.newaxis, :] - b[np.newaxis, :, :]
    dist = np.linalg.norm(diff, axis=2)
    return dist


def _weights_exponential(p, x, alpha, epsilon):
    d = _distance_matrix(p, x)
    return np.exp(-(d/epsilon)**alpha)


def cov(x, aweights):
    """Faster implementation than np.cov(x, aweigths=aweigths)"""

    w_sum = np.sum(aweights)
    w2_sum = np.sum(aweights**2.0)
    w_norm = w_sum/(w_sum**2.0 - w2_sum)

    #Weighted mean
    mean = np.sum(x*aweights, axis=1)/w_sum

    #Center data
    x_centered = x.T - mean

    #Apply sqrt(weights) for matrix multiplication
    x_weighted = x_centered*np.sqrt(aweights)[:, None]

    #Covariance computation
    cov_matrix = np.dot(x_weighted.T, x_weighted)*w_norm

    return cov_matrix


def KDE(sun, prm, st_FSR, v_LSR):
    """Mean and covariance matrix of the Gaussian distributions constituting
    the stream model.

    Note
    ----
    1) The covariance matrix is computed in parallax-ICRS with weights.
    2) The weights are function of the Euclidean distance in FSR."""

    #FSR to parallax-ICRS
    st_plxICRS = mwm.coordinates.FSR_to_plxICRS(st_FSR, sun, v_LSR)

    #Spatial coordinates xyz in FSR [kpc]
    st_xyz_FSR = st_FSR[0:3] #[kpc]

    #Parameters weights
    alpha = prm['metropolis']['density_model']['alpha']
    epsilon = prm['metropolis']['density_model']['epsilon']

    aweights = _weights_exponential(st_xyz_FSR.T, st_xyz_FSR.T, alpha, epsilon)

    n_stars = len(st_plxICRS[0])
    S = [[]]*n_stars
    for i in range(n_stars):
        S[i] = cov(st_plxICRS, aweights=aweights[i])

    #Mean and covariance matrix
    return st_plxICRS, S

#-----------------------------------------------------------------------------

def create_model(sun, prm, data, orb_FSR, v_LSR):
    """Means and covariance matrices of the Gaussian distributions
    constituting the stream model."""

    #Define splines for the given orbit
    spls = define_splines(orb_FSR)

    #Compute the FSR position of the simulated stream stars from the Frenet-Serret reference frame
    st_FSR = FS_to_FSR(data['st_sim_FS'], data['l_min'], spls)

    #Gaussian model of the stream in parallax-ICRS
    den_m_plxICRS, den_S_plxICRS = KDE(sun, prm, st_FSR, v_LSR)

    return den_m_plxICRS, den_S_plxICRS

#-----------------------------------------------------------------------------
