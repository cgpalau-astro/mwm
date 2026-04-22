import numpy as np

#-----------------------------------------------------------------------------

def multiple_multivariate_gaussian(x, means, covs):
    """Compute multivariate Gaussian for x and multiple means and covs.

    Note
    ----
    1)  https://gregorygundersen.com/blog/2020/12/12/group-multivariate-normal-pdf/
    2)  Evaluation single Gaussian: multiple_multivariate_gaussian(x, [m,], [S,])"""

    #NumPy broadcasts 'eigh'
    vals, vecs = np.linalg.eigh(covs)

    #Compute the log determinants across the second axis.
    logdets = np.sum(np.log(vals), axis=1)

    #Invert the eigenvalues.
    valsinvs = 1.0/vals

    #Add a dimension to 'valsinvs' so that NumPy broadcasts appropriately.
    Us = vecs*np.sqrt(valsinvs)[:, None]
    devs = x - means

    #Use 'einsum' for matrix-vector multiplications across the first dimension.
    devUs = np.einsum('ni,nij->nj', devs, Us)

    #Compute the Mahalanobis distance by squaring each term and summing.
    mahas = np.sum(np.square(devUs), axis=1)

    #Compute and broadcast scalar normalisers.
    dim = len(vals[0])
    log2pi = np.log(2.0*np.pi)
    return np.exp(-0.5*(dim*log2pi + mahas + logdets))


def eval_density_star(s_m, s_S, den_m, den_S):
    ev = multiple_multivariate_gaussian(s_m, den_m, s_S + den_S)
    return np.sum(ev)/len(den_m)

#-----------------------------------------------------------------------------

def eval_intersection(s_m, s_S, den_m, den_S, logC):
    """Evaluate intersection of all stars on the stream density.

    Note
    ----
    1)  logC is introduced to avoid the overflow of the np.exp function.
    2)  Inf the np.log overflows the result is 0.
    3)  Each star is multiplied. The strength of this constraint is therefore
        proportional to the number of stars."""

    n_stars = len(s_m.T)

    #Deactivate the overflow warning
    np.seterr(divide='ignore')

    ev = logC
    for i in range(n_stars):
        ev += np.log(eval_density_star(s_m.T[i], s_S[i], den_m.T, den_S))

    #Activate the overflow warning
    np.seterr(divide='warn')

    return np.exp(ev)

#-----------------------------------------------------------------------------
