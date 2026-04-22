"""Plots walkers ans results"""

import copy

import asdf
import numpy as np
import tqdm
import scipy
import matplotlib

import invi
import fnc
import mwm

#-----------------------------------------------------------------------------

def _get_mean_std(walkers, module=mwm):
    val = fnc.monte_carlo.markov_chain.get_last_position(walkers)
    mean = module.dicts.array_to_dict(np.mean(val, axis=0))
    std = module.dicts.array_to_dict(np.std(val, axis=0))
    return mean, std


def _plot_prior(ax, mean, scale):
    x = np.linspace(mean - scale*5.0, mean + scale*5.0, 100)
    y = mwm.misc.gaussian(x, mean, scale)
    ax.plot(x, y, color="k", linestyle="--")


def results(ax, prm, group, var, walkers, x0, x_best_fit, module=mwm):

    #Number walkers and steps
    n_walkers = len(walkers)
    steps = len(walkers[0][0])

    #Get sample
    sample = fnc.monte_carlo.markov_chain.get_sample(walkers)

    #Convert to to dictionary
    sample = module.dicts.array_to_dict(sample)
    x0 = module.dicts.array_to_dict(x0)
    x_best_fit = module.dicts.array_to_dict(x_best_fit)

    #Set labels variables
    n_var = len(var)
    label_x = ['steps']*n_var + var
    label_y = var + ['']*n_var

    for i, axi in enumerate(np.reshape(ax, 2*len(var))):
        axi.set_xlabel(label_x[i])
        axi.set_ylabel(label_y[i])

    #Plot walkers superior plots
    s = np.arange(0, steps)
    #Walker i
    for i in range(n_walkers):
        #Variable j
        walker_dict = module.dicts.array_to_dict(walkers[i])
        for j, item in enumerate(var):
            ax[0][j].plot(s, walker_dict[group][item], linewidth=0.2)

    #Superior plots
    for i, item in enumerate(var):
        #Horizontal line mean prior
        ax[0][i].axhline(y=prm['metropolis']['prior'][group][item][0], color='k', linestyle='--', linewidth=1)

        #Horizontal lines limits
        ax[0][i].axhline(y=prm['metropolis']['bounds'][group][item][0], color='0.5', linestyle='--', linewidth=1)
        ax[0][i].axhline(y=prm['metropolis']['bounds'][group][item][1], color='0.5', linestyle='--', linewidth=1)

        #Horizontal line x0
        ax[0][i].axhline(y=x0[group][item], color='r', linestyle='--', linewidth=1)

        #Horizontal line best-fitting configuration
        ax[0][i].axhline(y=x_best_fit[group][item], color='g', linestyle='--', linewidth=1)

    #Title superior plots
    mean, std = _get_mean_std(walkers, module)
    for i, item in enumerate(var):
        #Horizontal line mean prior
        if mean[group][item] < 1E2:
            ax[0][i].set_title(f"{mean[group][item]:0.2f}±{std[group][item]:0.2f}")
        else:
            ax[0][i].set_title(f"{mean[group][item]:0.2E}±{std[group][item]:0.2E}")

    #Inferior plots
    for i, item in enumerate(var):
        #Histogram results
        ax[1][i].hist(sample[group][item], alpha=0.5, density=True, bins=100, color="r", range=prm['metropolis']['bounds'][group][item])

        #Prior Gaussian distribution
        _plot_prior(ax[1][i], prm['metropolis']['prior'][group][item][0], prm['metropolis']['prior'][group][item][1])

        #Vertical lines limits
        ax[1][i].axvline(x=prm['metropolis']['bounds'][group][item][0], color='0.5', linestyle='--', linewidth=1)
        ax[1][i].axvline(x=prm['metropolis']['bounds'][group][item][1], color='0.5', linestyle='--', linewidth=1)

        #Horizontal line x0
        ax[1][i].axvline(x=x0[group][item], color='r', linestyle='--', linewidth=1)

        #Horizontal line best-fitting configuration
        ax[1][i].axvline(x=x_best_fit[group][item], color='g', linestyle='--', linewidth=1)

#-----------------------------------------------------------------------------

def set_axis_ICRS(ax, rng=((180.0, 300.0), (-20.0, 80.0))):
    invi.plot.lines_b15(ax)
    ax.set_aspect(1)
    ax.set_xlim(rng[0])
    ax.set_ylim(rng[1])
    ax.set_xlabel('alpha [deg]')
    ax.set_ylabel('delta [deg]')


def set_axis_FSR(ax):
    ax.set_aspect(1)
    ax.set_xlim(-20.0, 20.0)
    ax.set_ylim(-25.0, 25.0)
    ax.set_xlabel('x [kpc]')
    ax.set_ylabel('y [kpc]')

#-----------------------------------------------------------------------------

def load_nbody(name_folder, prm, data):
    file_name = f"{name_folder}/{prm['data']['stream_simulated']}"

    #Load petar simulation
    M68 = asdf.open(file_name, lazy_load=True)

    sel = M68['stars']['mock']['selection']
    x = M68['stars']['phase_space']['FSR']['car']['x'][sel]
    y = M68['stars']['phase_space']['FSR']['car']['y'][sel]
    R = np.sqrt(x**2.0 + y**2.0)
    data['nbody'] = {'R': R}

    #Close file
    M68.close()

    return data


def circular_velocity(data, prm, walkers, module=mwm):

    _, ax = fnc.plot.figure(fc=(2.25, 1.5))

    #Plot observational measurements [kpc/Myr]
    ax.errorbar(data['vc']['R'], data['vc']['vc'], yerr=data['vc']['vc_unc'], fmt='.', color='k', ecolor='k', capsize=3, zorder=2)

    n = 2000
    R = np.linspace(2.0, 30.0, n)
    vc_model = np.zeros(n)
    vc_inf = np.zeros(n)

    n_walkers = len(walkers)

    #Get last position walkers
    walkers_last_position = fnc.monte_carlo.markov_chain.get_last_position(walkers)

    #Evaluate circular velocity curve
    for i in range(n_walkers):
        par = module.dicts.array_to_dict(walkers_last_position[i])
        for j in range(n):
            vc_model[j] = mwm.circular_velocity.milky_way(R[j], module.gravitation.g_mw, par, prm)
        ax.plot(R, vc_model, c='r', zorder=1)

    #Plot MOND-Baryonic Tully-Fisher relation ( vc_inf = (M_baryonic*GN*a0)**(1/4) )
    for i in range(n_walkers):
        par = module.dicts.array_to_dict(walkers_last_position[i])
        for j in range(n):
            vc_inf[j] = mwm.circular_velocity.MOND_BTFR(par, prm)
        ax.plot([0.0, 30.0], [vc_inf, vc_inf], c='0.9', zorder=0, linestyle='--')

    #Approximated stream range
    x_min = 6.8215 #[kpc]
    x_max = 11.657
    ax.plot([x_min, x_min], [0.0, 0.3], linestyle='--', c='b', zorder=0, linewidth=0.75)
    ax.plot([x_max, x_max], [0.0, 0.3], linestyle='--', c='b', zorder=0, linewidth=0.75)

    #Histogram N-body stream stars
    fnc.plot.hist_area(ax, data['nbody']['R'], bins=100, range=[0.0, 30.0], area=0.5, color='b', alpha=0.5)

    ax.set_xlim(0.0, 30.0)
    ax.set_ylim(0.0, 0.3)
    ax.set_xlabel('R [kpc]')
    ax.set_ylabel('Vc [kpc/Myr]')

    ax2 = ax.twinx()
    ax2.set_ylim(0.0, invi.units.kpcMyr_to_kms(0.3))
    ax2.set_ylabel('Vc [km/s]')


def velocity_local_standard_rest(sample, prm, n=50_000):

    _, ax = fnc.plot.figure()

    if n is None:
        n = len(sample[0])

    v_LSR = np.zeros(n)
    for i in tqdm.tqdm(range(n), ncols=79):
        par = mwm.dicts.array_to_dict(sample.T[i])
        v_LSR[i] = mwm.circular_velocity.milky_way(par['sun']['R'], mwm.gravitation.g_mw, par, prm) #[kpc/Myr]

    kwargs = {'bins': 50, 'density': True}
    ax.hist(v_LSR, **kwargs)

    y_lim = [0.232, 0.246]
    ax.set_xlim(y_lim)
    ax.set_xlabel('v_LSR [kpc/Myr]')

    ax2 = ax.twiny()
    ax2.set_xlim(invi.units.kpcMyr_to_kms(y_lim[0]),
                 invi.units.kpcMyr_to_kms(y_lim[1]))
    ax2.set_xlabel('v_LSR [km/s]')

#-----------------------------------------------------------------------------

def mass_exp_disc(sample_dict):

    M_dn = mwm.mass.exp_disc(sample_dict['d']['sigma'], sample_dict['d']['a'])

    kwargs = {'bins': 100, 'density': True}

    _, ax = fnc.plot.figure(1, 1, fc=(1.25, 1))
    ax.hist(M_dn, **kwargs)

    ax.set_ylabel('PDF')
    ax.set_xlabel('M_d [M_sun]')
    ax.set_title(f'{np.mean(M_dn):0.1E} ± {np.std(M_dn):0.1E}')
    ax.set_ylim(0.0, 2E-10)

#-----------------------------------------------------------------------------

def integral_spheroid(x, y, z, a, q, beta, gamma, xi, rcut):

    _, ax = fnc.plot.figure(1, 2, fc=(2.8, 1.3))

    n = 1000
    i1 = np.zeros(n)
    i2 = np.zeros(n)
    tau = np.logspace(-5, 10, n)
    for i in range(n):
        i1[i] = mwm.gravitation._integral_spheroid(tau[i], 1, x, y, z, a, q, beta, gamma, xi, rcut)
        i2[i] = mwm.gravitation._integral_spheroid(tau[i], 3, x, y, z, a, q, beta, gamma, xi, rcut)

    ax[0].plot(tau, i1, label='x')
    ax[0].plot(tau, i2, label='z')
    ax[0].legend(loc='lower left')
    ax[0].set_xscale('log')
    ax[0].set_yscale('log')
    ax[0].set_xlabel('tau')
    ax[0].set_ylabel('integral spheroid')

    csa = np.cumsum(i1)
    csb = np.cumsum(i2)
    ax[1].plot(tau, csa/np.max(csa), label='x')
    ax[1].plot(tau, csb/np.max(csb), label='z')
    ax[1].legend(loc='lower right')
    ax[1].set_xscale('log')
    ax[1].set_yscale('log')
    ax[1].set_xlabel('tau')
    ax[1].set_ylabel('cumsum')

#-----------------------------------------------------------------------------

def integral_exp_disc(x, y, z, a, h):

    R = np.sqrt(x**2.0 + y**2.0)

    _, ax = fnc.plot.figure(1, 2, fc=(2.8, 1.3))

    n = 1000
    i1 = np.zeros(n)
    i2 = np.zeros(n)
    tau = np.linspace(0.0, 50.0, n)
    for i in range(n):
        i1[i] = mwm.gravitation._integral_exp_disc_R(tau[i], R, z, a, h)
        i2[i] = mwm.gravitation._integral_exp_disc_z(tau[i], R, z, a, h)

    ax[0].plot(tau, i1, label='R')
    ax[0].plot(tau, i2, label='z')
    ax[0].legend(loc='upper right')
    ax[0].set_xlabel('tau')
    ax[0].set_ylabel('integral spheroid')

    csa = np.cumsum(i1)
    csb = np.cumsum(i2)
    ax[1].plot(tau, csa/np.max(csa), label='R')
    ax[1].plot(tau, csb/np.max(csb), label='z')
    ax[1].legend(loc='lower right')
    ax[1].set_xlabel('tau')
    ax[1].set_ylabel('cumsum')

#-----------------------------------------------------------------------------

def local_properties(sample, prm, n=50_000):

    _, ax = fnc.plot.figure(1, 2, fc=(2.2, 1.0))
    #----------------------------------------------------------------
    #Vertical force at Sun's position and z=1.1 kpc.
    if n is None:
        n = len(sample[0])

    Kz = np.zeros(n)
    Kz_bar = np.zeros(n)
    for i in tqdm.tqdm(range(n), ncols=79):
        par = mwm.dicts.array_to_dict(sample.T[i])
        R = par['sun']['R']
        Kz[i] = mwm.gravitation.Kz(R, 1.1, par, prm)
        Kz_bar[i] = mwm.gravitation.Kz_baryons(R, 1.1, par, prm)

    kwargs = {'bins': 100, 'density': True, 'histtype': 'step'}
    ax[0].hist(Kz_bar, **kwargs, label='Baryons', color='b')
    ax[0].hist(Kz, **kwargs, label='Total', color='r')

    _plot_prior(ax[0], *prm['metropolis']['prior']['Kz'])

    ax[0].legend(loc='upper left')
    ax[0].set_ylabel('PDF')
    ax[0].set_xlabel('Kz(R_sun, 0.0, 1.1) [M_sun/pc]')
    ax[0].set_title(f'Total: {np.mean(Kz):0.1E} ± {np.std(Kz):0.1E}')
    #----------------------------------------------------------------
    #Exponential disc density at Sun's position'
    par = mwm.dicts.array_to_dict(sample)
    rho_disc = mwm.mass.density_exp_disc(par['sun']['R'], 0.0, 0.0,
                                         par['d']['sigma'], par['d']['a'], par['d']['h']) #[M_sun/kpc^3]
    rho_disc /= 1000.0**3.0 #[M_sun/pc^3]

    kwargs = {'bins': 100, 'density': True}
    ax[1].hist(rho_disc, **kwargs)

    ax[1].set_ylabel('PDF')
    ax[1].set_xlabel('rho_disc(R_sun, 0, 0) [M_sun/pc^3]')
    ax[1].set_title(f'Total: {np.mean(rho_disc):0.1E} ± {np.std(rho_disc):0.1E}')
    ax[1].set_xlim(0.0, 0.2)
    #----------------------------------------------------------------

#-----------------------------------------------------------------------------

def _normalise(x):
    return (x - np.mean(x))/np.std(x)


def _normalise_x0(x, x0):
    return (x0 - np.mean(x))/np.std(x)


def correlations(sample, x0, x_best_fit, bounds, i, j, bins=30, aspect_fc=1.0, module=mwm):

    _, ax = fnc.plot.figure(1, 2, fc=(3, 1.5))
    #-------------------------------------------
    #Compute histogram
    x = sample[i]
    y = sample[j]
    x_lim = bounds[i]
    y_lim = bounds[j]
    h = np.histogram2d(x, y, bins=(bins, bins), range=[x_lim, y_lim])

    #Plot histogram
    ax[0].imshow(h[0].T, origin='lower', extent=np.append(x_lim, y_lim), cmap='turbo')
    ax[0].set_xlabel(f"{i} : {module.dicts.index_to_label(i)}")
    ax[0].set_ylabel(f"{j} : {module.dicts.index_to_label(j)}")
    ax[0].set_aspect(aspect_fc*np.abs(np.mean(x/y)))

    #Initial condition
    ax[0].scatter(x0[i], x0[j], c='w', s=25.0)
    ax[0].scatter(x0[i], x0[j], c='r', s=10.0)

    #Best-fitting configuration
    ax[0].scatter(x_best_fit[i], x_best_fit[j], c='w', s=25.0)
    ax[0].scatter(x_best_fit[i], x_best_fit[j], c='g', s=10.0)

    #Pearson correlation coeficient
    corr_coef = np.corrcoef(x, y)[0,1]
    ax[0].scatter(np.inf, np.inf, label=f"pearson = {corr_coef:0.2f}")
    ax[0].legend(loc='upper right', handletextpad=0, handlelength=0, markerscale=0)
    #-------------------------------------------
    #Compute histogram normalised
    x = _normalise(sample[i])
    y = _normalise(sample[j])
    mn = np.min([np.min(x), np.min(y)])
    mx = np.max([np.max(x), np.max(y)])

    x_lim = [mn, mx]
    y_lim = [mn, mx]
    h = np.histogram2d(x, y, bins=(bins, bins), range=[x_lim, y_lim])

    #Initial condition
    x0i_norm = _normalise_x0(sample[i], x0[i])
    x0j_norm = _normalise_x0(sample[j], x0[j])
    ax[1].scatter(x0i_norm, x0j_norm, c='w', s=35.0)
    ax[1].scatter(x0i_norm, x0j_norm, c='r', s=20.0, label='x0')

    #Best-fitting configuration
    x_best_fit_i_norm = _normalise_x0(sample[i], x_best_fit[i])
    x_best_fit_j_norm = _normalise_x0(sample[j], x_best_fit[j])
    ax[1].scatter(x_best_fit_i_norm, x_best_fit_j_norm, c='w', s=35.0)
    ax[1].scatter(x_best_fit_i_norm, x_best_fit_j_norm, c='g', s=20.0, label='Best-fit')

    #Legend
    ax[1].legend(loc='upper right', markerscale=1)

    #Plot histogram
    ax[1].imshow(h[0].T, origin='lower', extent=np.append(x_lim, y_lim), cmap='turbo')
    ax[1].set_xlabel(f"{i} : {module.dicts.index_to_label(i)}")
    ax[1].set_ylabel(f"{j} : {module.dicts.index_to_label(j)}")
    ax[1].set_xlim(x_lim)
    ax[1].set_ylim(y_lim)
    ax[1].set_aspect(1)
    #-------------------------------------------

#-----------------------------------------------------------------------------

def set_axis_sky_coordinates(ax, rng):
    set_axis_ICRS(ax, rng)


def set_axis_proper_motions(ax, rng):
    ax.set_aspect(1)
    ax.set_xlim(rng[0])
    ax.set_ylim(rng[1])
    ax.set_xlabel('mu_alpha_str [mas/yr]')
    ax.set_ylabel('mu_delta [mas/yr]')


def set_axis_alpha_mu_r(ax, rng):
    ax.set_aspect(1)
    ax.set_xlim(rng[0])
    ax.set_ylim(rng[1])
    ax.set_xlabel('alpha [deg]')
    ax.set_ylabel('mu_r [km/s]')


def set_axis_alpha_parallax(ax, rng):
    ax.set_aspect(500)
    ax.set_xlim(rng[0])
    ax.set_ylim(rng[1])
    ax.set_xlabel('alpha [deg]')
    ax.set_ylabel('parallax [mas]')


def set_axis_mu_r_parallax(ax, rng):
    ax.set_aspect(500)
    ax.set_xlim(rng[0])
    ax.set_ylim(rng[1])
    ax.set_xlabel('mu_r [km/s]')
    ax.set_ylabel('parallax [mas]')


def orbit(orb_ref_plxICRS, orb_plxICRS, i, j, rng, set_axis):
    _fig, ax = fnc.plot.figure(fc=1.5)
    ax.plot(orb_ref_plxICRS[i], orb_ref_plxICRS[j], c='k', label='Reference')
    ax.plot(orb_plxICRS[i], orb_plxICRS[j], c='r', label='Integrated')
    ax.legend()
    set_axis(ax, rng)


def surface(points, values, res):
    ax = fnc.grid.plot_2d(points, values, number_colors=1_000, cmap="rainbow")
    [X, Y] = np.meshgrid(points[0], points[1])
    ax.contour(X, Y, values.T, levels=[0.5], origin="lower", colors="k", zorder=1)
    ax.scatter(res.x[0], res.x[1], c='k', s=10.0)
    ax.set_aspect(10.0)


def stream_density_random_sample(den_m_plxICRS, den_S_plxICRS, n):
    N = len(den_S_plxICRS)
    sample = [[]]*N
    for i in range(N):
        sample[i] = scipy.stats.multivariate_normal(mean=den_m_plxICRS.T[i].T, cov=den_S_plxICRS[i]).rvs(size=n, random_state=i)
    sample = np.vstack(sample).T
    return sample


def density_stream(st_plxICRS, sample, i, j, rng, set_axis, cmap='turbo'):
    _fig, ax = fnc.plot.figure(1, 3, fc=(3.0, 1.0))

    ax[0].scatter(sample[i], sample[j], c='r', s=0.1, linewidth=0.1)
    ax[0].scatter(st_plxICRS[i], st_plxICRS[j], c='k', s=1.0)

    h = np.histogram2d(sample[i], sample[j], bins=200, range=rng)

    kwargs = {'origin': 'lower', 'extent': np.hstack(rng), 'cmap': cmap}

    ax[1].imshow(h[0].T, vmin=0.0, **kwargs)

    ax[2].imshow(h[0].T, norm=matplotlib.colors.LogNorm(), **kwargs)

    for k in range(3):
        set_axis(ax[k], rng)

#-----------------------------------------------------------------------------

def plot_circular_velocity_exp_disc(par, n=1000):
    #---------------------------------------------------------------
    def g_d(i, x, y, z, par, _prm):
        d = mwm.gravitation.g_exp_disc(i, x, y, z, par['d']['sigma'], par['d']['a'], par['d']['h'])
        return d

    def g_d_python(i, x, y, z, par, _prm):
        d = mwm.gravitation.g_exp_disc_python(i, x, y, z, par['d']['sigma'], par['d']['a'], par['d']['h'])
        return d
    #---------------------------------------------------------------
    prm = {}
    R = np.linspace(5.0, 70.0, n)
    vc = np.zeros(n)
    vc_python = np.zeros(n)
    for i in tqdm.tqdm(range(n), ncols=79):
        vc[i] = mwm.circular_velocity.milky_way(R[i], g_d, par, prm)
        vc_python[i] = mwm.circular_velocity.milky_way(R[i], g_d_python, par, prm)

    _fig, ax = fnc.plot.figure(1, 2, fc=(2.75,1.25))
    ax[0].plot(R, vc, c='k', label='C')
    ax[0].plot(R, vc_python, c='r', label='Python')
    ax[0].legend(loc='upper right')
    ax[0].set_xlabel('R [kpc]')
    ax[0].set_ylabel('vc [kpc/Myr]')

    vc_err = invi.units.kpc_to_pc(vc_python - vc)
    sel = np.isfinite(vc_err)
    ax[1].plot(R[sel], vc_err[sel], c='k', linewidth=0.5, label=f'{np.std(vc_err[sel]):0.5f}')
    ax[1].legend(loc='lower left')
    ax[1].set_xlabel('R [kpc]')
    ax[1].set_ylabel('Error vc [pc/Myr]')

#-----------------------------------------------------------------------------

def load_GDR3_selection():
    st_ICRS_gdr3 = mwm.load.observed_stream_plxICRS_mean("/home/carles/projects/invi/data/gaia_dr3/M68/stream.csv")
    st_ICRS_gdr3 = invi.dicts.array_to_dict(st_ICRS_gdr3, 'ICRS')
    return st_ICRS_gdr3


def load_GDR3_DESI_selection(name_folder, prm):
    name_file = f'{name_folder}/M68/observations_stream_GDR3_DESI.csv'
    st_obs_ICRS = mwm.load.observed_stream_plxICRS_mean(name_file)
    st_obs_ICRS_S = mwm.load.observed_stream_plxICRS_covariance_matrix(name_file)
    sel = mwm.load.selection_phi(name_file, prm)
    st_obs_ICRS = invi.dicts.array_to_dict(st_obs_ICRS.T[sel].T, 'ICRS')
    st_obs_ICRS_S = st_obs_ICRS_S[sel]
    return st_obs_ICRS, st_obs_ICRS_S


def get_best_walker(walkers, prm, bounds, data):
    #Get last position of each walker
    walkers_last_position = fnc.monte_carlo.markov_chain.get_last_position(walkers)

    #Get posterior for each walker
    n = len(walkers)
    pos_w = np.zeros(n)
    for i in range(n):
        pos_w[i] = mwm.posterior.pdf(walkers_last_position[i], prm, bounds, data)
    j = np.argmax(pos_w)

    #Get last position walker n
    x_best_walker = walkers_last_position[j]

    return x_best_walker


def get_st(x_arr, prm, _bounds, data):
    par = mwm.dicts.array_to_dict(x_arr)

    #Sun position
    sun = copy.deepcopy(par['sun'])
    sun['z'] = prm['sun']['z']

    v_LSR = mwm.circular_velocity.milky_way(par['sun']['R'], mwm.gravitation.g_mw, par, prm)

    #Initial position globular cluster
    gc_ICRS = np.array([par['M68']['r'],
                        prm['M68']['delta'],
                        prm['M68']['alpha'],
                        par['M68']['vr'],
                        par['M68']['mu_delta'],
                        par['M68']['mu_alpha_str']])
    gc_FSR = invi.coordinates.ICRS_to_FSR(gc_ICRS, sun, v_LSR)

    #Optimised stars
    o_FSR = mwm.orbit.integrate(gc_FSR, mwm.gravitation.g_mw, par, prm)

    spls_new = mwm.stream.define_splines(o_FSR)
    st_FSR = mwm.stream.FS_to_FSR(data['st_sim_FS'], data['l_min'], spls_new)
    st_ICRS = invi.coordinates.FSR_to_ICRS(st_FSR, sun, v_LSR)
    st_ICRS = invi.dicts.array_to_dict(st_ICRS, 'ICRS')

    return st_ICRS


def stream_fit_sky_coordinates(st_ICRS_gdr3, st_obs_ICRS, st_x0_ICRS, st_best_fit_ICRS):
    _fig, ax = fnc.plot.figure(fc=1.5)
    ax.scatter(st_ICRS_gdr3['alpha'], st_ICRS_gdr3['delta'], s=5.5, c='0.85', label='GDR3')
    ax.scatter(st_obs_ICRS['alpha'], st_obs_ICRS['delta'], s=1.5, c='k', label='Obs')
    ax.scatter(st_x0_ICRS['alpha'], st_x0_ICRS['delta'], s=0.5, c='b', label='x0')
    ax.scatter(st_best_fit_ICRS['alpha'], st_best_fit_ICRS['delta'], s=0.5, c='r', label='best-fit')
    ax.legend(loc='upper left', markerscale=5)
    set_axis_ICRS(ax)


def stream_fit_pm(st_ICRS_gdr3, st_obs_ICRS, st_x0_ICRS, st_best_fit_ICRS):
    _fig, ax = fnc.plot.figure(fc=1.5)
    ax.scatter(st_ICRS_gdr3['mu_alpha_str'], st_ICRS_gdr3['mu_delta'], s=5.5, c='0.85', label='GDR3')
    ax.scatter(st_obs_ICRS['mu_alpha_str'], st_obs_ICRS['mu_delta'], s=1.5, c='k', label='Obs')
    ax.scatter(st_x0_ICRS['mu_alpha_str'], st_x0_ICRS['mu_delta'], s=0.5, c='b', label='x0')
    ax.scatter(st_best_fit_ICRS['mu_alpha_str'], st_best_fit_ICRS['mu_delta'], s=0.5, c='r', label='Best-fit')

    ax.legend(loc='lower left', markerscale=5)
    ax.set_xlabel('mu_alpha_str [mas/yr]')
    ax.set_xlim(-4.0, 6.0)
    ax.set_ylabel('mu_delta [mas/yr]')
    ax.set_ylim(-1.0, 7.0)
    ax.set_aspect(1)


def stream_fit_ra_rv(st_ICRS_gdr3, st_obs_ICRS, st_obs_ICRS_S, st_x0_ICRS, st_best_fit_ICRS):
    _fig, ax = fnc.plot.figure(fc=1.5)
    #------------------------------------------
    ax.scatter(st_ICRS_gdr3['alpha'], st_ICRS_gdr3['mu_r'], s=5.5, c='0.85', label='GDR3')
    #------------------------------------------
    ax.scatter(st_obs_ICRS['alpha'], st_obs_ICRS['mu_r'], s=1.5, c='k', label='Obs')

    n = len(st_obs_ICRS_S)
    for i in range(n):
        ax.errorbar(st_obs_ICRS['alpha'][i],
                    st_obs_ICRS['mu_r'][i],
                    yerr=np.sqrt(st_obs_ICRS_S[i][3,3]),
                    fmt='.', color='k', ecolor='k', capsize=3, zorder=2)
    #------------------------------------------
    ax.scatter(st_x0_ICRS['alpha'], st_x0_ICRS['mu_r'], s=0.5, c='b', label='x0')
    ax.scatter(st_best_fit_ICRS['alpha'], st_best_fit_ICRS['mu_r'], s=0.5, c='r', label='Best-fit')
    #------------------------------------------
    ax.legend(loc='lower right', markerscale=5)
    ax.set_xlabel('alpha [deg]')
    ax.set_xlim(180.0, 300.0)
    ax.set_ylabel('mu_r [km/s]')
    ax.set_ylim(-140.0, 0.0)


def load_GDR3_DESI_selection_complete():
    #GDR3-DESI selection
    fs_phi_1 = np.load("desi.npz")['phi_1'] #[mag]
    fs_phi_2 = np.load("desi.npz")['phi_2'] #[mag]
    fs_mu_r = np.load("desi.npz")['mu_r'] #[mag]
    fs_mu_r_unc = np.load("desi.npz")['mu_r_unc'] #[km/s]

    #Envelope
    lim_env_inf = -11.0 #-11.5
    lim_env_sup = -8.6 #-8.2
    env = np.logical_not(fnc.numeric.within_equal(fs_phi_2, lim_env_inf, lim_env_sup))
    not_env = np.logical_not(env)

    return fs_phi_1, fs_phi_2, fs_mu_r, fs_mu_r_unc, env, not_env


def phi_rotation(x_dict):

    x_arr = invi.dicts.dict_to_array(x_dict)

    #Phi coordinates
    J_flat = np.array([[-0.997014221470557, -0.072926865372981,  0.025383350691532],
                       [-0.007390770486015, -0.237089561622177, -0.971459683302105],
                       [ 0.076863637027409, -0.968746722356610,  0.235842678975294]])

    x_phi_arr = invi.coordinates.ICRS_to_phi.matrix(x_arr, J_flat)
    x_phi_arr[2][x_phi_arr[2]>=200.0] -= 360.0
    x_phi = invi.dicts.array_to_dict(x_phi_arr, 'phi')

    return x_phi


def stream_fit_phi(st_x0_phi, st_best_fit_phi):
    #Load GDR3-DESI stars
    fs_phi_1, fs_phi_2, _fs_mu_r, _fs_mu_r_unc, env, not_env = load_GDR3_DESI_selection_complete()

    _fig, ax = fnc.plot.figure(fc=(2.5, 1.0))

    ax.scatter(fs_phi_1[env], fs_phi_2[env], s=2.5, c='0.8', label='Envelope')
    ax.scatter(fs_phi_1[not_env], fs_phi_2[not_env], s=2.5, c='k', label='Main Comp')

    ax.scatter(st_x0_phi['phi_1'], st_x0_phi['phi_2'], s=0.5, c='b', label='x0')
    ax.scatter(st_best_fit_phi['phi_1'], st_best_fit_phi['phi_2'], s=0.5, c='r', label='Best-fit')

    ax.legend(loc='lower right', ncol=3, markerscale=3.0)
    ax.set_xlim(-10.0, 120.0)
    ax.set_ylim(-30.0, 0.0)
    ax.set_aspect(1)
    ax.set_xlabel('phi_1 [deg]')
    ax.set_ylabel('phi_2 [deg]')


def stream_fit_phi1_vr(st_x0_ICRS, st_x0_phi, st_best_fit_ICRS, st_best_fit_phi):
    #Load GDR3-DESI stars
    fs_phi_1, _fs_phi_2, fs_mu_r, fs_mu_r_unc, env, not_env = load_GDR3_DESI_selection_complete()

    _fig, ax = fnc.plot.figure(fc=(2.5, 1.5))

    ax.errorbar(fs_phi_1[env],
                fs_mu_r[env],
                yerr=fs_mu_r_unc[env],
                fmt='.', color='0.8', ecolor='0.8', capsize=3, zorder=2, label='Envelope')

    ax.errorbar(fs_phi_1[not_env],
                fs_mu_r[not_env],
                yerr=fs_mu_r_unc[not_env],
                fmt='.', color='k', ecolor='k', capsize=3, zorder=2, label='Main Comp')

    ax.scatter(st_x0_phi['phi_1'], st_x0_ICRS['mu_r'], s=0.5, c='b', label='x0')
    ax.scatter(st_best_fit_phi['phi_1'], st_best_fit_ICRS['mu_r'], s=0.5, c='r', label='Best-fit')

    ax.legend(loc='lower right', markerscale=3.0)
    ax.set_xlim(-10.0, 120.0)
    ax.set_ylim(-150.0, 0.0)
    ax.set_xlabel('phi_1 [deg]')
    ax.set_ylabel('mu_r [km/s]')

#-----------------------------------------------------------------------------
