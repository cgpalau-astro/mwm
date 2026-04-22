import copy
import scipy
import numpy as np
import pandas as pd

import fnc
import invi
import mwm

#-----------------------------------------------------------------------------

class dicts:
    @staticmethod
    def dict_to_array(dic):
        x = [None]*5
        #------------------------
        x[0] = dic['d']['M']
        #------------------------
        x[1] = dic['dh']['rho_0']
        x[2] = dic['dh']['gamma']
        x[3] = dic['dh']['a']
        x[4] = dic['dh']['q']
        #------------------------
        return np.array(x)

    @staticmethod
    def array_to_dict(x):
        d = {'M': x[0]}
        dh = {'rho_0': x[1], 'gamma': x[2], 'a': x[3], 'q': x[4]}
        return {'d': d, 'dh': dh}

    @staticmethod
    def index_to_label(i):
        labels = ['M', 'dh_rho_0', 'dh_gamma', 'dh_a', 'dh_q']
        return labels[i]

#-----------------------------------------------------------------------------

class gravitation:
    @staticmethod
    def g_mw(i, x, y, z, par, prm):
        """Milky Way gravitational force."""

        d = mwm.gravitation.g_mn_disc(i, x, y, z, par['d']['M'], prm['d']['a'], prm['d']['h'])

        dh = mwm.gravitation.g_dark_halo(i, x, y, z,
                                        par['dh']['a'],
                                        par['dh']['q'],
                                        prm['dh']['beta'],
                                        par['dh']['gamma'],
                                        par['dh']['rho_0'])

        b = mwm.gravitation.g_bulge(i, x, y, z,
                                    prm['bulge']['a'],
                                    prm['bulge']['q'],
                                    prm['bulge']['beta'],
                                    prm['bulge']['gamma'],
                                    prm['bulge']['rho_0'],
                                    prm['bulge']['xi'],
                                    prm['bulge']['rcut'])

        return d + dh + b

#-----------------------------------------------------------------------------

class posterior:
    @staticmethod
    def pdf(x, prm, bounds, data):
        #Check x is within bounds
        if not fnc.monte_carlo.markov_chain.within_bounds(x, bounds):
            return 0.0

        #Input parameters to dictionary
        par = dicts.array_to_dict(x)

        #Initialisation
        p = 1E20 #Avoid overflow 1E20
        #----------------------------------
        #M68 stream
        v_LSR = mwm.circular_velocity.milky_way(prm['sun']['R'], gravitation.g_mw, par, prm) #[kpc/Myr]

        #Sun position
        sun = prm['sun']

        #Initial position globular cluster
        gc_ICRS = np.array([prm['M68']['r'],
                            prm['M68']['delta'],
                            prm['M68']['alpha'],
                            prm['M68']['vr'],
                            prm['M68']['mu_delta'],
                            prm['M68']['mu_alpha_str']])
        gc_FSR = invi.coordinates.ICRS_to_FSR(gc_ICRS, sun, v_LSR)

        #Orbit
        orb_FSR = mwm.orbit.integrate(gc_FSR, gravitation.g_mw, par, prm)

        #Stream density model
        den_m_plxICRS, den_S_plxICRS = mwm.stream.create_model(sun, prm, data, orb_FSR, v_LSR)

        #Evaluations intersections stream model-observed stars
        p *= mwm.exp.eval_intersection(data['st_obs_m_plxICRS'], data['st_obs_S_plxICRS'],
                                    den_m_plxICRS, den_S_plxICRS,
                                    prm['metropolis']['density_model']['logC'])
        #----------------------------------
        if np.isinf(p):
            print(f'[Warning] Posterior is inf: x = {fnc.numeric.print_array(x, verbose=False)}')
            return 0.0
        if np.isnan(p):
            print(f'[Warning] Posterior is nan: x = {fnc.numeric.print_array(x, verbose=False)}')
            return 0.0
        #----------------------------------
        return p

#-----------------------------------------------------------------------------

def save_sample(input_file, output_file, n_stars, random_state, prm):
    #Number stars density model stream
    nsdm = prm['metropolis']['density_model']['n_stars']

    #Read data
    df = pd.read_csv(input_file)

    #Select number stars
    df = df[nsdm:n_stars+nsdm]

    #Shuffle
    df = df.sample(frac=1.0, random_state=random_state)

    #Save dataframe
    df.to_csv(output_file, index=False)

#-----------------------------------------------------------------------------

def generate_samples(prm, n_samples, random_state, n_stars):

    #Read data
    input_file = 'data/M68/mock_observations_stream_GDR3_DESI_all.csv'
    df = pd.read_csv(input_file)

    #Selection phi
    phi_cut = mwm.load.selection_phi(input_file, prm)
    df = df.loc[phi_cut]

    #Number stars density model stream
    nsdm = prm['metropolis']['density_model']['n_stars']

    #Eliminate stars used in the density model
    df = df[nsdm:len(df)]

    for i in range(n_samples):
        #Shuffle
        df = df.sample(frac=1.0, random_state=random_state+i)

        #Save dataframe
        output_file = f'data/best_fitting/samples/mock_observations_stream_GDR3_DESI_sample_{i}.csv'
        df[0:n_stars].to_csv(output_file, index=False)


def negative_pdf(x, prm, bounds, data):
    return -posterior.pdf(x, prm, bounds, data)


def optimisations(init):

    #Input
    i = init[0]
    prm = init[1]
    x_ref = init[2]
    options = init[3]
    maxiter = init[4]
    fatol = init[5]

    #Copy parameters
    prm_copy = copy.deepcopy(prm)

    #Load file
    prm_copy['data']['stream_observed'] = f'best_fitting/samples/mock_observations_stream_GDR3_DESI_sample_{i}.csv'

    #Load data
    data = mwm.load.data('data', prm_copy, info=False)

    #Run optimisation
    res = scipy.optimize.minimize(negative_pdf,
                                  x0=x_ref,
                                  bounds=options['bounds'],
                                  args=(prm_copy, options['bounds'], data),
                                  method='Nelder-Mead',
                                  options={'maxiter': maxiter, 'fatol': fatol, 'adaptive': True})

    return [-res.fun, res.x, res.success, res.nit]


def output_to_arr(output, n_samples):

    func = []
    x = []
    success = []
    nit = []

    for i in range(n_samples):
        func.append(output[i][0])
        x.append(output[i][1])
        success.append(output[i][2])
        nit.append(output[i][3])

    func = np.asarray(func)
    x = np.asarray(x)
    success = np.asarray(success)
    nit = np.asarray(nit)

    return func, x, success, nit


def cut_results(x, bounds):
    x = x.T
    dim = len(x)

    #Select data within bounds
    sel = [True]*len(x[0])
    for i in range(dim):
        sel &= fnc.numeric.within_equal(x[i], *bounds[i])

    #Cut data
    x_cut = []
    for i in range(dim):
        x_cut.append(x[i][sel])

    return np.array(x_cut).T

#-----------------------------------------------------------------------------

class plots:
    @staticmethod
    def single(x, x_ref, bounds, bins=30):

        kwargs_line = {'c': 'r', 'linestyle': '--', 'linewidth': 0.75}
        kwargs_hist = {'density': True, 'histtype': 'step', 'bins': bins}

        _fig, ax = fnc.plot.figure(2, 5, fc=(3.0,2.0))

        for i in range(5):
            ax[0,i].hist(x.T[i], range=bounds[i], **kwargs_hist)
            ax[0,i].axvline(x=x_ref[i], **kwargs_line)
            ax[0,i].set_xlabel(f"{i} : {mwm.validation.dicts.index_to_label(i)}")

        y = x/x_ref
        for i in range(5):
            mean = np.mean(y.T[i])
            std = np.std(y.T[i])
            ax[1,i].hist(y.T[i], range=[0.0, 5.0], **kwargs_hist)
            ax[1,i].axvline(x=1.0, **kwargs_line)
            ax[1,i].set_xlabel(f"{i} : {mwm.validation.dicts.index_to_label(i)}")
            ax[1,i].set_title(label=f'mean = {mean:0.2f} \n std = {std:0.2f}')


    @staticmethod
    def pairs(i, j, x, x_ref, bounds, plot='scatter'):

        kwargs = {'c': 'r', 'linestyle': '--', 'linewidth': 0.5}

        _fig, ax = fnc.plot.figure(1, 2, fc=(2.5,1.25))

        y = x/x_ref

        match plot:
            case 'scatter':
                ax[0].scatter(x.T[i], x.T[j], s=0.5, c='k', linewidth=0.5)
                ax[1].scatter(y.T[i], y.T[j], s=0.5, c='k', linewidth=0.5)
            case 'plot':
                ax[0].plot(x.T[i], x.T[j], c='k')
                ax[1].plot(y.T[i], y.T[j], c='k')

        ax[0].set_xlabel(f"{i} : {mwm.validation.dicts.index_to_label(i)}")
        ax[0].set_ylabel(f"{j} : {mwm.validation.dicts.index_to_label(j)}")
        ax[0].set_xlim(bounds[i])
        ax[0].set_ylim(bounds[j])
        ax[0].axvline(x=x_ref[i], **kwargs)
        ax[0].axhline(y=x_ref[j], **kwargs)

        ax[1].set_xlabel(f"{i} : {mwm.validation.dicts.index_to_label(i)}")
        ax[1].set_ylabel(f"{j} : {mwm.validation.dicts.index_to_label(j)}")
        ax[1].set_xlim([0.0, 5.0])
        ax[1].set_ylim([0.0, 5.0])
        ax[1].axvline(x=1.0, **kwargs)
        ax[1].axhline(y=1.0, **kwargs)
        ax[1].set_aspect(1)


    @staticmethod
    def circular_velocity(x_ref, prm, walkers):

        _, ax = fnc.plot.figure(fc=(2.25, 1.5))

        n = 2000
        R = np.linspace(2.0, 30.0, n)
        vc_model = np.zeros(n)
        vc_ref = np.zeros(n)

        n_walkers = len(walkers)

        #Get last position walkers
        walkers_last_position = fnc.monte_carlo.markov_chain.get_last_position(walkers)

        #Evaluate circular velocity curve
        for i in range(n_walkers):
            par = mwm.validation.dicts.array_to_dict(walkers_last_position[i])
            for j in range(n):
                vc_model[j] = mwm.circular_velocity.milky_way(R[j], mwm.validation.gravitation.g_mw, par, prm)
            ax.plot(R, vc_model, c='r', zorder=1)

        #Reference potential
        par_ref = mwm.validation.dicts.array_to_dict(x_ref)
        for j in range(n):
            vc_ref[j] = mwm.circular_velocity.milky_way(R[j], mwm.validation.gravitation.g_mw, par_ref, prm)
        ax.plot(R, vc_ref, c='k', zorder=1)

        #Approximated stream range
        x_min = 6.8215 #[kpc]
        x_max = 11.657
        ax.plot([x_min, x_min], [0.0, 0.3], linestyle='--', c='b', zorder=0)
        ax.plot([x_max, x_max], [0.0, 0.3], linestyle='--', c='b', zorder=0)

        ax.set_xlim(0.0, 30.0)
        ax.set_ylim(0.0, 0.3)
        ax.set_xlabel('R [kpc]')
        ax.set_ylabel('Vc [kpc/Myr]')

        ax2 = ax.twinx()
        ax2.set_ylim(0.0, invi.units.kpcMyr_to_kms(0.3))
        ax2.set_ylabel('Vc [km/s]')


    @staticmethod
    def circular_velocity_best_fitting(x, x_ref, prm, n=100):
        _fig, ax = fnc.plot.figure(fc=(1.75, 1.25))
        #-----------------------------------------------
        R = np.linspace(2.0, 30.0, n)
        vc = np.zeros(n)
        #-----------------------------------------------
        par_ref = mwm.validation.dicts.array_to_dict(x_ref)
        for i in range(n):
            vc[i] = mwm.circular_velocity.milky_way(R[i], mwm.validation.gravitation.g_mw, par_ref, prm)
        ax.plot(R, vc, c='k', zorder=2)
        #-----------------------------------------------
        for j in range(len(x)):
            par = mwm.validation.dicts.array_to_dict(x[j])
            for i in range(n):
                vc[i] = mwm.circular_velocity.milky_way(R[i], mwm.validation.gravitation.g_mw, par, prm)
            ax.plot(R, vc, c='r', zorder=1, alpha=0.01)
        #-----------------------------------------------
        ax.set_xlim(0.0, 30.0)
        ax.set_ylim(0.0, 0.3)
        ax.set_xlabel('R [kpc]')
        ax.set_ylabel('Vc [kpc/Myr]')

        ax2 = ax.twinx()
        ax2.set_ylim(0.0, invi.units.kpcMyr_to_kms(0.3))
        ax2.set_ylabel('Vc [km/s]')

#-----------------------------------------------------------------------------
