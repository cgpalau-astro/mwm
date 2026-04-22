import numpy as np

import fnc
import mwm

#-----------------------------------------------------------------------------

class load:
    @staticmethod
    def data(name_folder, prm):
        #Load MW circular velocity curve [kpc/Myr]
        vc = mwm.circular_velocity.load_zhou(f"{name_folder}/{prm['data']['circular_velocity']}")

        return {'vc': vc}

#-----------------------------------------------------------------------------

class dicts:
    @staticmethod
    def dict_to_array(dic):
        x = [None]*11
        #---------------------------------
        x[0] = dic['sun']['R']
        x[1] = dic['sun']['U']
        x[2] = dic['sun']['V']
        x[3] = dic['sun']['W']
        #---------------------------------
        x[4] = dic['d']['sigma']
        x[5] = dic['d']['a']
        x[6] = dic['d']['h']
        #---------------------------------
        x[7] = dic['dh']['rho_0']
        x[8] = dic['dh']['gamma']
        x[9] = dic['dh']['a']
        x[10] = dic['dh']['q']
        #---------------------------------
        return np.array(x)

    @staticmethod
    def array_to_dict(x):
        sun = {'R': x[0], 'U': x[1], 'V': x[2], 'W': x[3]}

        d = {'sigma': x[4], 'a': x[5], 'h': x[6]}

        dh = {'rho_0': x[7], 'gamma': x[8], 'a': x[9], 'q': x[10]}

        return {'sun': sun, 'd': d, 'dh': dh}

    @staticmethod
    def index_to_label(i):
        labels = ['sun_R', 'sun_U', 'sun_V', 'sun_W',
                  'd_sigma', 'd_a', 'd_h',
                  'dh_rho_0', 'dh_gamma', 'dh_a', 'dh_q']
        return labels[i]

#-----------------------------------------------------------------------------

class gravitation:
    @staticmethod
    def g_mw(i, x, y, z, par, prm):
        return mwm.gravitation.g_mw(i, x, y, z, par, prm)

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
        p = 1.0
        #----------------------------------
        #Priors
        met_prior = prm['metropolis']['prior']

        #Sun
        p *= mwm.misc.gaussian(par['sun']['R'], *met_prior['sun']['R'])
        p *= mwm.misc.gaussian(par['sun']['U'], *met_prior['sun']['U'])
        p *= mwm.misc.gaussian(par['sun']['V'], *met_prior['sun']['V'])
        p *= mwm.misc.gaussian(par['sun']['W'], *met_prior['sun']['W'])

        #Disc
        p *= mwm.misc.gaussian(par['d']['a'], *met_prior['d']['a'])
        p *= mwm.misc.gaussian(par['d']['h'], *met_prior['d']['h'])
        #----------------------------------
        #Likelihood

        #Circular Velocity
        p *= mwm.circular_velocity.eval_intersection(data, mwm.gravitation.g_mw, par, prm)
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
