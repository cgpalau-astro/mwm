import copy
import numpy as np

import fnc
import invi
import mwm

#-----------------------------------------------------------------------------

class posterior:
    @staticmethod
    def pdf(x, prm, bounds, data):
        #Check x is within bounds
        if not fnc.monte_carlo.markov_chain.within_bounds(x, bounds):
            return 0.0

        #Input parameters to dictionary
        par = mwm.dicts.array_to_dict(x)

        #Initialisation
        p = 1E200 #Avoid overflow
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

        #M68
        #p *= mwm.misc.gaussian(par['M68']['r'], *met_prior['M68']['r'])
        p *= mwm.misc.gaussian(par['M68']['vr'], *met_prior['M68']['vr'])
        p *= mwm.misc.gaussian(par['M68']['mu_delta'], *met_prior['M68']['mu_delta'])
        p *= mwm.misc.gaussian(par['M68']['mu_alpha_str'], *met_prior['M68']['mu_alpha_str'])
        #----------------------------------
        #Likelihood

        #M68 stream
        v_LSR = mwm.circular_velocity.milky_way(par['sun']['R'], mwm.gravitation.g_mw, par, prm) #[kpc/Myr]

        #Sun position
        sun = copy.deepcopy(par['sun'])
        sun['z'] = prm['sun']['z']

        #Initial position globular cluster
        gc_ICRS = np.array([par['M68']['r'],
                            prm['M68']['delta'],
                            prm['M68']['alpha'],
                            par['M68']['vr'],
                            par['M68']['mu_delta'],
                            par['M68']['mu_alpha_str']])
        gc_FSR = invi.coordinates.ICRS_to_FSR(gc_ICRS, sun, v_LSR)

        #Orbit
        orb_FSR = mwm.orbit.integrate(gc_FSR, mwm.gravitation.g_mw, par, prm)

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
