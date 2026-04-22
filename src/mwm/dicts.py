"""Definitions of dictionaries.

Note
----
1)  Python does not copy when defining a dictionary. For example:
    x = np.zeros(10)
    d = {'x': x}
    x[3] = 5.0
    print(d['x'])

    To copy:
    import copy
    x = np.zeros(10)
    d = copy.deepcopy({'x': x})
    x[3] = 5.0
    print(d['x'])"""

import numpy as np

#-----------------------------------------------------------------------------

def dict_to_array(dic):
    x = [None]*15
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
    #x[8] = dic['dh']['beta']
    x[8] = dic['dh']['gamma']
    x[9] = dic['dh']['a']
    x[10] = dic['dh']['q']
    #---------------------------------
    x[11] = dic['M68']['r']
    x[12] = dic['M68']['vr']
    x[13] = dic['M68']['mu_delta']
    x[14] = dic['M68']['mu_alpha_str']
    #---------------------------------
    return np.array(x)

#-----------------------------------------------------------------------------

def array_to_dict(x):
    sun = {'R': x[0], 'U': x[1], 'V': x[2], 'W': x[3]}

    d = {'sigma': x[4], 'a': x[5], 'h': x[6]}

    dh = {'rho_0': x[7], 'gamma': x[8], 'a': x[9], 'q': x[10]} #'beta': x[8]

    M68 = {'r': x[11], 'vr': x[12], 'mu_delta': x[13], 'mu_alpha_str': x[14]}

    return {'sun': sun, 'd': d, 'dh': dh, 'M68': M68}

#-----------------------------------------------------------------------------

def index_to_label(i):
    labels = ['sun_R', 'sun_U', 'sun_V', 'sun_W',
              'd_sigma', 'd_a', 'd_h',
              'dh_rho_0', 'dh_gamma', 'dh_a', 'dh_q',
              'M68_r', 'M68_vr', 'M68_mu_delta', 'M68_mu_alpha_str']
    return labels[i]

#-----------------------------------------------------------------------------
