import pathlib
import ctypes as c
import numpy as np

import mwm

#-----------------------------------------------------------------------------

#Gamma function used in test

#Absolute path to master.so:
base_path = pathlib.Path(__file__).parent
file_path = (base_path / "lib.so").resolve()

C = c.CDLL(file_path)

C.test_gamma.argtypes = [c.c_int, c.c_double, c.c_double, c.c_double]
C.test_gamma.restype = c.c_double

def gamma(z, n=2, a=0.0, b=22.44):
    return C.test_gamma(n, a, b, z)

#-----------------------------------------------------------------------------

def save_walkers(name, x):
    np.savez_compressed(name, walkers=x)

#-----------------------------------------------------------------------------

def gaussian(x, mu, sigma):
    return np.exp(-0.5*(x - mu)**2.0/sigma**2.0)/np.sqrt(2.0*np.pi*sigma**2.0)

#-----------------------------------------------------------------------------

def get_options(prm, module=mwm):
    """Get options for the metropolis function from the 'parameters.toml' file."""
    met = prm['metropolis']
    return {'seed': met['seed'],
            'number_steps': met['number_steps'],
            'init_steps': met['init_steps'],
            'x0': module.dicts.dict_to_array(met['x0']),
            'std_x0': met['std_x0'],
            'step_size': module.dicts.dict_to_array(met['step_size']),
            'bounds': module.dicts.dict_to_array(met['bounds'])}

#-----------------------------------------------------------------------------
