import numpy as np
from parameter import r_inner, r_core, r0, l_chaos, l_max
import pyshtools as pysh
import numpy as np
import SHcoef_read
# import matplotlib.pyplot as plt

def Spec_ref(coef_path, num_mons):
    ghlm_0 = SHcoef_read.Read(coef_path, num_mons, 20)
    spec   = np.zeros((ghlm_0.shape[2], ghlm_0.shape[3]))
    coef   = np.zeros((spec.shape[0]))
    log10_a= np.zeros((ghlm_0.shape[2], ghlm_0.shape[3]))
    x      = np.arange(0, l_max+1, 1)
    S_ref  = np.zeros((l_max-l_chaos,ghlm_0.shape[3]))


    for i in range(ghlm_0.shape[3]):
        spec[:,i] = pysh.spectralanalysis.spectrum(ghlm_0[:,:,:,i], normalization='4pi', convention='power')


    for n in range(spec.shape[0]):
        coef[n] = (n+1) * (r0 / r_core)**(2*n+4)

    for i in range(ghlm_0.shape[3]):
        log10_a[:,i] = np.log10(np.multiply(coef, spec[:,i]))

    # linear fitting
    a, b = np.polyfit(x[1:l_chaos+1], log10_a[1:l_chaos+1] , 1)
    for i in range(ghlm_0.shape[3]):
        S_ref[:,i] = 10**(a[i] * x[l_chaos+1:l_max+1] + b[i])

    return S_ref