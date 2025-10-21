import numpy as np
import pyshtools as shtools


def Read(coef_path, num_mons, lmax):
    clm = np.zeros((2, (lmax + 1), (lmax + 1), num_mons), dtype=np.float64, order='F')
    for i in range(1, num_mons+1):
        file_name = coef_path + 'SH_coef_' + str(i).zfill(3) + '.txt'
        clm[:,:,:,i-1] = shtools.SHCoeffs.from_file(file_name, format='shtools', skip=0).coeffs
    return clm

# r0      = 6371200.0
# coef_path = '2002_2015_global_result_coef_0/'
# # clm = np.zeros((2, (20 + 1), (20 + 1), 168), dtype=np.float64)
# clm = Read(coef_path, 168, 20)
# # clm = shtools.SHCoeffs.from_file('SH_coef_084.txt', format='shtools', skip=0).coeffs
# print(clm[:,:,:,167])


# class SHcoef(object):
#     def __init__(self, lmax, start_year, end_year, deriv):
#         self.lmax = lmax
#         self.start_year = start_year
#         self.end_year = end_year
#         self.nmons = (end_year - start_year + 1)*12
#         self.derivative = deriv
#         # self.coef = np.zeros((self.nyears, (lmax + 1) * (lmax + 2) // 2), dtype=np.float32)
#         # self.shcoef[:, 0] = 1.0

#     def read(self, coef_path):
#         return


