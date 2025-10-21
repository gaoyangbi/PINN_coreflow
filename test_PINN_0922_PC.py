import deepxde as dde
import numpy as np
import torch
import pyshtools as shtools

import os
import torch.nn.init as init

from time import time
import SHcoef_read
import gc
import psutil

import ctypes

from parameter import *
from mynet import mynet_test
import Fibo_lattice
import linear
import utils
import data_define


# set the double precision and the default float type=========================================
torch.set_default_dtype(torch.float64)
dde.config.set_default_float("float64")

earlystop = dde.callbacks.EarlyStopping(
    monitor="loss_train",       # 
    patience=10,        # 
    baseline=None,        # 
)
# ============================================================================================not use !!!

# prepare the data===========================================================================================
ghlm_0 = SHcoef_read.Read('1998_2024_global_result_coef_0/', 324, 20)
ghlm_1 = SHcoef_read.Read('1998_2024_global_result_coef_1/', 324, 20)
ghlm_2 = SHcoef_read.Read('1998_2024_global_result_coef_2/', 324, 20)
S_ref  = torch.tensor(linear.Spec_ref('1998_2024_global_result_coef_0/', 324), device="cuda")
#============================================================================================================

#read SH_Fortran_DLL=========================================================================================
lib = ctypes.CDLL('./libSH_Synthesis.so')
lib.dF_dlamda.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS"), ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.dF_dlamda.restype = ctypes.c_double
lib.dF_dtheta.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS"), ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.dF_dtheta.restype = ctypes.c_double
#============================================================================================================


def H_c(s_):
    return torch.sqrt(r_core**2 - s_**2)

def H_i(s_):
    return torch.sqrt(r_inner**2 - s_**2)

def s(theta):
    return r_core * torch.sin(theta)


# defining computational geometries=====================================================================
space = dde.geometry.Rectangle(xmin=[0, 0], xmax=[np.pi, 2.0 * np.pi])
timedomain_ = dde.geometry.TimeDomain(0 , time_end - time_start)
geomtime = dde.geometry.GeometryXTime(space, timedomain_)
#=======================================================================================================

# defining the dataset ======================================================================================
data_set = data_define.dataset()
#============================================================================================================

# defining the GH_xishu =====================================================================================
GH_max_cpu = np.zeros((2, (l_max+1), (l_max+1), num_time))
GH_max_cpu.fill(0.00001)
GH_max_cpu[:,0:21,0:21,:] = ghlm_0[:,:,:,(year_start-year_reference)*12:(year_end-year_reference)*12]
GH_max = dde.Variable(torch.tensor(GH_max_cpu, device="cuda"))
#============================================================================================================

coef   = torch.zeros((l_max+1))
for n in range(l_max+1):
    coef[n] = (n+1) * (r0 / r_core)**(2*n+4)



# # defining the GH_xishu =====================================================================================
# my_matrix = dde.Variable(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
# external_trainable_variables = [my_matrix]
# variable = dde.callbacks.VariableValue(
#     external_trainable_variables, period=50, filename="variables.dat"
# )
# #============================================================================================================

index = data_set.setPoint_inputs.shape[0]
Br_cpu_ = torch.zeros(index, 5, year, device='cpu')

for j in range(year):
    num = np.round(data_set.setPoint_inputs[:, 2, j]/ 0.0833333)
    for i in range(index):
        Br_cpu_[i, 0, j] = shtools.gravmag.MakeMagGridPoint(ghlm_0[:,:,:,int(num[i])], r0, r_core, 90.0-data_set.setPoint_inputs[i,0,j]*r2d, data_set.setPoint_inputs[i,1,j]*r2d, 13, 1)[0] / 1000.0
        Br_cpu_[i, 1, j] = shtools.gravmag.MakeMagGridPoint(ghlm_1[:,:,:,int(num[i])], r0, r_core, 90.0-data_set.setPoint_inputs[i,0,j]*r2d, data_set.setPoint_inputs[i,1,j]*r2d, 17, 1)[0] / 1000.0
        Br_cpu_[i, 2, j] = shtools.gravmag.MakeMagGridPoint(ghlm_2[:,:,:,int(num[i])], r0, r_core, 90.0-data_set.setPoint_inputs[i,0,j]*r2d, data_set.setPoint_inputs[i,1,j]*r2d, 9, 1)[0] / 1000.0
    
        arr_c = np.asfortranarray(ghlm_0[:,:,:,int(num[i])], dtype=np.float64)
        Br_cpu_[i, 3, j] = lib.dF_dtheta(arr_c, 13, r0, r_core, data_set.setPoint_inputs[i,0,j], data_set.setPoint_inputs[i,1,j], 20) / 1000.0
        Br_cpu_[i, 4, j] = lib.dF_dlamda(arr_c, 13, r0, r_core, data_set.setPoint_inputs[i,0,j], data_set.setPoint_inputs[i,1,j], 20) / 1000.0

        del arr_c
    
#============================================================================================================

# express the PDE residual of the equation:=============================================================
def pde(x, y):
    # x = [theta, lamda, t]  y1 = [u_theta, u_lamda]  y2 =[{gnm, hnm}]
    # y = [y1, y2]
    y1 = y[:, 0:2]
    # y2 = y[:, 2:]
    F1 = torch.zeros_like(x[:,0:1])
    F2 = torch.zeros_like(x[:,0:1])
    F4 = torch.zeros(l_max-l_chaos, num_time)
    # calculate F1 ============================================================================
    #  [d(u_theta * sin_theta)/d(theta)] / (r*sin_theta)
    u_theta_sin = torch.zeros_like(x[:,0:1])
    du_theta_theta = torch.zeros_like(x[:,0:1])
    du_lamda_lamda = torch.zeros_like(x[:,0:1])

    u_theta_sin[:,:] = y1[:,0:1] * torch.sin(x[:,0:1])
    du_theta_theta[:,:] = dde.grad.jacobian(u_theta_sin, x, i=0, j=0) / (r_core * torch.sin(x[:,0:1]))
    #  [d(u_lamda)/d(lamda)] / (r*sin_theta)    
    du_lamda_lamda[:,:] = dde.grad.jacobian(y1, x, i=1, j=1) / (r_core * torch.sin(x[:,0:1]))
    # -------------------------------------------------------------------------------------------
    QG = torch.zeros_like(x[:,0:1])
    # the northern hemisphere inside the TC
    mask = x[:, 0] < theta_tangent_north
    QG[mask, :] = (H_i(s(x[mask,0:1])) - H_c(s(x[mask,0:1]))) / H_i(s(x[mask,0:1])) * torch.tan(x[mask,0:1]) / r_core * y1[mask,0:1]
    # --------------------------------------------------------------------------------------------
    # the southern hemisphere inside the TC
    mask = x[:, 0] > (np.pi - theta_tangent_north)
    QG[mask, :] = (H_i(s(x[mask,0:1])) + H_c(s(x[mask,0:1]))) / H_i(s(x[mask,0:1])) * torch.tan(x[mask,0:1]) / r_core * y1[mask,0:1]
    # --------------------------------------------------------------------------------------------
    # outside the TC
    mask = (x[:, 0] >= theta_tangent_north) & (x[:, 0] <= (np.pi - theta_tangent_north))
    QG[mask, :] = 2.0 * torch.tan(x[mask,0:1]) / r_core * y1[mask,0:1]
    # --------------------------------------------------------------------------------------------
    F1[:,:] = du_theta_theta + du_lamda_lamda - QG

    #==========================================================================================

    # calculate F2 ============================================================================
    # Br = [Br dBr_t dBr_tt dBr/dtheta dBr/dlamda]
    # calculate Br--------------------


    # grad_Br:  dBr/dtheta*(1/r), dBr/dlamda*(1/r*sin(theta))
    dBr_dtheta = torch.zeros_like(x[:,0:1])
    dBr_dlamda = torch.zeros_like(x[:,0:1])

    dBr_dtheta[:,:] = (Br[:, 3:4] / (r_core)).reshape(-1,1)
    dBr_dlamda[:,:] = (Br[:, 4:5] / (r_core * torch.sin(x[:,0:1]))).reshape(-1,1)
 
    F2[:,:] = Br[:, 1:2] + (du_theta_theta + du_lamda_lamda) * (Br[:, 0:1]) + (y1[:, 0:1] * dBr_dtheta + y1[:, 1:2] * dBr_dlamda) 
    #==========================================================================================

    # calculate F4 ============================================================================

    for i in range(num_time):
        F4[:, i] = utils.spectrum_tensor(GH_max[:,:,:,i], normalization='4pi', convention='power')[l_chaos+1:l_max+1] * coef[l_chaos+1:l_max+1]

    F4 = F4 - S_ref[:,(year_start-year_reference)*12:(year_end-year_reference)*12]

    #==========================================================================================
    # F4 = F4 + utils.test(GH_max[:,:,:,0])
    # F4 = F4 + GH_max[0,10,0,0]
    # F4 = F4 + my_matrix[0,1]
    # #==========================================================================================

    del u_theta_sin, du_theta_theta, du_lamda_lamda, QG
    del dBr_dtheta, dBr_dlamda
    del y1
    
    return [F1,F2,F4]#,F3 ,F4]
# ===========================================================================================================


# defining the PDE Time=====================================================================================
data_list = []
for j in range(year):
    data = dde.data.TimePDE(
        geomtime,
        pde,
        [],
        num_domain=num_domain_,
        num_test=num_test_,
        anchors=data_set.setPoint_inputs[:,:,j]
        )

    data_list.append(data)


# ==========================================================================================================
external_trainable_variables = [GH_max]
net = mynet_test()
model = dde.Model(data_list[0], net)
model.compile("adam", lr=0.001, loss_weights=[c1,c2,c4],external_trainable_variables=external_trainable_variables)

for i in range(epoch):
    for j in range(year):        
        result_dir = "result_1017/year_" + str(int(j+year_start)).zfill(4) + "/result_loss_" + str(i).zfill(3) + "/"
        os.makedirs(result_dir, exist_ok=True)        
        model.data = data_list[j]
        Br = Br_cpu_[:,:,0].to("cuda")
        losshistory, train_state = model.train(iterations=2000, display_every=1) # , callbacks=[earlystop])
        del Br
        dde.saveplot(losshistory, train_state, issave=True, isplot=True, output_dir=result_dir)

        # np.save("test"+str(int(i)).zfill(4)+str(int(j)).zfill(4)+".npy", GH_max.detach().cpu().numpy())



# ==========================================================================================================
# net = mynet_test()

# for i in range(4):
#     for j in range(year):
#         external_trainable_variables = [GH_max]
#         result_dir = "result_1015/year_" + str(int(j+year_start)).zfill(4) + "/result_loss_" + str(i).zfill(3) + "/"
#         os.makedirs(result_dir, exist_ok=True)
#         model = dde.Model(data_list[j], net)
#         model.compile("adam", lr=0.001, loss_weights=[c1,c2,c4],external_trainable_variables=external_trainable_variables)
#         Br = Br_cpu_[:,:,0].to("cuda")
#         losshistory, train_state = model.train(iterations=200, display_every=1) # , callbacks=[earlystop])
#         del Br, external_trainable_variables, model
#         dde.saveplot(losshistory, train_state, issave=True, isplot=True, output_dir=result_dir)

#         np.save("test"+str(int(i)).zfill(4)+str(int(j)).zfill(4)+".npy", GH_max.detach().cpu().numpy())



# save the model===========================================================================================
model.save("model_para"+str(int(year_start)).zfill(4)+"_"+str(int(year_end)).zfill(4))

# print(utils.spectrum_tensor(GH_max[:,:,:,0], normalization='4pi', convention='power')* coef)

np.save("external_array"+str(int(year_start)).zfill(4)+".npy", GH_max.detach().cpu().numpy())
