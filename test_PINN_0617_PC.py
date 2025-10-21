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
ghlm_0 = SHcoef_read.Read('2002_2015_global_result_coef_0/', 168, 20)
ghlm_1 = SHcoef_read.Read('2002_2015_global_result_coef_1/', 168, 20)
ghlm_2 = SHcoef_read.Read('2002_2015_global_result_coef_2/', 168, 20)
S_ref  = torch.tensor(linear.Spec_ref('2002_2015_global_result_coef_0/', 168), device="cuda")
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
theta_lamda = Fibo_lattice.generate_lattice(N)  # 2N+1 = 6401
time_1     = np.array([ 2002.04174805,2002.12500000,2002.20837402,2002.29174805,2002.37500000,
                        2002.45837402,2002.54174805,2002.62500000,2002.70837402,2002.79174805])- time_reference

setPoint_inputs_1 = Fibo_lattice.broadcast(theta_lamda, time_1)

time_2     = np.array([ 2002.87500000,2002.95837402,2003.04174805,2003.12500000,2003.20837402,
                        2003.29174805,2003.37500000,2003.45837402,2003.54174805,2003.62500000])- time_reference
setPoint_inputs_2 = Fibo_lattice.broadcast(theta_lamda, time_2)
#============================================================================================================

# defining the GH_xishu =====================================================================================
GH_max_cpu = np.zeros((2, (l_max+1), (l_max+1), 168))
GH_max_cpu.fill(0.00001)
GH_max_cpu[:,0:21,0:21,:] = ghlm_0[:,:,:,:]
GH_max = dde.Variable(torch.tensor(GH_max_cpu, device="cuda"))
external_trainable_variables = [GH_max]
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

index = setPoint_inputs_1.shape[0]
num = np.round(setPoint_inputs_1[:, 2]/ 0.08337402)    
Br_cpu_1 = torch.zeros(index, 5, device='cpu')
for i in range(index):
    Br_cpu_1[i, 0] = shtools.gravmag.MakeMagGridPoint(ghlm_0[:,:,:,int(num[i])], r0, r_core, 90.0-setPoint_inputs_1[i,0]*r2d, setPoint_inputs_1[i,1]*r2d, 13, 1)[0] / 1000.0
    Br_cpu_1[i, 1] = shtools.gravmag.MakeMagGridPoint(ghlm_1[:,:,:,int(num[i])], r0, r_core, 90.0-setPoint_inputs_1[i,0]*r2d, setPoint_inputs_1[i,1]*r2d, 17, 1)[0] / 1000.0
    Br_cpu_1[i, 2] = shtools.gravmag.MakeMagGridPoint(ghlm_2[:,:,:,int(num[i])], r0, r_core, 90.0-setPoint_inputs_1[i,0]*r2d, setPoint_inputs_1[i,1]*r2d, 9, 1)[0] / 1000.0
    
    arr_c = np.asfortranarray(ghlm_0[:,:,:,int(num[i])], dtype=np.float64)
    Br_cpu_1[i, 3] = lib.dF_dtheta(arr_c, 13, r0, r_core, setPoint_inputs_1[i,0], setPoint_inputs_1[i,1], 20) / 1000.0
    Br_cpu_1[i, 4] = lib.dF_dlamda(arr_c, 13, r0, r_core, setPoint_inputs_1[i,0], setPoint_inputs_1[i,1], 20) / 1000.0

    del arr_c



index = setPoint_inputs_2.shape[0]
num = np.round(setPoint_inputs_2[:, 2]/ 0.08337402)    
Br_cpu_2 = torch.zeros(index, 5, device='cpu')
for i in range(index):
    Br_cpu_2[i, 0] = shtools.gravmag.MakeMagGridPoint(ghlm_0[:,:,:,int(num[i])], r0, r_core, 90.0-setPoint_inputs_2[i,0]*r2d, setPoint_inputs_2[i,1]*r2d, 13, 1)[0] / 1000.0
    Br_cpu_2[i, 1] = shtools.gravmag.MakeMagGridPoint(ghlm_1[:,:,:,int(num[i])], r0, r_core, 90.0-setPoint_inputs_2[i,0]*r2d, setPoint_inputs_2[i,1]*r2d, 17, 1)[0] / 1000.0
    Br_cpu_2[i, 2] = shtools.gravmag.MakeMagGridPoint(ghlm_2[:,:,:,int(num[i])], r0, r_core, 90.0-setPoint_inputs_2[i,0]*r2d, setPoint_inputs_2[i,1]*r2d, 9, 1)[0] / 1000.0
    
    arr_c = np.asfortranarray(ghlm_0[:,:,:,int(num[i])], dtype=np.float64)
    Br_cpu_2[i, 3] = lib.dF_dtheta(arr_c, 13, r0, r_core, setPoint_inputs_2[i,0], setPoint_inputs_2[i,1], 20) / 1000.0
    Br_cpu_2[i, 4] = lib.dF_dlamda(arr_c, 13, r0, r_core, setPoint_inputs_2[i,0], setPoint_inputs_2[i,1], 20) / 1000.0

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

    F4 = F4 - S_ref[:, 0:(num_time)]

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
data_1 = dde.data.TimePDE(
    geomtime,
    pde,
    [],
    num_domain=num_domain_,
    num_test=num_test_,
    anchors=setPoint_inputs_1
    )

data2 = dde.data.TimePDE(
    geomtime,
    pde,
    [],
    num_domain=num_domain_,
    num_test=num_test_,
    anchors=setPoint_inputs_2
    )
# ==========================================================================================================

net = mynet_test()
for i in range(1):
    result_dir = "result_0901/01/result_loss" + str(i).zfill(3) + "/"
    os.makedirs(result_dir, exist_ok=True)
    model = dde.Model(data_1, net)
    model.compile("adam", lr=0.001, loss_weights=[c1,c2,c4],external_trainable_variables=external_trainable_variables)
    Br = Br_cpu_1.to("cuda")
    losshistory, train_state = model.train(iterations=30, display_every=1) # , callbacks=[earlystop])
    del Br
    dde.saveplot(losshistory, train_state, issave=True, isplot=True, output_dir=result_dir)
    # print(GH_max[0,10,0,0])
    # print(my_matrix[0,1])

    result_dir = "result_0901/02/result_loss" + str(i).zfill(3) + "/"
    os.makedirs(result_dir, exist_ok=True)
    model = dde.Model(data2, net)
    model.compile("adam", lr=0.001, loss_weights=[c1,c2,c4],external_trainable_variables=external_trainable_variables)
    Br = Br_cpu_2.to("cuda")
    losshistory, train_state = model.train(iterations=30, display_every=1) # , callbacks=[earlystop])
    del Br
    dde.saveplot(losshistory, train_state, issave=True, isplot=True, output_dir=result_dir)
    # print(GH_max[0,10,0,0])
    # print(my_matrix[0,1])

# save the model===========================================================================================
model.save("model_para")

print(utils.spectrum_tensor(GH_max[:,:,:,0], normalization='4pi', convention='power')* coef)



