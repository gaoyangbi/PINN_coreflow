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

from parameter import r_inner, r_core, r0, theta_tangent_north, time_reference, time_start, time_end, num_domain_, num_test_, r2d, c1, c2, c3, c4
from mynet import mynet_test
import Fibo_lattice

# set the double precision and the default float type=========================================
torch.set_default_dtype(torch.float64)
dde.config.set_default_float("float64")

# defining the GH_xishu =====================================================================================
my_matrix = dde.Variable(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
external_trainable_variables = [my_matrix]
variable = dde.callbacks.VariableValue(
    external_trainable_variables, period=50, filename="variables.dat"
)
#============================================================================================================


# express the PDE residual of the equation:=============================================================
def pde(x, y):
    # x = [theta, lamda, t]  y1 = [u_theta, u_lamda]  y2 =[{gnm, hnm}]
    # y = [y1, y2]
    y1 = y[:, 0:2]
    # y2 = y[:, 2:]
    F1 = torch.zeros_like(x[:,0:1])
    F2 = torch.zeros_like(x[:,0:1])
    F4 = torch.zeros_like(x[:,0:1]) 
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
    # spec_ = Spectrum(y2, 14, 30)
    # F4 = y2[:,0:1] - y2[:,1:2]
    F4 = F4 + my_matrix[0,0] + my_matrix[0, 1]
    #==========================================================================================
    del u_theta_sin, du_theta_theta, du_lamda_lamda, QG
    del dBr_dtheta, dBr_dlamda
    del y1
    
    return [F1,F2]#,F3 ,F4]
# ===========================================================================================================

# defining the dataset ======================================================================================
theta_lamda = Fibo_lattice.generate_lattice(3200)  # 2N+1 = 8001
time_1     = np.array([ 2002.04174805,2002.12500000,2002.20837402,2002.29174805,2002.37500000,
                        2002.45837402,2002.54174805,2002.62500000,2002.70837402,2002.79174805])- time_reference

setPoint_inputs_1 = Fibo_lattice.broadcast(theta_lamda, time_1)

time_2     = np.array([ 2002.87500000,2002.95837402,2003.04174805,2003.12500000,2003.20837402,
                        2003.29174805,2003.37500000,2003.45837402,2003.54174805,2003.62500000])- time_reference
setPoint_inputs_2 = Fibo_lattice.broadcast(theta_lamda, time_2)
#============================================================================================================

# defining computational geometries===========================================================
space = dde.geometry.Rectangle(xmin=[0, 0], xmax=[np.pi, 2.0 * np.pi])
timedomain_ = dde.geometry.TimeDomain(time_start - time_start, time_end - time_start)
geomtime = dde.geometry.GeometryXTime(space, timedomain_)
#=============================================================================================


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
model = dde.Model(data_1, net)
model.compile("adam", lr=0.001, loss_weights=[c1,c2],external_trainable_variables=external_trainable_variables)
# model.restore("model_para-100.pt")

checkpoint = torch.load("model_para-1000.pt")
model.net.load_state_dict(checkpoint["model_state_dict"])


# ==========================================================================================================


# restoring the model and predicting=============================================================
y_pred = model.predict(setPoint_inputs_1)
result = np.hstack((setPoint_inputs_1*r2d, y_pred))
# ===============================================================================================
with open("output.txt", "w", encoding="utf-8") as f:
    np.savetxt('output.txt', result, fmt='%.6f', delimiter=' ')
    print(external_trainable_variables)
# with torch.no_grad():
#     x_all = np.stack([lat_grid.flatten(), lon_grid.flatten(), time_grid.flatten()], axis=-1)
#     X_domain = torch.tensor(x_all, dtype=torch.float64, requires_grad=False)
#     X_domain = X_domain.to(device)
#     output = model(X_domain)
#     print(output)

