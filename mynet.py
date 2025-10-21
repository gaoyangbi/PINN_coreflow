import torch.nn.init as init
import torch
import numpy as np
from parameter import theta_tangent_north

# defining the module=======================================================================================
class mynet_test(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # sub net
        self.net1 = torch.nn.Sequential(torch.nn.Linear(3, 128), torch.nn.GELU(), torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, 2)).double()
        self.net2 = torch.nn.Sequential(torch.nn.Linear(3, 128), torch.nn.GELU(), torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, 2)).double()
        self.net3 = torch.nn.Sequential(torch.nn.Linear(3, 128), torch.nn.GELU(), torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, 2)).double()
        
        self.net1.apply(init_weights)
        self.net2.apply(init_weights)
        self.net3.apply(init_weights)
        self.regularizer = None 

    def forward(self, x):
        # x = [theta, lamda, t]
        # theta, lamda, t = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        x_neg = torch.cat([np.pi - x[:, 0:1], x[:, 1:2], x[:, 2:3]], dim=1).to(torch.float64)

        out_u_theta = torch.zeros((x.shape[0], 1), device=x.device, dtype=torch.float64)
        out_u_lamda = torch.zeros((x.shape[0], 1), device=x.device, dtype=torch.float64)
        mask1 = x[:, 0] < theta_tangent_north
        mask2 = (x[:, 0] >= theta_tangent_north) & (x[:, 0]  <= (np.pi - theta_tangent_north))
        mask3 = x[:, 0] > (np.pi - theta_tangent_north)


        out_u_theta[mask1] = (self.net1(x)[mask1, 0:1] - self.net3(x_neg)[mask1, 0:1]) * (theta_tangent_north - x[mask1, 0:1])
        out_u_lamda[mask1] = (self.net1(x)[mask1, 1:2] + self.net3(x_neg)[mask1, 1:2])

        out_u_theta[mask2] = (self.net2(x)[mask2, 0:1] - self.net2(x_neg)[mask2, 0:1]) * \
            (x[mask2, 0:1] - theta_tangent_north) * ((np.pi - theta_tangent_north) - x[mask2, 0:1])
        out_u_lamda[mask2] = (self.net2(x)[mask2, 1:2] + self.net2(x_neg)[mask2, 1:2])

        out_u_theta[mask3] = (self.net3(x)[mask3, 0:1] - self.net1(x_neg)[mask3, 0:1]) * (x[mask3, 0:1] - (np.pi - theta_tangent_north))
        out_u_lamda[mask3] = (self.net3(x)[mask3, 1:2] + self.net1(x_neg)[mask3, 1:2])

        del x_neg
        return torch.cat([out_u_theta, out_u_lamda],dim=1)
# ==========================================================================================================


# init the module  =========================================================================================
def init_weights(m):
    if isinstance(m, torch.nn.Linear):
        init.normal_(m.weight, mean=0.0, std=0.1)  #
        if m.bias is not None:
            init.constant_(m.bias, 0.0)
# ==========================================================================================================
