import deepxde as dde
import numpy as np
import torch
import pyshtools as shtools
from parameter import *
import Fibo_lattice

class dataset():

    def __init__(self):
        theta_lamda = Fibo_lattice.generate_lattice(N)  # 2N+1 = 6401
        self.time_ = np.zeros((12, year))  # time steps
        self.setPoint_inputs = np.zeros((12*(2*N+1), 3, year))  # (time steps * number of points in the lattice, 3)
        for i in range(year):
            self.time_[:, i] = np.arange(1.00/24.0 , 1, 1.00/12.0) + i + time_start
            self.setPoint_inputs[:,:,i] = Fibo_lattice.broadcast(theta_lamda, self.time_[:, i])

