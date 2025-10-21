import numpy as np

# parameters======================================================================================
# unit: (km)   (uT)
r_inner = 1225.0000  
r_core  = 3485.0000
r0      = 6371.2000
year_reference = 1998
year_start = 2019
year_end   = 2025   # not include this year   means: up to the end of 2014
c1 = 1.0/(0.025)**2
c2 = 1.0/(5.0)**2
c3 = 1.0/(0.16)**2
c4 = 1.0/(2.09e9)**2
N  = 3200 # parameter of Fibo points
l_chaos = 13  # maximum degree of chaos model
l_max = 30  # maximum degree of linear model
epoch = 10  # number of training epoch


theta_tangent_north = np.arcsin(r_inner/r_core)
time_reference = year_start + 1.00/24.00  # Reference time in decimal year format
time_start =  year_start - time_reference
time_end   = year_end - time_reference
num_domain_= 0
num_test_  = None
r2d = 180.0/np.pi



year = int(year_end - year_start) # number of years
num_time = int(12 * year) # number of time steps