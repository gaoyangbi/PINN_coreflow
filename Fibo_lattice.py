import numpy as np


# Fibo lattice=====================================================================================
def generate_lattice(N):
    """
    Generate a Fibonacci lattice with N points.
    
    Parameters:
    N (int): imput Number 
    ## 2N+1 is the number of points in the lattice.
    
    Returns:
    np.ndarray: Array of shape (2N+1, 2) containing the coordinates of the lattice points.
    """
    index = np.arange(-N, N+1, dtype=np.float64)  # indices from -N to N
    lat   = np.arcsin( (2*index) / (2*N + 1) )
    theta = np.pi/2.0 + lat
    phi   = (1.0 + np.sqrt(5.0).astype(np.float64)) / 2.0  # golden ratio

    lamda   = np.mod(2.0 * np.pi * index / phi, 2.0 * np.pi)  # longitude increment
    
    setPoint_inputs = np.column_stack((theta, lamda))
    
    
    return setPoint_inputs

def broadcast(lattice, time):
    """
    Broadcast the lattice points to match the time dimension.
    
    Parameters:
    lattice (np.ndarray): Array of shape (2N+1, 2) containing the coordinates of the lattice points.
    time (np.ndarray): Array of shape (n) :The number of time steps to broadcast to.
    
    Returns:
    np.ndarray: Array of shape (n*(2N+1), 3) containing the broadcasted lattice points.
    """
    n = time.shape[0]  # Get the number of time steps

    # step 1: Expand the lattice dimensions from (1, 2N+1, 2) to (3, 2N+1, 2) for broadcasting
    A_expand    = lattice[None, :, :]  # Expand dimensions to (1, 2N+1, 2)
    A_broadcast = np.broadcast_to(A_expand, (n, lattice.shape[0], lattice.shape[1])) 

    # step 2: Expand the time array from (n,1,1) to (n,2N+1,1)
    B_expand    = time[:, None, None]  # Expand dimensions to (n, 1, 1)
    B_broadcast = np.broadcast_to(B_expand, (n, lattice.shape[0], 1))  # Broadcast to (n, 2N+1, 1)

    # step 3: Concatenate the broadcasted lattice points and time array along the last axis
    result      = np.concatenate((A_broadcast, B_broadcast), axis=-1)  # Concatenate along the last axis

    return result.reshape(n * lattice.shape[0], 3)  # Reshape to (n*(2N+1), 3)