import numpy as np

def sigmoid(x):
    """
    Vectorized sigmoid function.
    """
    # Write code here
    x_npa = np.array(x)
    e = np.exp(-x_npa)
    return 1 / (1 +  e)