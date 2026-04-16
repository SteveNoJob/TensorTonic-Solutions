import numpy as np

def softmax(x):
    """
    Compute the softmax of input x.
    Works for 1D or 2D NumPy arrays.
    For 2D, compute row-wise softmax.
    """
    # Write code here
    x = np.array(x)

    if x.ndim == 1:
        x -= np.max(x)
        e = np.exp(x)
        return  e  /  np.sum(e)

    x -= np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e  /  np.sum(e, axis=1, keepdims=True)
    