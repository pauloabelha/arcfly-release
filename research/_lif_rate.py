"""LIF rate helper retained from the original ARC-Fly research code."""
import numpy as np

def rate(current):
    """Constant-current LIF rate / 100 Hz and derivative w.r.t. current.

    Derived from native rest -52, threshold -45, membrane tau 20 ms, and
    refractory 2.2 ms. Finite windows, synaptic pulses and delays are omitted.
    """
    active = current > 7
    safe = np.maximum(current, 7 + 1e-5)
    period = 2.2 + 20 * np.log(safe / (safe - 7))
    value = np.where(active, 10 / period, 0)
    derivative = np.where(active, 200 * 7 / (safe * (safe - 7) * period**2), 0)
    return value, derivative
