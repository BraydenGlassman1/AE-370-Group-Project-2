"""Dimensionless torsional wave equation. Only NumPy is needed for marching.
Time s=t/t0, position X=x/L, u=theta/(T0*L/K0), v=du/ds.
The arrays hold nodes 1..N only. The root (node 0) is identically zero.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class History:
    u: np.ndarray           # free-node displacement at final time
    v: np.ndarray           # free-node velocity at final time
    tip: np.ndarray         # tip displacement at all time levels
    dt: float


def march(n, r, beta, dt, end, duration=None, test="pulse"):
    """Integrate the flux-balance equations by classical RK4.

    Inputs must place the final time and the end of the load on time levels.
    Use test='mode' with r=1 and beta=0, or 'manufactured' for a source test.
    """
    if n < 2 or not (0 < r <= 1) or beta < 0 or dt <= 0 or end <= 0:
        raise ValueError("Invalid grid or wing parameters.")
    steps = int(round(end / dt))
    if abs(steps * dt - end) > 1.e-12:
        raise ValueError("Choose a step that divides the observation window.")
    x = np.arange(1, n + 1) / n
    k_over_h = n * (1.0 - (1.0 - r) * (x - 0.5 / n))
    x2 = x*x
    if test == "mode":
        if r != 1 or beta != 0:
            raise ValueError("The uniform, undamped exact mode needs r=1 and beta=0.")
        u = np.sin(np.pi * x / 2)
    elif test == "manufactured":
        u = x2.copy()
        source_shape = -x2 - 2 * (1 - 2 * (1 - r) * x)
    elif test == "pulse":
        if duration is None or duration <= 0 or abs(round(duration/dt)*dt-duration) > 1.e-12:
            raise ValueError("The positive pulse length must be a multiple of dt.")
        u = np.zeros(n)
    else:
        raise ValueError("Unknown test")
    v = np.zeros(n)
    tip = np.empty(steps+1)
    tip[0] = u[-1]
    q = np.empty(n)

    def acceleration(u_stage, v_stage, s):
        # q[i] is the torque on the face between global nodes i and i+1.
        q[0] = u_stage[0]
        np.subtract(u_stage[1:], u_stage[:-1], out=q[1:])
        q[:] *= k_over_h
        load = 0.0
        if test == "pulse" and 0 < s < duration:
            load = math.sin(math.pi * s / duration)**2
        elif test == "manufactured":
            load = 2 * r * math.cos(s)
        a = np.empty_like(u_stage)
        np.subtract(q[1:], q[:-1], out=a[:-1])
        a[-1] = 2.0 * (load - q[-1])    # half a cell contributes inertia
        a *= n
        a -= beta * v_stage
        if test == "manufactured":
            a += source_shape * math.cos(s) - beta*x2 * math.sin(s)
        return a

    half = 0.5 * dt
    sixth = dt / 6
    for j in range(steps):
        s = j*dt
        # Stage derivatives are (v_i, a_i). None of the stages overwrites u or v.
        a1 = acceleration(u, v, s)
        v2 = v + half*a1
        a2 = acceleration(u + half*v, v2, s + half)
        v3 = v + half*a2
        a3 = acceleration(u + half*v2, v3, s + half)
        v4 = v + dt*a3
        a4 = acceleration(u + dt*v3, v4, s + dt)
        u += sixth*(v + 2*(v2+v3) + v4)
        v += sixth*(a1 + 2*(a2+a3) + a4)
        tip[j+1] = u[-1]
    if not np.all(np.isfinite(tip)):
        raise FloatingPointError("Nonfinite solution. Check the grid and time step.")
    return History(u, v, tip, dt)


def peak(tip, dt):
    """Compare both endpoints and parabolic fits to local maxima of |u|."""
    z = np.abs(tip)
    idx = np.flatnonzero((z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:])) + 1
    left, mid, right = z[idx-1], z[idx], z[idx+1]
    offset = 0.5 * (left-right) / (left-2*mid+right)
    height = mid + 0.25*(right-left)*offset
    heights = np.r_[z[0], height, z[-1]]
    times = np.r_[0., idx+offset, len(z)-1] * dt
    k = np.argmax(heights)        # first maximum breaks an exact tie
    return float(heights[k]), float(times[k])


def static_twist(r):
    """Unit steady torque on the same wing, normalized by the uniform twist."""
    return 1.0 if r == 1.0 else -math.log(r)/(1.0-r)
