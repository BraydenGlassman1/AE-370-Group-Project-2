"""Verification by independent solutions, refinement, and a modal stability test."""
from pathlib import Path
import csv
import numpy as np
from scipy.linalg import eigvalsh_tridiagonal
from wing_solver import march
from run_sweep import RATIOS, DATA


def write(name, header, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA/(name + ".csv")).open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(header)
        out.writerows(rows)


def errors(e):
    a = np.abs(e)
    return (float(max(a)), float(a[-1]),
            float(np.sqrt((np.sum(a[:-1]**2)+0.5*a[-1]**2)/len(a))))


def convergence():
    rows = []
    for test, r, beta in [("mode", 1.0, 0.), ("manufactured", 0.50, 0.10)]:
        previous = None
        for n in [16, 32, 64, 128, 256]:
            x = np.arange(1,n+1)/n
            if test == "mode":
                exact = np.sin(np.pi*x/2)*np.cos(np.pi/2)
            else:
                exact = x**2*np.cos(1.0)
            a = march(n, r, beta, 1/1024, 1., test=test)
            b = march(n, r, beta, 1/2048, 1., test=test)
            e = errors(a.u-exact)
            order = np.log2(previous/e[0]) if previous is not None else np.nan
            change = abs(errors(b.u-exact)[0]-e[0])/e[0]
            rows.append((test,n,1/n,*e,order,change))
            previous = e[0]
    header = ["test","N","h","max_error","tip_error","grid_error","order","step_change"]
    write("space",header,rows)
    assert max(row[-1] for row in rows) < 1.e-4
    assert all(1.95 < row[-2] < 2.05 for row in rows if row[1] != 16)
    # Pulse at fixed N. Reference time steps are 1/4096 and 1/8192.
    def pulse_at_one(inv_dt):
        return march(16, 0.30, 0.10, 1/inv_dt, 1., 0.25).u
    ref = pulse_at_one(4096)
    ref_change = errors(ref-pulse_at_one(8192))[0]
    rows = []
    previous = None
    for inv_dt in (32, 64, 128, 256, 512):
        e = errors(pulse_at_one(inv_dt)-ref)
        order = np.log2(previous/e[0]) if previous is not None else np.nan
        rows.append((1/inv_dt,*e,order,ref_change))
        previous = e[0]
    write("time",["dt","max_error","tip_error","grid_error","order","ref_change"],rows)
    assert all(3.90 < row[-2] < 4.10 for row in rows[1:])
    assert ref_change < 0.001*rows[-1][1]
    # Early-time tip of a uniform, undamped wing. No reflected signal has
    # returned to the tip by s=1. The analytical tip is the load integral.
    rows = []
    p = 0.25
    for n in (64,128,256,512,1024):
        sol = march(n, 1.0, 0.0, 1/1024, 1., p)
        x = np.minimum(np.arange(len(sol.tip))*sol.dt, p)
        exact = x/2 - p/(4*np.pi)*np.sin(2*np.pi*x/p)
        rows.append((n, max(abs(sol.tip-exact)), sol.tip[-1]))
    write("incident",["N","history_error","tip_at_one"],rows)
    assert rows[-1][1] < 1.e-5


def check_stability():
    """Check the complex RK4 argument at every mode, without time stepping."""
    rows = []
    for n, inv_dt in [(64,256), (1024,1024), (2048,2048), (4096,4096)]:
        for r in (RATIOS if n<4096 else [0.3,1.0]):
            # Eigenvalues of W^(-1/2) S W^(-1/2) in normalized units.
            k = 1 - (1-r)*(np.arange(n)+0.5)/n
            main = np.r_[k[:-1]+k[1:], 2*k[-1]]*n**2
            off = -k[1:]*n**2
            off[-1] *= np.sqrt(2)
            mu = eigvalsh_tridiagonal(main, off, lapack_driver="sterf")
            assert min(mu)>0.05**2
            z = (-0.05 + 1j*np.sqrt(mu-0.05**2))/inv_dt
            amp = abs(1+z*(1+z*(0.5+z*(1/6+z/24))))
            assert max(amp)<1
            rows.append((n,r,1/inv_dt,min(mu),max(mu),max(abs(z.imag)),max(amp)))
    write("stability",["N","r","dt","min_mu","max_mu","max_imag","max_amp"], rows)


if __name__ == "__main__":
    convergence()
    check_stability()
    print("All verification checks passed.")
