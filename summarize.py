"""Checks and report statistics from the independent solver runs."""
import csv
import numpy as np
from run_sweep import DATA, DURATIONS, RATIOS


def read(name):
    return np.genfromtxt(DATA / (name + ".csv"), names=True, delimiter=",")


def row(a, r, p):
    subset = a[(a["r"] == r) & (a["duration"] == p)]
    assert len(subset) == 1
    return subset[0]


def summarize():
    fine = read("fine")
    expected = np.array([(r,p) for r in RATIOS for p in DURATIONS])
    tests = [("draft", "fine"), ("base", "half_dt"), ("base", "long_window"),
             ("half_dt", "fine"), ("fine", "fine_half"), ("fine", "fine_long")]
    outfile = DATA / "refinement.csv"
    with outfile.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["first","second","max_pct_peak","r_peak","p_peak",
                         "max_abs_time","r_time","p_time","switches"])
        for name1, name2 in tests:
            a, b = read(name1), read(name2)
            for grid in (a,b):
                assert np.array_equal(np.c_[grid["r"],grid["duration"]], expected)
                assert np.all(np.isfinite(grid["peak"])) and np.all(grid["peak"]>0)
                assert np.allclose(grid["lag"], grid["t_peak"]-grid["duration"])
            change = 100*abs(a["peak"]-b["peak"])/b["peak"]
            shift = abs(a["t_peak"]-b["t_peak"])
            i,j = np.argmax(change), np.argmax(shift)
            switch = np.sign(a["lag"])!=np.sign(b["lag"])
            writer.writerow([name1,name2,change[i],a["r"][i],a["duration"][i],
                             shift[j],a["r"][j],a["duration"][j],np.sum(switch)])
            print(f"{name1} => {name2}   max change {change[i]:.7g}%  "
                  f"max time shift {shift[j]:.7g}   sign changes {np.sum(switch)}")
            if name1 == "draft":
                assert np.count_nonzero(a["lag"]<0) == 248 and np.sum(switch) == 5
                with (DATA/"switches.csv").open("w",newline="") as sf:
                    sw=csv.writer(sf)
                    sw.writerow(["r","duration","lag_coarse","lag_fine"])
                    for k in np.flatnonzero(switch):
                        sw.writerow([a["r"][k],a["duration"][k],a["lag"][k],b["lag"][k]])
                print("Short-pulse peak overprediction at r=0.30 (%)", change[0])
            else:
                assert change[i] < 0.1 and shift[j] < 0.001 and not np.any(switch)
    z = fine["peak"].reshape(len(RATIOS),len(DURATIONS))
    assert (np.diff(z,axis=0)<0).all() and (np.diff(z,axis=1)>0).all()
    for name in ["peak","D"]:
        a=fine[np.argmax(fine[name])]
        print("Maximum",name,a[name],"at r and P",a["r"],a["duration"])
    n_before = int(np.count_nonzero(fine["lag"]<0))
    n_after = int(np.count_nonzero(fine["lag"]>0))
    n_high = int(np.count_nonzero(fine["D"]>1))
    assert (n_before,n_after,n_high) == (253,62,143)
    print("Before, after, D > 1",n_before,n_after,n_high)
    print("Before at shortest pulse",sum(fine[fine["duration"]==0.25]["lag"]<0))
    print("First sampled duration with all peaks early",
          next(p for p in DURATIONS if np.all(fine[fine["duration"]==p]["lag"]<0)))
    for r in (0.3,1.0):
        print("First sample with D > 1 at r =",r, min(fine[(fine["r"]==r)&(fine["D"]>1)]["duration"]))
    for p in (0.25,4.0):
        soft,uniform = row(fine,0.3,p),row(fine,1.0,p)
        print("r = 0.30 to r = 1 peak ratio at P =",p,soft["peak"]/uniform["peak"])
    high = read("corners")
    delta = []
    for b in high[high["N"]==4096]:
        a = row(fine,b["r"],b["duration"])
        delta.append([100*abs(a["peak"]/b["peak"]-1),abs(a["t_peak"]-b["t_peak"])])
    assert len(delta) == 5
    print("Max extra refinement change (%, time)", np.max(delta,axis=0))
    stability=read("stability")
    print("Max RK4 modulus",np.max(stability[stability["N"]==2048]["max_amp"]))
    for item in read("competing"):
        a = row(fine,0.30,item["duration"])
        assert abs(a["peak"]-max(item["before"],item["after"])) < 1.e-11
        print("P, after minus before, time separation",item["duration"],
              item["after"]-item["before"],item["t_after"]-item["t_before"])


if __name__=="__main__":
    summarize()
