"""Local extrema that explain a change in the time of the global peak."""
import numpy as np
from wing_solver import march, peak
from verify import write

def compare():
    rows = []
    for p in [1.9375, 2.125]:
        z = march(2048, 0.3, 0.1, 1/2048, 10, p)
        times = np.arange(len(z.tip))*z.dt
        k = round(p/z.dt)
        before, t_b = peak(z.tip[:k+1], z.dt)
        after, t_a = peak(z.tip[k:], z.dt)
        rows.append([p,before,t_b,after,t_a+p])
        print(rows[-1])
        # Store only the portion of the signed history used in the figure.
        selection = np.arange(0, 5*2048+1, 8)
        write("history_"+str(k),["s","u"],zip(times[selection],z.tip[selection]))
    write("competing",["duration","before","t_before","after","t_after"],rows)

if __name__ == "__main__":
    compare()
