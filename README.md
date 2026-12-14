# AE 370 Group Project 2

## Transient torsion of a cantilever wing

This directory reproduces the tables and four figures in the revised report.
It contains an independent Python reconstruction of the model described in the
group's PDF. ChatGPT assisted with the implementation, verification, analysis,
and plotting. The student team should compare it with its own implementation
before using the reported values in a submission.

The solver uses midpoint torque differences, a tip interval of half the usual
length, and four explicit Runge–Kutta stages. The root is fixed. No package
implements the spatial discretization or integrates the IVP. The only SciPy
operation computes eigenvalues of a symmetric tridiagonal matrix for the
stability test.

## Running the study

Use Python 3.11 or newer. The numerical results included here were computed with
Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, and Matplotlib 3.10.8.

Run from this directory in a Python environment.

~~~bash
python -m pip install -r requirements.txt
python reproduce.py
~~~

The full run recomputes all grids and replaces the generated CSV files and
figure PDFs. Expect the sweeps to take several minutes or longer depending on
the machine. Independent cases run in up to four worker processes by default.
To change the worker count, run the following command.

~~~bash
python reproduce.py --workers 2
~~~

For a shorter check, keep the supplied sweep files and recompute verification,
competing peaks, numerical summaries, and figures.

~~~bash
python reproduce.py --reuse-sweep
~~~

To regenerate the report plots from the existing CSV files without running the
solver, use the following command. Copy the resulting figures directory into
the Overleaf project to replace the four plots.

~~~bash
python plot_sweep.py
~~~

## Organization

| File | Purpose |
| --- | --- |
| wing_solver.py | Implements the conservative spatial operator, RK4 stages, load, verification sources, peak estimates and static reference. |
| verify.py | Checks the exact mode, manufactured solution, incident pulse, temporal refinement and RK4 amplification factors. |
| run_sweep.py | Runs the 15 by 21 study, resolution controls, and extra corner checks. |
| peaks.py | Compares the early and late maxima at rigidity ratio 0.30 for two pulse durations. |
| summarize.py | Computes maximum differences, locates changed cases and checks the reported counts. |
| plot_sweep.py | Writes the four PDF figures, with one cell per parameter pair in each map. |
| reproduce.py | Runs the scripts in sequence. |

## Data and notation

The independent variables are position divided by span, and time divided by
the uniform wing's undamped transit time. Twist is divided by the static twist
of the uniform wing at the peak applied torque. The damping parameter is 0.10
in the sweep. The normalized pulse has unit peak and a squared-sine profile.
Its endpoint lies on a time level in every run.

Each map contains 315 rows. The columns are r (tip-to-root rigidity ratio),
duration (pulse length in transit times), N (interval count), dt (normalized
step), end (normalized final time), peak (largest absolute normalized twist),
t_peak (earliest time of that peak), lag (t_peak minus duration), and D
(peak divided by the static twist of the same wing).

| File under data/ | Grid or check |
| --- | --- |
| fine.csv | Main results, N = 2048, dt = 1/2048, end = 10 |
| half_dt.csv | Spatial comparison, N = 1024 at the same step as fine.csv |
| fine_half.csv | Time comparison, N = 2048, dt = 1/4096 |
| fine_long.csv | Observation through time 20 on the main grid |
| draft.csv | Original resolution, N = 64 and dt = 1/256 |
| base.csv, long_window.csv | Additional checks at N = 1024, dt = 1/1024, through 10 and 20 |
| corners.csv | Four corner sequences and the extra N = 4096 run at r = 0.35, duration = 0.25 |
| space.csv, time.csv | Convergence errors and observed orders. The first order in each sequence is undefined. |
| stability.csv, incident.csv | Modal checks and incident-wave errors |
| competing.csv, history_*.csv | Refined peaks and histories sampled every eighth step for plotting only |
| refinement.csv, switches.csv | Differences between runs and the five cases that changed the sign of the lag |

The two maxima used for each comparison are located from the full time series.
The peak routine tests a local quadratic through each sampled maximum of the
absolute tip twist and its two neighbors. It compares the vertex heights and
both endpoints in chronological order.

## Expected checks

The fine sweep gives 253 peaks during the pulse and 62 after it. In 143 cases
the absolute peak exceeds the static twist for the same wing. The greatest
normalized twist is about 2.280 at r = 0.30 and duration = 4. The greatest
dynamic amplification is about 1.448 for the uniform wing at duration = 4.
The largest peak difference between the two finest full spatial grids at a
common time step is about 0.0744 percent. These refinement differences
do not bound the continuum error.
