# The Price of Hiding Privacy Budgets in Locally Private Histograms

The study compares locally private channels when the collector does not
know a participant's privacy tier. It includes the mechanism code, two
public datasets, the synthetic generator, fixed allocations, saved
policies, individual estimates, query errors and timing measurements.

## Reproduce the reported numbers

Run from the repository root. The checks use Python 3.12 and NumPy
2.5.5 on a 64-bit system. Keep assertions enabled. The first command
only needs the Python standard library.

    python3 -IB verify.py
    python3 -IB verify_inputs.py
    python3 -IB example.py
    python3 -IB verify_grid.py
    python3 -IB verify_results.py
    python3 -IB verify_policies.py
    python3 -IB replay.py

* verify.py checks the byte length and SHA-256 digest of each input.
* verify_inputs.py reconstructs all 31 value and tier arrays from data/,
  the 15 heatmap cells with paired bootstrap intervals, and warm and
  cold timing quantiles from the 150 recorded measurements.
* example.py checks the two populations and the three-symbol decoder
  in Figure 1. It runs the opening GROUP BY query in SQLite on 48,842
  Adult rows and reconstructs the paired intervals for both roll-ups
  from the saved estimates. It also checks the contribution of one
  packed report and prints the four label probabilities and break-even
  share for the 32-cell design.
* verify_grid.py checks the 612 design settings, 45 complete message
  enumerations, 16 robust mixtures, 70 small-domain comparisons and
  60 certificate rows. results/grid1, results/regret and
  results/certificate.csv contain the inputs.
* verify_results.py starts with 29,900 raw histogram vectors in
  results/study, reconstructs the simplex and multiplicative estimates,
  and recomputes 89,700 histogram losses and 301,200 workload losses.
  It also checks the policy choices in results/decision.csv.
* verify_policies.py checks 36 saved multi-tier mechanisms at three
  evaluation mixtures each. It verifies privacy, calibration, risks and
  the dual inequalities on the six numerical pools of rays. The bounds
  concern the enumerated family.
* replay.py samples the first recorded repetition for every method in
  each configuration and compares dense and packed spectral decoding.
  To replay all recorded seeds for all 31 configurations, use

      python3 -IB replay.py --repeats 0

The fixed inputs, policy parameters and seed arrays travel with each case.
The portable replay begins at these inputs and simulates the reports
again. It never reads the recorded histogram as a starting value.
The eight-method primary study and five-method sensitivity study give
different information to the comparisons. CapPi has access to the true
population share. Tier receives the individual tier. Drop omits the
tier label but exceeds the tier cap.

## Regenerate the figures

Install Matplotlib for plotting. In a fresh Python 3.12 environment the
following command installs the direct dependencies for plots and design.

    python3 -m pip install -r requirements.txt
    python3 -IB src/plot_experiments.py
    python3 -IB src/plot_information.py

The first plotting program draws the two design figures from the grid
and regret tables and the three experiment figures from the per-case
summaries and recorded measurements. The second recomputes classification
and mutual information from the joint probabilities in results/examples.
Both write single-column vector PDFs under figures/. The two design
plots stack their panels vertically. The probability diagram in Figure 1
is drawn directly in LaTeX. Fonts may differ across platforms.

## Additional numerical experiments

The design and timing programs require NumPy, SciPy and Clarabel.
The multi-process and timing programs use Linux. Use an isolated
working copy with a fresh rerun directory. The scaling study measures
new timings and can use more memory than the statistical readers.
Start with the following checks.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python3 -IB tests/spectral_check.py
    python3 -B src/generate_inference.py
    python3 -B src/design_multitier.py --smoke
    python3 -B src/measure_scaling.py --smoke

For the conic grid and full-cone comparisons, use unused output
directories and run these commands in order.

    mkdir -p rerun/certificates
    python3 -B src/grid.py rerun/grid
    python3 -B src/certificate.py rerun/certificates
    python3 -B src/robust.py rerun/regret

The statistical readers work offline. A fresh optimizer run may select
different weights among numerically equivalent solutions. Timing and
memory figures refer to the recorded hardware and operations. The
implementations use seeded random numbers for simulation. Data citations,
licenses and transformations are documented in data/README.md.
