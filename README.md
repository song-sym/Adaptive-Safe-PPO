# Data Center Single-Solve Scheduling Demonstration

This directory contains a standalone, runnable partial code release. **It cannot reproduce the full experiments or numerical results reported in the paper.**  
See `README.md` for installation instructions, input fields, equations, distributions, and the scope of this release.

To run on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-verified.txt
.venv\Scripts\python.exe run_demo.py
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

By default, the example performs a single optimization: it constructs an idle-server snapshot at hour 22, schedules the synthetic tasks arriving at that hour, and optimizes time steps 22 and 23 while restoring SOC to 0.70 at the end of the day.

The implemented server, cooling-system, and UPS model equations and constraints are retained. Forecasting, reserve generation, the complete learning algorithm, rolling control, and batch experiment workflows are excluded. Electricity prices, outdoor temperatures, and reserve inputs are synthetic. Equipment parameters and objective-function coefficients not disclosed in the paper are replaced with demonstration values.  
`configs/parameter_manifest.json` classifies each parameter individually and does not contain the undisclosed original values.

`reserve_energy_kwh` is an externally supplied load-side reserve energy requirement, measured in kWh. Users may replace the input file. The procedure for calculating reserve energy from demand is not provided. Inputs that make the problem infeasible trigger an error; the reserve requirement is not clipped.

The objective retains the electricity-cost and deadline-violation penalty terms and explicitly uses the discounted formulation presented in the paper. This example is not a complete reproduction of the original optimization comparison experiments. The code retains the implemented server-temperature correction rather than substituting a different manuscript expression and presenting it as the original implementation. The default cyclic SOC condition and the free-terminal-SOC condition are distinguished by `terminal_mode`.

Results are saved to `outputs/result.json`, including solver status, optimality gap, scheduling decisions, and independent constraint validation. Environment and solver versions are also recorded. Finding a feasible solution within the time limit does not establish optimality.