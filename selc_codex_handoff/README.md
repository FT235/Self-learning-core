# SELC Step 3.2

The Step 3.1 foundation, causal module and 41 original tests are byte-for-byte unchanged.
Step 3.2 adds testbeds, a grammar-guided discoverer, causal meta-policy, 33 integration
cases and a deterministic equal-cap pilot. Python 3.13.5 was used for the recorded runs.

```sh
python -m pip install -r requirements.txt
pytest -v tests/test_foundation.py tests/test_step3_2.py
python run_pilot_benchmark.py
```

## Contracts

- Dimensionless ODEs: reference observations use SciPy solve_ivp; candidates use
  fixed-step RK4 on two independent initial conditions per split. Reference generation
  is charged. A successful candidate must pass selection and independent final trajectory
  verification, not recover the exact generating equation.
- Black-box rules: a coordinate-shared symbolic update uses normalized finite differences,
  previous step and improvement. Each probe and objective call is charged. Success means
  reaching a declared observed-probe-relative target within tolerance, not certified global
  optimization. Fit, selection and final verification use disjoint random initial conditions.
- Grammar: dimensionless +, *, /, terminals, and bounded dyadic constants. Per-tree caps:
  15 nodes and depth 5. Division requires exact interval certification. Original expressions
  are evaluated directly rather than executing potentially unsafe simplifications. Invalid
  attempts are charged; there is no protected division, hidden clipping or equation cache.
- Search: five action types with state-specific legality masks. Coefficients are fitted by
  bounded grid perturbation with a separate charge per additional trial. Population retains
  non-dominated candidates (error, prefix code bits, execution work); ODE MDL ranks the
  bounded Pareto archive and breaks best-error ties. Optimization uses Pareto selection.
- Work: N_attempt + N_f + N_ODE + N_AST. N_AST counts scalar node visits in numerical
  evaluation, including attempted visits that fail; N_ODE counts each reference or candidate
  RHS call per trajectory. Counter charges precede execution. Structural manipulation,
  exact interval certification, Python overhead, and statistical calculations are not included
  in this proxy; wall time is reported for the entire pilot. Paired branches reserve their
  entire work allowance, including unused capacity, for conservative training accounting.
  Capped discovery costs include final verification and assign the full caps to failures.
- Causal meta-policy: prospective paired interventions with cloned search state, frozen
  continuation policy and independent mechanism-keyed RNG. One audit per training task.
  Task-level bounded CIs, practical cross-environment equivalence, signed robust probability
  shift bound, exploration floor, and fresh paired full-policy validation are required before
  a proposal can commit. Unsupported context bins retain the uniform fallback. No equation
  or prior population is saved across tasks. No policy updates during the final benchmark.

## Pilot limits

- The pilot tests three methods with identical per-task caps and paired task/seed manifests;
  training expenditure differs (reported), not artificially padded. Random and fixed GP
  are fixed by definition. There are 8 training tasks, 8 reserved validation tasks and 12
  final instances from familiar families. Validation is skipped for all when no proposal
  qualifies. No held-out-family OOD claim. Final verification is isolated by code path, not
  process/OS-level access control; task generators are available in the same process.
- No accepted real policy update occurred. SELC reverted to GP. Zero observed harm under
  fallback does not show invariant transfer. The positive commit path is tested with a
  synthetic known-outcome fixture, not established by the pilot.
- The integrated transfer gate tests causal-effect equivalence; full ICP on continuous GP
  states, exact independent marginal-contribution ablations, solver refinement across all
  systems, Sobol baseline, broader dimensionality, and statistical calibration remain
  future research work. No universal scale-invariance claim for nonrepresentable floats,
  no global convergence or exact equation-recovery certification.
- Raw logs in logs/ are from the executed sandbox runs; elapsed time may vary on other systems.

## Step 3.4
See STEP3_4.md for changes, limitations and results. Run `pytest -q` and `python run_step3_4_benchmark.py`. The matched old-engine diagnostic requires the original Step 3.3 ZIP as argument. All previous logs retained.

## Step 3.5
See `STEP3_5.md` for the changed IC design, penalized MDL, empirical Bernstein estimator, focused causal experiment, results and limitations. Run `pytest -q` and `python run_step3_5_benchmark.py`. Historical scripts/logs are retained; earlier scripts use the current engine if rerun. The optional matched diagnostic takes the Step 3.4 ZIP as an argument.
