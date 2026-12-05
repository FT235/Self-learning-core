# Step 3.8 — Terminal reward validity and family-conditional prior arbitration

Diagnostic only. No policy update, causal authorization or independent validation was attempted. Regression fixtures still exercise the original safety gates. All 43 archived Step 3.7 files are byte-identical, including all previous tests and all five selc modules. The only additions are the diagnostic runner, 19 collected tests, integrity hashes, this document and raw logs.

## Protocol

16 fresh tasks (four per family), manifest seed 38003, five fixed profiles, 80 full runs and 80 separate short runs. Matched task and search seeds across profiles, original search engine and budgets 100000 work / 96 attempts, final reserve 6000. Failure receives full capped cost. Short rollouts use the exact Step 3.7 top-three threshold-normalized quality, empty state, 8 attempts (including fitting), 9000 work and no early success stop. Shared fit/select preparation is charged once per task for the short experiment; the deterministic P0 short result is reused for all four contrasts. Full runs use the unchanged early stop and independent final verification. This is a matched diagnostic, not a literal continuation from the short rollout. Rosenbrock is diagnostic-only, not training. No family selector or prior update is deployed.

D_short = Q3(profile) - Q3(P0). D_terminal = (capped_work(P0) - capped_work(profile))/100000. Rank ties averaged; overall Spearman over 64 contrasts (16 independent task clusters), per family 16 contrasts (4 clusters). Bootstrap resamples tasks with all four contrasts intact, stratified by family, 10000 resamples, seed 38004. Constant-vector resamples are undefined, not treated as zero; report valid replicate counts and conditional percentile intervals when possible. Cost difference = method minus reference, negative better. Exact two-sided paired sign-flip p-values for absolute sum; assumes within-pair exchangeability under null or independent symmetric differences, not a general assumption-free test. P0 comparison p-values unadjusted, descriptive. For the additional reliable-superiority diagnostic vs Uniform, require negative mean and upper percentile CI below zero, no lower observed success rate and Holm p<.05 across 15 prior/scope comparisons. This is a conservative diagnostic criterion, not a new acceptance gate. Cost rankings use success rate as secondary key; equal cost and success are ties, not evidence of superiority.

## Results

165/165 tests pass (146 original + 19 new), 3.60 seconds; benchmark 12.165 seconds; total 15.765 seconds. Gate A FAIL: rho .067330423, 95% clustered percentile CI [-.160535759,.304591232]. Logistic .660260649; Lotka -.244231699; Sphere undefined (all full runs failed); Rosenbrock .073677195. Undefined resamples: Lotka 662, Sphere 10000, Rosenbrock 3212. No universal surrogate validity shown. Bootstrap intervals for tiny samples and censored costs are diagnostic only.

P2 6/16, mean capped work 68851.875; Sobol 5/16, 69975.3125; P0 5/16, 71958.625; Uniform 4/16, 75519.25; P1 4/16, 75824.9375. P2 best on Logistic and Lotka; Sobol best on Rosenbrock; Sphere five-way tie. Distinct best profiles across the five methods: yes descriptively. Distinct unique winners restricted to structural priors P0-P2: no. No structural prior reliably beats Uniform under the stated diagnostic (P2 overall paired exact p=.125, Holm p=1). No policy selection justified. Short actual work 196120 plus 1564 preparation; reserved branch caps 720000; full actual work 1447572. These are diagnostic expenses, not adaptive training costs. Work proxy excludes some overhead as in previous steps. No break-even claim.

## Recommendation

Redesign and test reward against terminal discovery efficiency before any further meta-learning. Compare full-budget paired cost or a prospectively defined multi-fidelity estimate, account for censored failures, and test on fresh tasks with stronger optimization coverage. Preserve Uniform and P0 as fixed baselines; P2 and Sobol remain candidates. Do not fit a family-label lookup or feature classifier yet. No statistical safeguards altered.

## Reproduce

`pytest -q`

`OPENBLAS_NUM_THREADS=1 python run_step3_8_benchmark.py`

The raw benchmark log includes every task, seed, short quality, counter, result, contrast, bootstrap interval and exact p-value. The historical archive SHA-256 manifest is `step3_7_hashes.json` and is checked by the regression suite. Python 3.13.5, package versions in requirements.txt.
