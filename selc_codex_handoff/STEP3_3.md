# SELC Step 3.3 — scaled sandbox benchmark

Original Step 3.2 files are preserved byte-for-byte. New benchmark uses 48 training tasks (12 per family), 16 reserved validation tasks, 16 held-out test tasks with new seed ranges. Training caps: 80,000 work / 48 attempts; validation and test caps: 100,000 work / 96 attempts; each causal branch: 5,000 work / 2 attempts. Identical stage-specific caps across methods. No source or threshold changes.

Reproduce: `pytest -q` and `python run_scaled_benchmark.py` (recorded with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 and a 40-second timeout). Logs: `logs/step3_3_pytest.txt`, `logs/step3_3_scaled.txt`.

74 tests passed (1.72 s); 48 paired audits; benchmark 24.664 s. No proposals or commits; independent policy validation was not run. No statistical transfer certification. Conservative charged overhead includes unused branch reservations; actual counter overhead is reported separately. Training caps are equal, not equal actual expenditures or equivalent hyperparameter tuning opportunities. Test instances are unseen seeds within existing families, not unseen families. A fresh statistical sample alone cannot satisfy the unchanged conservative practical-equivalence gate at this scale.
