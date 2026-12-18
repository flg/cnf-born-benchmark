# Conditional flow benchmark on analytic Drell–Yan

This benchmark trains a cubic-spline conditional normalizing flow on a two-dimensional partonic Born-level neutral-current density. The inputs are dilepton invariant mass squared and the scattering angle cosine. The window is 80–100 GeV in invariant mass. The density has a closed-form reference integral.

From the extracted directory in a Python environment with PyTorch installed, run

```bash
PYTHONPATH="$PWD" python experiments/benchmark_analytic_drell_yan.py \
  --cnf-only --steps 100 --batch 512 --replicas 10 --points 4096 --seed 9073 \
  > run.json
```

The CPU benchmark uses two PyTorch threads and trains from scratch. Its training budget is 51,200 target samples. The audit uses 40,960 fresh samples. The code trains on the smooth photon and Z terms and uses importance sampling for the signed interference residual. The output reports wall time for training and audit, the direct and residual estimators' standard errors, and the error against the analytic reference. Record CPU model and PyTorch version alongside the timings. See reference.json for one example run.

The archive contains all benchmark code. No event generator, PDF grid, or checkpoint is needed.
