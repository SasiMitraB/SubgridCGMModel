"""
ML-ILES for the 2D KH + radiative cooling problem (codebase_notes/ml_iles_2d_plan.md):
a coarse 16x32 finite-volume scheme (PLM/learned-PLM + HLLC + RK2, AthenaJAX kernels) with an
algebraic k_sg split and a learned cooling rate, trained with the solver in the loop on the
coarse-grained dumps of kh2d_512x1024.

  coarse.py   coarse mesh / constants and the coarse-grained dumps (windows, split)
  subgrid.py  the pretrained k_sg and cooling networks (models/model_2d) in float64
  recon.py    learned PLM: convex weights over TVD slope limiters
  solver.py   the differentiable coarse solver and the masked rollout to dump times
  loss.py     rollout loss and the a priori anchor losses
  train.py    phase 1 (reconstruction) and phase 2 (joint, anchored) training
"""
import athenajax  # noqa: F401  (enables float64)
