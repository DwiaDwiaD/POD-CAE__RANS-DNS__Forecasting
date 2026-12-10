SQUARE-DUCT RANS -> DNS CAE: EXPANDED FIELD MAPPING

Scripts
-------
duct_cae_5conv_rans_baseline_all_mappable.py
duct_cae_5conv_residual_um_all_mappable.py
duct_cae_5conv_residual_um_multiscale_all_mappable.py

What changed
------------
All three scripts use the same 17 RANS input channels:
  Ux, Uy, Uz, k, epsilon, phit, f, Cy, Cz, wallDistance,
  dUx_dy, dUx_dz, dUy_dy, dUy_dz, dUz_dy, dUz_dz, Re_b

All three still predict the same nine DNS fields:
  um, vm, wm, uu, uv, uw, vv, vw, ww

Direct/derived RANS comparisons are made only where a valid mapping exists:
  DNS um <- RANS Ux
  DNS vm <- RANS Uy
  DNS wm <- RANS Uz
  DNS vv <- RANS k * phit

The other five stress components (uu, uv, uw, vw, ww) have no direct
per-component RANS field in the supplied field schema. The field named R is
the mean rotation-rate tensor, not the Reynolds-stress tensor. Do not map the
stress components to R or Rhat.

Extra TKE diagnostic
--------------------
The scripts also compare RANS k against DNS/CAE-derived TKE:
  k = 0.5 * (uu + vv + ww)
This is evaluated and plotted separately; it is not added as a tenth neural
network output because it is algebraically determined by the three diagonal
Reynolds stresses.

Residual variants
-----------------
Both residual scripts retain residual learning for um only:
  DNS um = RANS Ux + network correction
The vm/wm RANS fields are included as inputs and baselines for comparison, but
are not used as residual skips because the paper reports poor convergence of
these secondary RANS velocity components for the square-duct cases. The vv
baseline is also included in comparisons, but vv remains a direct network
output in these experiments.

The multiscale variant applies its extra multiscale and gradient losses to um
only. The baseline, residual, and residual-multiscale variants otherwise retain
their separate training objectives.

Output directories
------------------
Baseline: duct_cae_5conv_all_mappable_baselines_run/
Residual: duct_cae_5conv_residual_um_all_mappable_run/
Residual + multiscale:
         duct_cae_5conv_residual_um_multiscale_all_mappable_run/

Run from the dataset project directory using:
  python duct_cae_5conv_rans_baseline_all_mappable.py
  python duct_cae_5conv_residual_um_all_mappable.py
  python duct_cae_5conv_residual_um_multiscale_all_mappable.py

Requirements remain numpy, torch, and matplotlib (matplotlib is optional for
plots). Place the scripts beside the kepsilonphitf/ and labels/ directories,
or edit ROOT at the top of each script.
