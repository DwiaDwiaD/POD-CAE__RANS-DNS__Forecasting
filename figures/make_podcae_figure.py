"""POD vs CAE test errors from the team's runs (part1_pod_vs_cae/results/)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "part1_pod_vs_cae" / "results"
syn = np.genfromtxt(RES / "test_X_test/test_X_test_dimension_matched_comparison.csv", delimiter=",", names=True)
ch = np.genfromtxt(RES / "simulation_mini_001/simulation_mini_001_dimension_matched_comparison.csv", delimiter=",", names=True)
POD_99_CHANNEL = 8.123679  # % test error with 3908 POD modes (99 % training energy), from simulation_mini.log

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
ax = axes[0]
ax.semilogy(syn["reduced_dimension"], 100 * syn["pod_outer_test_relative_error"], "o-", color="grey", label="POD (test)")
m = np.isfinite(syn["cae_outer_test_relative_error_selected_dimension_only"])
ax.semilogy(syn["reduced_dimension"][m], 100 * syn["cae_outer_test_relative_error_selected_dimension_only"][m],
            "*", ms=15, color="tab:blue", label="CAE (test)")
ax.set_xlabel("modes / latent dimension")
ax.set_ylabel("test relative L2 error [%]")
ax.set_title("Synthetic moving blob")
ax.legend(frameon=False)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.plot(ch["reduced_dimension"], 100 * ch["pod_outer_test_relative_error"], "o-", color="grey", label="POD (test)")
mc = np.isfinite(ch["cae_outer_test_relative_error_selected_dimension_only"])
ax.plot(ch["reduced_dimension"][mc], 100 * ch["cae_outer_test_relative_error_selected_dimension_only"][mc],
        "*", ms=15, color="tab:blue", label="CAE (test, selected)")
ax.axhline(POD_99_CHANNEL, color="grey", ls="--", lw=1, label="POD, 3908 modes (99 % energy)")
ax.set_ylim(0, 30)
ax.set_xlabel("modes / latent dimension")
ax.set_ylabel("test relative L2 error [%]")
ax.set_title("Turbulent channel flow (test: W+ = 0)")
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.grid(alpha=0.3)
fig.tight_layout()
out = HERE / "final_figures" / "podcae_results.png"
fig.savefig(out, dpi=200)
print("saved", out)
print("synthetic: POD 9 modes %.2f %%, CAE %.2f %%" % (100 * syn["pod_outer_test_relative_error"][8],
                                                     100 * syn["cae_outer_test_relative_error_selected_dimension_only"][m][0]))
print("channel  : POD 400 %.2f %%, CAE 400 %.2f %%" % (100 * ch["pod_outer_test_relative_error"][3],
                                                     100 * ch["cae_outer_test_relative_error_selected_dimension_only"][mc][0]))
