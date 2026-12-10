# CAE run comparison

Runs compared: 3
Common test cases: DUCT_1150, DUCT_2205, DUCT_3500

Metrics are calculated in physical units. Relative L2 is pooled over all test cases and grid points.
Lower RMSE / relative L2 is better; higher R² / correlation is better. Bias is prediction minus DNS.
Validation losses are deliberately not ranked because the multiscale run uses a different composite objective.

## Run configurations

| Run | Prediction mode | Loss | Selected epoch | Device | Metric source |
|---|---|---|---:|---|---|
| Baseline CAE | direct | field MSE | 188 | cuda | NPZ: duct_test_predictions_physical.npz |
| Residual um | residual_um | normalized full-field MSE | 151 | cuda | NPZ: duct_test_predictions_physical.npz |
| Residual um + multiscale | residual_um | {'base': 'normalized full-field MSE', 'um_multiscale_sigmas_cells': [1.0, 2.0, 4.0], 'um_multiscale_weight': 0.5, 'um_gradient_matching_weight': 0.1} | 164 | cuda | NPZ: duct_test_predictions_physical.npz |

## Pooled CAE metrics

| Quantity | Baseline CAE | Residual um | Residual um + multiscale |
|---|---:|---:|---:|
| um | 19.127% | 8.599% | 7.984% |
| vm | 41.387% | 35.071% | 34.116% |
| wm | 41.798% | 34.893% | 36.617% |
| uu | 19.381% | 15.746% | 16.295% |
| uv | 24.541% | 23.893% | 22.828% |
| uw | 17.821% | 17.898% | 17.620% |
| vv | 14.120% | 13.693% | 12.422% |
| vw | 24.650% | 24.427% | 23.299% |
| ww | 17.340% | 13.152% | 12.773% |
| k_TKE | 17.902% | 13.785% | 13.844% |

## Direct RANS comparison

Positive improvement means the CAE has lower relative-L2 error than RANS.

| Run | Quantity | RANS RelL2 | CAE RelL2 | CAE improvement vs RANS |
|---|---|---:|---:|---:|
| Baseline CAE | um | 10.141% | 19.127% | -88.601% |
| Baseline CAE | vm | 100.000% | 41.387% | 58.613% |
| Baseline CAE | wm | 100.000% | 41.798% | 58.202% |
| Baseline CAE | uu | — | 19.381% | — |
| Baseline CAE | uv | — | 24.541% | — |
| Baseline CAE | uw | — | 17.821% | — |
| Baseline CAE | vv | 46.233% | 14.120% | 69.459% |
| Baseline CAE | vw | — | 24.650% | — |
| Baseline CAE | ww | — | 17.340% | — |
| Baseline CAE | k_TKE | 41.068% | 17.902% | 56.408% |
| Residual um | um | 10.141% | 8.599% | 15.208% |
| Residual um | vm | 100.000% | 35.071% | 64.929% |
| Residual um | wm | 100.000% | 34.893% | 65.107% |
| Residual um | uu | — | 15.746% | — |
| Residual um | uv | — | 23.893% | — |
| Residual um | uw | — | 17.898% | — |
| Residual um | vv | 46.233% | 13.693% | 70.383% |
| Residual um | vw | — | 24.427% | — |
| Residual um | ww | — | 13.152% | — |
| Residual um | k_TKE | 41.068% | 13.785% | 66.433% |
| Residual um + multiscale | um | 10.141% | 7.984% | 21.271% |
| Residual um + multiscale | vm | 100.000% | 34.116% | 65.884% |
| Residual um + multiscale | wm | 100.000% | 36.617% | 63.383% |
| Residual um + multiscale | uu | — | 16.295% | — |
| Residual um + multiscale | uv | — | 22.828% | — |
| Residual um + multiscale | uw | — | 17.620% | — |
| Residual um + multiscale | vv | 46.233% | 12.422% | 73.131% |
| Residual um + multiscale | vw | — | 23.299% | — |
| Residual um + multiscale | ww | — | 12.773% | — |
| Residual um + multiscale | k_TKE | 41.068% | 13.844% | 66.291% |

## Pooled metric detail

| Run | Quantity | Method | RelL2 (%) | RMSE | R² | Corr. | Bias |
|---|---|---|---:|---:|---:|---:|---:|
| Baseline CAE | k_TKE | CAE | 17.902 | 0.000421 | 0.9012 | 0.9494 | 0.000012 |
| Baseline CAE | k_TKE | RANS | 41.068 | 0.000967 | 0.4798 | 0.8436 | 0.000596 |
| Baseline CAE | um | CAE | 19.127 | 0.076744 | 0.8538 | 0.9277 | 0.016381 |
| Baseline CAE | um | RANS | 10.141 | 0.040691 | 0.9589 | 0.9804 | -0.009643 |
| Baseline CAE | uu | CAE | 19.381 | 0.000752 | 0.8947 | 0.9459 | 0.000016 |
| Baseline CAE | uv | CAE | 24.541 | 0.000074 | 0.9398 | 0.9720 | 0.000010 |
| Baseline CAE | uw | CAE | 17.821 | 0.000054 | 0.9682 | 0.9841 | -0.000001 |
| Baseline CAE | vm | CAE | 41.387 | 0.001199 | 0.8287 | 0.9216 | -0.000155 |
| Baseline CAE | vm | RANS | 100.000 | 0.002896 | -0.0001 | 0.0524 | -0.000033 |
| Baseline CAE | vv | CAE | 14.120 | 0.000078 | 0.9625 | 0.9817 | 0.000008 |
| Baseline CAE | vv | RANS | 46.233 | 0.000256 | 0.5977 | 0.7838 | 0.000040 |
| Baseline CAE | vw | CAE | 24.650 | 0.000008 | 0.9392 | 0.9694 | -0.000000 |
| Baseline CAE | wm | CAE | 41.798 | 0.001200 | 0.8253 | 0.9230 | -0.000061 |
| Baseline CAE | wm | RANS | 100.000 | 0.002872 | -0.0000 | 0.0521 | 0.000006 |
| Baseline CAE | ww | CAE | 17.340 | 0.000096 | 0.9434 | 0.9727 | 0.000000 |
| Residual um | k_TKE | CAE | 13.785 | 0.000325 | 0.9414 | 0.9733 | 0.000102 |
| Residual um | k_TKE | RANS | 41.068 | 0.000967 | 0.4798 | 0.8436 | 0.000596 |
| Residual um | um | CAE | 8.599 | 0.034503 | 0.9704 | 0.9852 | -0.001015 |
| Residual um | um | RANS | 10.141 | 0.040691 | 0.9589 | 0.9804 | -0.009643 |
| Residual um | uu | CAE | 15.746 | 0.000611 | 0.9305 | 0.9670 | 0.000158 |
| Residual um | uv | CAE | 23.893 | 0.000072 | 0.9429 | 0.9730 | 0.000007 |
| Residual um | uw | CAE | 17.898 | 0.000054 | 0.9680 | 0.9845 | 0.000006 |
| Residual um | vm | CAE | 35.071 | 0.001016 | 0.8770 | 0.9431 | -0.000001 |
| Residual um | vm | RANS | 100.000 | 0.002896 | -0.0001 | 0.0524 | -0.000033 |
| Residual um | vv | CAE | 13.693 | 0.000076 | 0.9647 | 0.9845 | 0.000025 |
| Residual um | vv | RANS | 46.233 | 0.000256 | 0.5977 | 0.7838 | 0.000040 |
| Residual um | vw | CAE | 24.427 | 0.000008 | 0.9403 | 0.9717 | -0.000001 |
| Residual um | wm | CAE | 34.893 | 0.001002 | 0.8782 | 0.9445 | -0.000044 |
| Residual um | wm | RANS | 100.000 | 0.002872 | -0.0000 | 0.0521 | 0.000006 |
| Residual um | ww | CAE | 13.152 | 0.000073 | 0.9674 | 0.9852 | 0.000021 |
| Residual um + multiscale | k_TKE | CAE | 13.844 | 0.000326 | 0.9409 | 0.9740 | 0.000114 |
| Residual um + multiscale | k_TKE | RANS | 41.068 | 0.000967 | 0.4798 | 0.8436 | 0.000596 |
| Residual um + multiscale | um | CAE | 7.984 | 0.032036 | 0.9745 | 0.9872 | -0.000160 |
| Residual um + multiscale | um | RANS | 10.141 | 0.040691 | 0.9589 | 0.9804 | -0.009643 |
| Residual um + multiscale | uu | CAE | 16.295 | 0.000632 | 0.9255 | 0.9671 | 0.000214 |
| Residual um + multiscale | uv | CAE | 22.828 | 0.000069 | 0.9479 | 0.9760 | 0.000013 |
| Residual um + multiscale | uw | CAE | 17.620 | 0.000053 | 0.9690 | 0.9847 | -0.000001 |
| Residual um + multiscale | vm | CAE | 34.116 | 0.000988 | 0.8836 | 0.9444 | 0.000035 |
| Residual um + multiscale | vm | RANS | 100.000 | 0.002896 | -0.0001 | 0.0524 | -0.000033 |
| Residual um + multiscale | vv | CAE | 12.422 | 0.000069 | 0.9710 | 0.9859 | 0.000005 |
| Residual um + multiscale | vv | RANS | 46.233 | 0.000256 | 0.5977 | 0.7838 | 0.000040 |
| Residual um + multiscale | vw | CAE | 23.299 | 0.000008 | 0.9457 | 0.9731 | -0.000000 |
| Residual um + multiscale | wm | CAE | 36.617 | 0.001052 | 0.8659 | 0.9415 | 0.000151 |
| Residual um + multiscale | wm | RANS | 100.000 | 0.002872 | -0.0000 | 0.0521 | 0.000006 |
| Residual um + multiscale | ww | CAE | 12.773 | 0.000071 | 0.9693 | 0.9852 | 0.000009 |

## Interpretation notes

- Compare CAE rows between runs for the same quantity; their test cases and DNS target arrays were checked when NPZ archives were available.
- For quantities with a RANS row, compare each CAE result against its RANS baseline. The baseline should be identical across runs if their RANS inputs and test data are identical.
- The `k_TKE` quantity is derived as 0.5 × (uu + vv + ww) for DNS and CAE and compared with the RANS `k` field.
- This report compares scalar metrics. It does not measure spatial spectra, gradient errors, or low-pass behaviour; run the separate spatial diagnostic script for those.
- These test cases have already been used during model development. Treat this as a development comparison, not an untouched final generalisation estimate.
