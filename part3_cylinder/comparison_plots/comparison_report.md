# Cylinder ROM comparison — held-out run A0p25_1

Metric: fluctuation relative L2 [%] = 100 × ||prediction − truth||₂ / ||truth − training-mean-field||₂.

| Method | Forecast | Vx error [%] | Vy error [%] |
|---|---|---:|---:|
| CAE + LSTM | One-step | 4.923 | 3.608 |
| CAE + LSTM | 49-s autonomous | 19.181 | 17.360 |
| CAE + LSTM | 20 x 10-s windows | 22.702 | 21.755 |
| POD-32 + LSTM | One-step | 12.963 | 8.653 |
| POD-32 + LSTM | 49-s autonomous | 45.951 | 44.777 |
| POD-32 + LSTM | 20 x 10-s windows | 37.718 | 36.256 |
| CAE + Linear | One-step | 4.593 | 3.219 |
| CAE + Linear | 49-s autonomous | 59.005 | 49.330 |
| CAE + Linear | 20 x 10-s windows | 61.478 | 53.326 |
