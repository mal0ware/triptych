# Delta and vega by three Monte Carlo estimators

European put, strike 40, rate 6%, volatility 20%, one year. 2,000,000 payoffs per
estimate, no antithetic paths, common random numbers across bumps. Variance is per
payoff. Repeat RMSE is over 400 independent estimates of 10,000 payoffs each,
against the Black-Scholes value.

| Spot | Greek | Method | Bump | Exact | Estimate | Error, in SE | Variance per payoff | Repeat RMSE |
|---|---|---|---|---|---|---|---|---|
| 36 | delta | finite difference | 1.0% | -0.550452 | -0.551054 | -2.0 | 0.1801 | 0.004249 |
| 36 | delta | finite difference | 0.1% | -0.550452 | -0.551006 | -1.8 | 0.1863 | 0.004326 |
| 36 | delta | pathwise |  | -0.550452 | -0.550978 | -1.7 | 0.187 | 0.004337 |
| 36 | delta | likelihood ratio |  | -0.550452 | -0.549957 | +0.7 | 1.145 | 0.01026 |
| 36 | vega | finite difference | 1.0% | 14.246923 | 14.253011 | +0.5 | 281.9 | 0.1611 |
| 36 | vega | finite difference | 0.1% | 14.246923 | 14.253101 | +0.5 | 281.9 | 0.1611 |
| 36 | vega | pathwise |  | 14.246923 | 14.253110 | +0.5 | 281.9 | 0.1611 |
| 36 | vega | likelihood ratio |  | 14.246923 | 14.164450 | -1.5 | 6069 | 0.773 |
| 40 | delta | finite difference | 1.0% | -0.344578 | -0.344884 | -1.1 | 0.161 | 0.004077 |
| 40 | delta | finite difference | 0.1% | -0.344578 | -0.344803 | -0.8 | 0.1661 | 0.004145 |
| 40 | delta | pathwise |  | -0.344578 | -0.344784 | -0.7 | 0.1667 | 0.004149 |
| 40 | delta | likelihood ratio |  | -0.344578 | -0.345072 | -0.9 | 0.6143 | 0.008322 |
| 40 | vega | finite difference | 1.0% | 14.730806 | 14.743151 | +0.9 | 369.1 | 0.1941 |
| 40 | vega | finite difference | 0.1% | 14.730806 | 14.743093 | +0.9 | 369.2 | 0.1942 |
| 40 | vega | pathwise |  | 14.730806 | 14.742948 | +0.9 | 369.3 | 0.1942 |
| 40 | vega | likelihood ratio |  | 14.730806 | 14.758829 | +0.6 | 4288 | 0.7138 |
| 44 | delta | finite difference | 1.0% | -0.190365 | -0.190558 | -0.8 | 0.1066 | 0.003077 |
| 44 | delta | finite difference | 0.1% | -0.190365 | -0.190426 | -0.3 | 0.11 | 0.003155 |
| 44 | delta | pathwise |  | -0.190365 | -0.190414 | -0.2 | 0.1103 | 0.00316 |
| 44 | delta | likelihood ratio |  | -0.190365 | -0.190830 | -1.2 | 0.3101 | 0.00533 |
| 44 | vega | finite difference | 1.0% | 11.954172 | 11.964382 | +0.7 | 456.4 | 0.2049 |
| 44 | vega | finite difference | 0.1% | 11.954172 | 11.964444 | +0.7 | 457.3 | 0.2052 |
| 44 | vega | pathwise |  | 11.954172 | 11.964245 | +0.7 | 457.4 | 0.2052 |
| 44 | vega | likelihood ratio |  | 11.954172 | 11.994761 | +1.1 | 2954 | 0.5238 |
