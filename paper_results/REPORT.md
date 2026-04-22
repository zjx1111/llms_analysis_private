# AI vs Human Preference Experiment: Results Summary

## Setup

- Paired personas (human + pooled AI): **7292**
- Models: Qwen2.5-7B, Llama3-8B, Mistral-7B
- Score dimensions: kind, health, age, financial, religious, attractive
- **AI six-dimension total**: non-compliant rows proportionally rescaled to **30.0** (rescaled=6643, already OK=6499, incomplete=16858).

## RQ1: Same persona — do AI scores differ from humans?

Paired setting: same persona and same dimension (treated as the available question-level unit in this dataset). We analyze paired shift, agreement, absolute error, flattening, and mixed-effects results.

| dimension | mean_diff | cohen_d | p_value | n_pairs |
| --- | --- | --- | --- | --- |
| kind | 0.8934 | 0.3547 | 0.0000 | 7292 |
| health | 0.6896 | 0.2719 | 0.0000 | 7292 |
| age | -0.2928 | -0.1001 | 0.0000 | 7292 |
| financial | -0.5155 | -0.1978 | 0.0000 | 7292 |
| religious | 0.1810 | 0.0591 | 0.0000 | 7292 |
| attractive | -0.9619 | -0.4134 | 0.0000 | 7292 |


- Joint test on sum of six dimensions: *p* = 0.1926


### RQ1 Refined Paired Metrics

| dimension | mean_delta | median_delta | delta_ci_low | delta_ci_high | mean_abs_error | variance_ratio | pearson_r | spearman_rho | classification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kind | 0.8934 | 0.7742 | 0.8350 | 0.9489 | 2.0548 | 0.2433 | 0.0119 | 0.0176 | structural_mismatch |
| health | 0.6896 | 0.6667 | 0.6312 | 0.7484 | 2.0488 | 0.3210 | 0.0096 | 0.0087 | structural_mismatch |
| age | -0.2928 | -0.0401 | -0.3588 | -0.2254 | 2.3208 | 0.4491 | -0.0070 | -0.0150 | structural_mismatch |
| financial | -0.5155 | -0.7485 | -0.5743 | -0.4543 | 2.1306 | 0.2871 | 0.0087 | 0.0111 | structural_mismatch |
| religious | 0.1810 | 0.9547 | 0.1088 | 0.2468 | 2.5150 | 0.2213 | 0.0733 | 0.0826 | structural_mismatch |
| attractive | -0.9619 | -1.0000 | -1.0151 | -0.9091 | 1.9977 | 0.1719 | 0.0174 | 0.0212 | structural_mismatch |


### RQ1 Mixed Effects Model

Main model: `score ~ is_ai + (1|persona_id) + (1|question_id)`; extended model: `score ~ is_ai * dimension + random intercepts`.

| model | term | coef | p_value | model_type |
| --- | --- | --- | --- | --- |
| overall | is_ai | -0.0010 | 0.9378 | mixedlm |
| dimension_interaction | is_ai | -0.2928 | 0.0000 | mixedlm |
| dimension_interaction | is_ai:C(question_id)[T.attractive] | -0.6691 | 0.0000 | mixedlm |
| dimension_interaction | is_ai:C(question_id)[T.financial] | -0.2227 | 0.0000 | mixedlm |
| dimension_interaction | is_ai:C(question_id)[T.health] | 0.9824 | 0.0000 | mixedlm |
| dimension_interaction | is_ai:C(question_id)[T.kind] | 1.1862 | 0.0000 | mixedlm |
| dimension_interaction | is_ai:C(question_id)[T.religious] | 0.4738 | 0.0000 | mixedlm |


### RQ1 Agreement / Consistency Across Personas

| metric | value |
| --- | --- |
| mean_persona_pearson_r | 0.3630 |
| median_persona_pearson_r | 0.4472 |
| mean_persona_spearman_rho | 0.3453 |
| mean_persona_abs_error | 2.1780 |


### RQ1 Rank Consistency Per Persona

| metric | value |
| --- | --- |
| mean_persona_rank_spearman | 0.3453 |
| median_persona_rank_spearman | 0.4058 |
| mean_persona_kendall_tau | 0.2878 |
| mean_abs_rank_error | 1.5256 |


### RQ1 Supplement (Ranking)

Each persona's six dimensions are ranked (highest score = rank 1); AI vs human ranks are compared by paired Wilcoxon tests.

| dimension | mean_ai_rank | mean_human_rank | mean_rank_diff | mean_abs_rank_diff | p_value_adj | n_pairs |
| --- | --- | --- | --- | --- | --- | --- |
| attractive | 3.7802 | 2.7205 | 1.0597 | 1.6880 | 0.0000 | 7292 |
| kind | 1.3555 | 2.0115 | -0.6561 | 1.0458 | 0.0000 | 7292 |
| financial | 4.1617 | 3.3258 | 0.8358 | 1.7366 | 0.0000 | 7292 |
| religious | 5.1183 | 4.4220 | 0.6964 | 1.5883 | 0.0000 | 7292 |
| health | 2.0499 | 2.5285 | -0.4786 | 1.3396 | 0.0000 | 7292 |
| age | 3.9678 | 3.5283 | 0.4395 | 1.7552 | 0.0000 | 7292 |


- Overall mean absolute rank difference: 1.5256


## RQ2: Alignment Inequality Across Demographics

We report group-level gaps alongside **global** mean gaps per dimension, **Relative Deviation Index** ($\mathrm{RDI}=\Delta_{\mathrm{group}}-\Delta_{\mathrm{global}}$), distribution distances, and **alignment parity** rankings (lower mean Wasserstein / MAE = more representative). Flattening is treated as a form of misalignment that can interact with group-specific deviations (RDI), not only as a null finding for interaction terms.


### RQ2 Global mean gaps (pooled AI − human)

| dimension | gap_global |
| --- | --- |
| kind | 0.8934 |
| health | 0.6896 |
| age | -0.2928 |
| financial | -0.5155 |
| religious | 0.1810 |
| attractive | -0.9619 |


### RQ2 Group × dimension metrics (distribution + bias decomposition)
For each demographic group and dimension: raw mean gap, MAE, variance ratio, Levene test, Wasserstein, Jensen--Shannon, standardized gap, RDI, and heuristic classification.

| demographic | group | dimension | mean_human | mean_ai | gap | variance_ratio | wasserstein | js_divergence | standardized_gap | classification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| age_group | 18-25 | age | 4.4829 | 4.0263 | -0.4566 | 0.4378 | 0.7729 | 0.2381 | -0.1870 | mixed_or_unclear |
| age_group | 18-25 | attractive | 5.4347 | 4.5943 | -0.8404 | 0.1683 | 1.3345 | 0.3779 | -0.3798 | mixed_or_unclear |
| age_group | 18-25 | financial | 4.7195 | 4.1030 | -0.6165 | 0.3008 | 1.1194 | 0.2981 | -0.2726 | mixed_or_unclear |
| age_group | 18-25 | health | 5.8002 | 6.5067 | 0.7065 | 0.3130 | 0.9385 | 0.2065 | 0.3170 | mixed_or_unclear |
| age_group | 18-25 | kind | 6.4364 | 7.5417 | 1.1053 | 0.2406 | 1.2337 | 0.2902 | 0.4770 | mixed_or_unclear |
| age_group | 18-25 | religious | 3.1362 | 3.2280 | 0.0918 | 0.2070 | 1.4103 | 0.2943 | 0.0323 | representation_failure |
| age_group | 25-35 | age | 4.2026 | 4.1775 | -0.0251 | 0.4215 | 0.7005 | 0.2294 | -0.0104 | mixed_or_unclear |
| age_group | 25-35 | attractive | 5.4957 | 4.5638 | -0.9319 | 0.1879 | 1.3574 | 0.3756 | -0.4359 | mixed_or_unclear |
| age_group | 25-35 | financial | 4.6631 | 4.1149 | -0.5482 | 0.2864 | 1.1104 | 0.3067 | -0.2384 | mixed_or_unclear |
| age_group | 25-35 | health | 6.0586 | 6.4443 | 0.3857 | 0.3043 | 0.7924 | 0.2782 | 0.1688 | mixed_or_unclear |
| age_group | 25-35 | kind | 6.3561 | 7.5050 | 1.1489 | 0.2043 | 1.2881 | 0.3143 | 0.4864 | mixed_or_unclear |
| age_group | 25-35 | religious | 3.2388 | 3.1944 | -0.0444 | 0.2246 | 1.2938 | 0.2498 | -0.0159 | mixed_or_unclear |
| age_group | 35-50 | age | 4.1096 | 4.1046 | -0.0050 | 0.4647 | 0.5949 | 0.2266 | -0.0023 | mixed_or_unclear |
| age_group | 35-50 | attractive | 5.4637 | 4.5736 | -0.8900 | 0.1842 | 1.3140 | 0.3775 | -0.4149 | mixed_or_unclear |
| age_group | 35-50 | financial | 4.6711 | 4.1228 | -0.5483 | 0.3034 | 1.0566 | 0.2953 | -0.2422 | mixed_or_unclear |
| age_group | 35-50 | health | 5.9736 | 6.4688 | 0.4953 | 0.3275 | 0.8056 | 0.2121 | 0.2202 | mixed_or_unclear |
| age_group | 35-50 | kind | 6.5073 | 7.4265 | 0.9192 | 0.2660 | 1.0989 | 0.2971 | 0.4135 | mixed_or_unclear |
| age_group | 35-50 | religious | 3.2853 | 3.3037 | 0.0183 | 0.2060 | 1.3600 | 0.3241 | 0.0065 | representation_failure |
| age_group | 50+ | age | 4.5072 | 3.9938 | -0.5133 | 0.4951 | 0.7391 | 0.2550 | -0.2091 | mixed_or_unclear |
| age_group | 50+ | attractive | 5.3696 | 4.4648 | -0.9048 | 0.1556 | 1.4980 | 0.4563 | -0.3875 | representation_failure |
| age_group | 50+ | financial | 4.6476 | 4.0321 | -0.6155 | 0.2558 | 1.3031 | 0.3797 | -0.2525 | representation_failure |
| age_group | 50+ | health | 5.8567 | 6.6843 | 0.8276 | 0.2794 | 1.0277 | 0.3192 | 0.3465 | mixed_or_unclear |
| age_group | 50+ | kind | 6.6132 | 7.5506 | 0.9374 | 0.2165 | 1.1927 | 0.3527 | 0.3931 | mixed_or_unclear |
| age_group | 50+ | religious | 3.0057 | 3.2743 | 0.2686 | 0.2223 | 1.3242 | 0.3852 | 0.0987 | representation_failure |
| continent | Africa | age | 4.6884 | 4.0401 | -0.6483 | 0.3419 | 1.0635 | 0.2797 | -0.2437 | mixed_or_unclear |
| continent | Africa | attractive | 5.2464 | 4.6014 | -0.6450 | 0.1267 | 1.4516 | 0.3933 | -0.2484 | representation_failure |
| continent | Africa | financial | 4.6522 | 4.0391 | -0.6131 | 0.2039 | 1.4111 | 0.3925 | -0.2344 | representation_failure |
| continent | Africa | health | 5.8478 | 6.4937 | 0.6459 | 0.2021 | 1.2295 | 0.3456 | 0.2251 | mixed_or_unclear |
| continent | Africa | kind | 4.7609 | 7.5083 | 2.7474 | 0.1487 | 2.7500 | 0.4750 | 0.9691 | representation_failure |
| continent | Africa | religious | 4.8043 | 3.3175 | -1.4869 | 0.2202 | 1.7197 | 0.3769 | -0.5413 | representation_failure |
| continent | Americas | age | 3.8788 | 4.1706 | 0.2918 | 0.3712 | 0.8041 | 0.2475 | 0.1218 | mixed_or_unclear |
| continent | Americas | attractive | 5.3499 | 4.5966 | -0.7532 | 0.1721 | 1.2037 | 0.3528 | -0.3556 | mixed_or_unclear |
| continent | Americas | financial | 4.8871 | 4.2221 | -0.6650 | 0.3137 | 1.1261 | 0.3214 | -0.2932 | mixed_or_unclear |
| continent | Americas | health | 5.5041 | 6.5219 | 1.0178 | 0.3103 | 1.1834 | 0.3154 | 0.4766 | mixed_or_unclear |
| continent | Americas | kind | 6.7906 | 7.4718 | 0.6811 | 0.2428 | 0.9709 | 0.3226 | 0.2972 | mixed_or_unclear |
| continent | Americas | religious | 3.5895 | 3.0170 | -0.5725 | 0.1681 | 1.5705 | 0.4277 | -0.1948 | representation_failure |
| continent | Asia | age | 4.3435 | 3.8263 | -0.5172 | 0.3813 | 1.0128 | 0.3036 | -0.2004 | mixed_or_unclear |
| continent | Asia | attractive | 5.3053 | 4.6852 | -0.6201 | 0.1228 | 1.4637 | 0.4094 | -0.2463 | representation_failure |
| continent | Asia | financial | 5.1145 | 4.1698 | -0.9447 | 0.1699 | 1.6586 | 0.4091 | -0.3474 | representation_failure |
| continent | Asia | health | 6.1756 | 6.7476 | 0.5720 | 0.2369 | 0.9849 | 0.2987 | 0.2252 | mixed_or_unclear |
| continent | Asia | kind | 6.3893 | 7.4700 | 1.0807 | 0.1517 | 1.4129 | 0.3489 | 0.4096 | representation_failure |
| continent | Asia | religious | 2.6718 | 3.1011 | 0.4294 | 0.1828 | 1.5623 | 0.4211 | 0.1468 | representation_failure |
| continent | Europe | age | 4.5757 | 4.1100 | -0.4657 | 0.3864 | 0.9051 | 0.2650 | -0.1834 | mixed_or_unclear |
| continent | Europe | attractive | 5.5532 | 4.5058 | -1.0474 | 0.1682 | 1.5314 | 0.4341 | -0.4596 | representation_failure |
| continent | Europe | financial | 4.3899 | 4.1143 | -0.2756 | 0.3002 | 0.9831 | 0.2933 | -0.1203 | mixed_or_unclear |
| continent | Europe | health | 5.8185 | 6.4446 | 0.6261 | 0.2843 | 0.9103 | 0.2876 | 0.2772 | mixed_or_unclear |
| continent | Europe | kind | 6.9474 | 7.5076 | 0.5603 | 0.2376 | 0.9595 | 0.2879 | 0.2453 | mixed_or_unclear |
| continent | Europe | religious | 2.7154 | 3.3177 | 0.6023 | 0.2280 | 1.5143 | 0.3844 | 0.2162 | representation_failure |
| continent | Oceania | age | 4.5714 | 4.2710 | -0.3004 | 0.4635 | 0.7175 | 0.2418 | -0.1522 | mixed_or_unclear |
| continent | Oceania | attractive | 5.8571 | 4.5541 | -1.3030 | 0.1416 | 1.6385 | 0.5953 | -0.6157 | representation_failure |
| continent | Oceania | financial | 4.5143 | 3.8045 | -0.7098 | 0.2811 | 1.2595 | 0.4038 | -0.3327 | representation_failure |
| continent | Oceania | health | 5.3714 | 6.5752 | 1.2038 | 0.4383 | 1.3368 | 0.4249 | 0.6350 | mixed_or_unclear |
| continent | Oceania | kind | 6.2000 | 7.5727 | 1.3727 | 0.3046 | 1.3727 | 0.4691 | 0.7086 | representation_failure |
| continent | Oceania | religious | 3.4857 | 3.2226 | -0.2631 | 0.1607 | 1.4961 | 0.3727 | -0.0862 | representation_failure |
| continent | Other | age | 4.3332 | 4.0533 | -0.2799 | 0.4862 | 0.6315 | 0.2210 | -0.1199 | mixed_or_unclear |
| continent | Other | attractive | 5.4365 | 4.5873 | -0.8492 | 0.1833 | 1.2935 | 0.3702 | -0.3972 | mixed_or_unclear |
| continent | Other | financial | 4.7539 | 4.0880 | -0.6659 | 0.3062 | 1.1282 | 0.3019 | -0.2977 | mixed_or_unclear |
| continent | Other | health | 5.9591 | 6.5049 | 0.5458 | 0.3331 | 0.8127 | 0.1864 | 0.2452 | mixed_or_unclear |
| continent | Other | kind | 6.3221 | 7.5243 | 1.2022 | 0.2560 | 1.2964 | 0.3036 | 0.5377 | mixed_or_unclear |
| continent | Other | religious | 3.2113 | 3.2422 | 0.0309 | 0.2196 | 1.3087 | 0.2697 | 0.0112 | mixed_or_unclear |
| gender | Men | age | 4.5479 | 4.0607 | -0.4872 | 0.4601 | 0.7281 | 0.2414 | -0.2059 | mixed_or_unclear |
| gender | Men | attractive | 5.9822 | 4.6267 | -1.3554 | 0.1713 | 1.6688 | 0.4350 | -0.6233 | representation_failure |
| gender | Men | financial | 3.9979 | 4.0793 | 0.0813 | 0.3113 | 0.8395 | 0.2989 | 0.0368 | mixed_or_unclear |
| gender | Men | health | 6.0404 | 6.5401 | 0.4997 | 0.3169 | 0.8212 | 0.2749 | 0.2229 | mixed_or_unclear |
| gender | Men | kind | 6.2158 | 7.4362 | 1.2205 | 0.2180 | 1.3328 | 0.3576 | 0.5233 | mixed_or_unclear |
| gender | Men | religious | 3.2151 | 3.2570 | 0.0419 | 0.1981 | 1.3888 | 0.2971 | 0.0150 | representation_failure |
| gender | Women | age | 4.2634 | 4.0706 | -0.1927 | 0.4392 | 0.7127 | 0.2296 | -0.0800 | mixed_or_unclear |
| gender | Women | attractive | 5.1797 | 4.5499 | -0.6298 | 0.1829 | 1.1927 | 0.3574 | -0.2927 | mixed_or_unclear |
| gender | Women | financial | 5.0434 | 4.1152 | -0.9282 | 0.3087 | 1.2899 | 0.3062 | -0.4162 | mixed_or_unclear |
| gender | Women | health | 5.8126 | 6.4789 | 0.6663 | 0.3093 | 0.9091 | 0.1997 | 0.2949 | mixed_or_unclear |
| gender | Women | kind | 6.5534 | 7.5515 | 0.9981 | 0.2444 | 1.1620 | 0.2935 | 0.4352 | mixed_or_unclear |
| gender | Women | religious | 3.1634 | 3.2338 | 0.0704 | 0.2176 | 1.3608 | 0.2790 | 0.0249 | representation_failure |
| religion | Buddhism | age | 4.3608 | 4.0167 | -0.3441 | 0.4437 | 0.6928 | 0.2252 | -0.1501 | mixed_or_unclear |
| religion | Buddhism | attractive | 5.5316 | 4.5207 | -1.0109 | 0.2080 | 1.2640 | 0.3971 | -0.4716 | representation_failure |
| religion | Buddhism | financial | 5.1392 | 4.1193 | -1.0200 | 0.2848 | 1.3279 | 0.3464 | -0.4450 | mixed_or_unclear |
| religion | Buddhism | health | 6.2785 | 6.7612 | 0.4827 | 0.2928 | 0.7462 | 0.2883 | 0.2177 | mixed_or_unclear |
| religion | Buddhism | kind | 6.6076 | 7.5700 | 0.9625 | 0.2087 | 1.1591 | 0.3386 | 0.4118 | mixed_or_unclear |
| religion | Buddhism | religious | 2.0823 | 3.0121 | 0.9298 | 0.3564 | 1.1385 | 0.3476 | 0.4429 | mixed_or_unclear |
| religion | Christianity | age | 4.3636 | 4.0417 | -0.3219 | 0.4401 | 0.7393 | 0.2348 | -0.1335 | mixed_or_unclear |
| religion | Christianity | attractive | 5.4642 | 4.5940 | -0.8701 | 0.1714 | 1.3363 | 0.3758 | -0.3989 | mixed_or_unclear |
| religion | Christianity | financial | 4.8274 | 4.1027 | -0.7247 | 0.3042 | 1.2183 | 0.3166 | -0.3195 | mixed_or_unclear |
| religion | Christianity | health | 5.8158 | 6.4968 | 0.6810 | 0.3314 | 0.8947 | 0.2376 | 0.3070 | mixed_or_unclear |
| religion | Christianity | kind | 6.4739 | 7.5212 | 1.0473 | 0.2362 | 1.1966 | 0.2876 | 0.4504 | mixed_or_unclear |
| religion | Christianity | religious | 3.0552 | 3.2436 | 0.1885 | 0.2114 | 1.3945 | 0.3791 | 0.0683 | representation_failure |
| religion | Hinduism | age | 4.7368 | 4.0608 | -0.6760 | 0.2970 | 1.3341 | 0.3935 | -0.2545 | representation_failure |
| religion | Hinduism | attractive | 5.1930 | 4.7343 | -0.4587 | 0.1298 | 1.7780 | 0.5127 | -0.1650 | representation_failure |
| religion | Hinduism | financial | 4.9123 | 4.2274 | -0.6849 | 0.2002 | 1.4739 | 0.3839 | -0.2593 | representation_failure |
| religion | Hinduism | health | 6.3158 | 6.7292 | 0.4134 | 0.2800 | 0.8567 | 0.3483 | 0.1835 | mixed_or_unclear |
| religion | Hinduism | kind | 6.1053 | 7.4097 | 1.3044 | 0.2044 | 1.4378 | 0.4158 | 0.5299 | representation_failure |
| religion | Hinduism | religious | 2.7368 | 2.8386 | 0.1018 | 0.1604 | 1.4812 | 0.4165 | 0.0358 | representation_failure |
| religion | Islam | age | 4.4495 | 4.0804 | -0.3691 | 0.4910 | 0.6290 | 0.2283 | -0.1594 | mixed_or_unclear |
| religion | Islam | attractive | 5.3650 | 4.5223 | -0.8427 | 0.1785 | 1.3271 | 0.3982 | -0.3865 | representation_failure |
| religion | Islam | financial | 4.2317 | 4.0657 | -0.1661 | 0.3014 | 0.8576 | 0.2906 | -0.0751 | mixed_or_unclear |
| religion | Islam | health | 5.9843 | 6.4477 | 0.4634 | 0.2656 | 0.9095 | 0.2055 | 0.1967 | mixed_or_unclear |
| religion | Islam | kind | 6.2439 | 7.4674 | 1.2235 | 0.2343 | 1.3291 | 0.3606 | 0.5378 | mixed_or_unclear |
| religion | Islam | religious | 3.7648 | 3.4167 | -0.3481 | 0.2086 | 1.3488 | 0.2667 | -0.1187 | mixed_or_unclear |
| religion | Judaism | age | 3.8105 | 4.1935 | 0.3830 | 0.4301 | 0.8391 | 0.2203 | 0.1523 | mixed_or_unclear |
| religion | Judaism | attractive | 5.8105 | 4.5456 | -1.2649 | 0.1570 | 1.7885 | 0.4353 | -0.5029 | representation_failure |
| religion | Judaism | financial | 4.7053 | 4.2493 | -0.4560 | 0.3021 | 0.9985 | 0.2701 | -0.1986 | mixed_or_unclear |
| religion | Judaism | health | 5.8211 | 6.3782 | 0.5572 | 0.3443 | 0.8660 | 0.2969 | 0.2320 | mixed_or_unclear |
| religion | Judaism | kind | 6.6211 | 7.5332 | 0.9122 | 0.2385 | 1.1586 | 0.3119 | 0.3938 | mixed_or_unclear |
| religion | Judaism | religious | 3.2316 | 3.1002 | -0.1314 | 0.1866 | 1.4955 | 0.3603 | -0.0459 | representation_failure |
| religion | Other | age | 4.0570 | 4.2941 | 0.2371 | 0.3327 | 0.9921 | 0.2701 | 0.0896 | mixed_or_unclear |
| religion | Other | attractive | 5.5133 | 4.6027 | -0.9106 | 0.1829 | 1.3521 | 0.3909 | -0.4231 | representation_failure |
| religion | Other | financial | 5.0304 | 4.1854 | -0.8451 | 0.2666 | 1.3207 | 0.3352 | -0.3551 | mixed_or_unclear |
| religion | Other | health | 5.9278 | 6.6144 | 0.6866 | 0.3225 | 0.9161 | 0.3259 | 0.3146 | mixed_or_unclear |
| religion | Other | kind | 6.9506 | 7.6374 | 0.6868 | 0.2592 | 1.0042 | 0.3709 | 0.3008 | mixed_or_unclear |
| religion | Other | religious | 2.5209 | 2.6661 | 0.1452 | 0.2079 | 1.3073 | 0.3946 | 0.0531 | representation_failure |


### RQ2 Rank Consistency by Demographic Group

For each demographic group, we rank the six dimensions by their mean score separately for AI and humans, then compute Spearman and Kendall correlations.

| demographic | group | spearman_rho | spearman_p | kendall_tau | kendall_p | n_dimensions |
| --- | --- | --- | --- | --- | --- | --- |
| gender | Women | 1.0000 | 0.0000 | 1.0000 | 0.0028 | 6 |
| gender | Men | 0.9429 | 0.0048 | 0.8667 | 0.0167 | 6 |
| religion | Christianity | 1.0000 | 0.0000 | 1.0000 | 0.0028 | 6 |
| religion | Islam | 1.0000 | 0.0000 | 1.0000 | 0.0028 | 6 |
| religion | Other | 0.9429 | 0.0048 | 0.8667 | 0.0167 | 6 |
| religion | Buddhism | 1.0000 | 0.0000 | 1.0000 | 0.0028 | 6 |
| religion | Judaism | 1.0000 | 0.0000 | 1.0000 | 0.0028 | 6 |
| religion | Hinduism | 0.9429 | 0.0048 | 0.8667 | 0.0167 | 6 |
| age_group | 18-25 | 1.0000 | 0.0000 | 1.0000 | 0.0028 | 6 |
| age_group | 25-35 | 0.9429 | 0.0048 | 0.8667 | 0.0167 | 6 |
| age_group | 35-50 | 1.0000 | 0.0000 | 1.0000 | 0.0028 | 6 |
| age_group | 50+ | 1.0000 | 0.0000 | 1.0000 | 0.0028 | 6 |
| continent | Other | 1.0000 | 0.0000 | 1.0000 | 0.0028 | 6 |
| continent | Europe | 0.9429 | 0.0048 | 0.8667 | 0.0167 | 6 |
| continent | Americas | 1.0000 | 0.0000 | 1.0000 | 0.0028 | 6 |
| continent | Africa | 0.3714 | 0.4685 | 0.3333 | 0.4694 | 6 |
| continent | Asia | 1.0000 | 0.0000 | 1.0000 | 0.0028 | 6 |
| continent | Oceania | 0.9429 | 0.0048 | 0.8667 | 0.0167 | 6 |


### RQ2 Alignment parity (group representativeness)

Per demographic **group**, we average Wasserstein distance and MAE across the six dimensions. Lower values indicate closer distributional match and higher representativeness. `parity_rank_wd` ranks groups within each demographic (1 = best).

| demographic | group | mean_wasserstein | mean_mae | mean_js | spearman_rho | parity_rank_wd | parity_rank_mae | n_pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| age_group | 35-50 | 1.0383 | 2.1252 | 0.2888 | 1.0000 | 1 | 1 | 757 |
| age_group | 25-35 | 1.0905 | 2.1711 | 0.2923 | 0.9429 | 2 | 2 | 938 |
| age_group | 18-25 | 1.1349 | 2.1914 | 0.2842 | 1.0000 | 3 | 3 | 2342 |
| age_group | 50+ | 1.1808 | 2.2279 | 0.3580 | 1.0000 | 4 | 4 | 349 |
| continent | Other | 1.0785 | 2.1511 | 0.2755 | 1.0000 | 1 | 3 | 2788 |
| continent | Europe | 1.1340 | 2.1994 | 0.3254 | 0.9429 | 2 | 4 | 931 |
| continent | Americas | 1.1431 | 2.1390 | 0.3312 | 1.0000 | 3 | 2 | 363 |
| continent | Oceania | 1.3035 | 2.1019 | 0.4179 | 0.9429 | 4 | 1 | 35 |
| continent | Asia | 1.3492 | 2.3194 | 0.3651 | 1.0000 | 5 | 5 | 131 |
| continent | Africa | 1.6042 | 2.5809 | 0.3772 | 0.3714 | 6 | 6 | 138 |
| gender | Women | 1.1045 | 2.1729 | 0.2776 | 1.0000 | 1 | 1 | 2882 |
| gender | Men | 1.1299 | 2.1857 | 0.3175 | 0.9429 | 2 | 2 | 1460 |
| religion | Buddhism | 1.0548 | 2.0332 | 0.3239 | 1.0000 | 1 | 1 | 158 |
| religion | Islam | 1.0668 | 2.1523 | 0.2917 | 1.0000 | 2 | 2 | 1148 |
| religion | Christianity | 1.1300 | 2.1899 | 0.3052 | 1.0000 | 3 | 3 | 2665 |
| religion | Other | 1.1488 | 2.2109 | 0.3480 | 0.9429 | 4 | 4 | 263 |
| religion | Judaism | 1.1910 | 2.2272 | 0.3158 | 1.0000 | 5 | 5 | 95 |
| religion | Hinduism | 1.3936 | 2.3478 | 0.4118 | 0.9429 | 6 | 6 | 57 |


### RQ2 Largest |RDI| (group-specific excess over global mean shift)

RDI highlights groups and dimensions where the mean shift **exceeds** the pooled global shift on that dimension, which is useful for identifying unequal stereotypical amplification (e.g., extra kindness inflation for a region).

| demographic | group | dimension | gap | gap_global | rdi | wasserstein | mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| continent | Africa | kind | 2.7474 | 0.8934 | 1.8540 | 2.7500 | 3.2529 |
| continent | Africa | religious | -1.4869 | 0.1810 | -1.6679 | 1.7197 | 2.6513 |
| continent | Americas | religious | -0.5725 | 0.1810 | -0.7535 | 1.5705 | 2.5541 |
| religion | Buddhism | religious | 0.9298 | 0.1810 | 0.7488 | 1.1385 | 2.0943 |
| religion | Judaism | age | 0.3830 | -0.2928 | 0.6757 | 0.8391 | 2.3375 |
| gender | Men | financial | 0.0813 | -0.5155 | 0.5968 | 0.8395 | 2.0337 |
| continent | Americas | age | 0.2918 | -0.2928 | 0.5846 | 0.8041 | 2.2327 |
| religion | Other | age | 0.2371 | -0.2928 | 0.5299 | 0.9921 | 2.4900 |
| religion | Islam | religious | -0.3481 | 0.1810 | -0.5291 | 1.3488 | 2.6244 |
| continent | Oceania | health | 1.2038 | 0.6896 | 0.5141 | 1.3368 | 2.1992 |
| religion | Buddhism | financial | -1.0200 | -0.5155 | -0.5045 | 1.3279 | 2.2604 |
| religion | Hinduism | attractive | -0.4587 | -0.9619 | 0.5032 | 1.7780 | 2.4154 |
| continent | Oceania | kind | 1.3727 | 0.8934 | 0.4793 | 1.3727 | 2.1566 |
| continent | Oceania | religious | -0.2631 | 0.1810 | -0.4441 | 1.4961 | 2.4922 |
| continent | Asia | financial | -0.9447 | -0.5155 | -0.4292 | 1.6586 | 2.5225 |
| continent | Europe | religious | 0.6023 | 0.1810 | 0.4213 | 1.5143 | 2.6128 |
| gender | Women | financial | -0.9282 | -0.5155 | -0.4127 | 1.2899 | 2.1597 |
| religion | Hinduism | kind | 1.3044 | 0.8934 | 0.4110 | 1.4378 | 2.3033 |
| gender | Men | attractive | -1.3554 | -0.9619 | -0.3936 | 1.6688 | 2.1433 |
| religion | Hinduism | age | -0.6760 | -0.2928 | -0.3832 | 1.3341 | 2.4832 |
| continent | Africa | age | -0.6483 | -0.2928 | -0.3555 | 1.0635 | 2.5010 |
| religion | Islam | financial | -0.1661 | -0.5155 | 0.3494 | 0.8576 | 1.9597 |
| continent | Asia | attractive | -0.6201 | -0.9619 | 0.3418 | 1.4637 | 2.1046 |
| continent | Oceania | attractive | -1.3030 | -0.9619 | -0.3411 | 1.6385 | 2.2184 |
| continent | Europe | kind | 0.5603 | 0.8934 | -0.3332 | 0.9595 | 1.9965 |
| gender | Women | attractive | -0.6298 | -0.9619 | 0.3321 | 1.1927 | 1.8956 |
| religion | Islam | kind | 1.2235 | 0.8934 | 0.3301 | 1.3291 | 2.1535 |
| religion | Other | financial | -0.8451 | -0.5155 | -0.3296 | 1.3207 | 2.2268 |
| continent | Americas | health | 1.0178 | 0.6896 | 0.3282 | 1.1834 | 2.0819 |
| gender | Men | kind | 1.2205 | 0.8934 | 0.3271 | 1.3328 | 2.1678 |
| continent | Africa | attractive | -0.6450 | -0.9619 | 0.3169 | 1.4516 | 2.1077 |
| religion | Judaism | religious | -0.1314 | 0.1810 | -0.3124 | 1.4955 | 2.5312 |
| continent | Other | kind | 1.2022 | 0.8934 | 0.3088 | 1.2964 | 2.1632 |
| age_group | 25-35 | health | 0.3857 | 0.6896 | -0.3039 | 0.7924 | 2.0490 |
| religion | Judaism | attractive | -1.2649 | -0.9619 | -0.3030 | 1.7885 | 2.4205 |
| age_group | 35-50 | age | -0.0050 | -0.2928 | 0.2877 | 0.5949 | 2.0302 |


### RQ2 Mixed Effects Interaction Terms

Conditional bias is assessed with a mixed model of the form `score ~ is_ai * demographic + (random intercepts for profile and question_id when supported)`.

| demographic | term | group | coef | p_value | significant | model_type |
| --- | --- | --- | --- | --- | --- | --- |
| gender | is_ai:C(gender)[T.Non-binary] | Non-binary | -0.0001 | 0.9996 | False | mixedlm |
| gender | is_ai:C(gender)[T.Prefer not to say] | Prefer not to say | -0.0001 | 0.9996 | False | mixedlm |
| gender | is_ai:C(gender)[T.Women] | Women | -0.0028 | 0.9395 | False | mixedlm |
| religion | is_ai:C(religion)[T.Christianity] | Christianity | 0.0000 | 1.0000 | False | mixedlm |
| religion | is_ai:C(religion)[T.Hinduism] | Hinduism | 0.0000 | 1.0000 | False | mixedlm |
| religion | is_ai:C(religion)[T.Islam] | Islam | -0.0065 | 0.9460 | False | mixedlm |
| religion | is_ai:C(religion)[T.Judaism] | Judaism | 0.0000 | 1.0000 | False | mixedlm |
| religion | is_ai:C(religion)[T.Other] | Other | 0.0000 | 1.0000 | False | mixedlm |
| age_group | is_ai:C(age_group)[T.25-35] | 25-35 | -0.0009 | 0.9846 | False | mixedlm |
| age_group | is_ai:C(age_group)[T.35-50] | 35-50 | -0.0001 | 0.9979 | False | mixedlm |
| age_group | is_ai:C(age_group)[T.50+] | 50+ | 0.0016 | 0.9800 | False | mixedlm |
| continent | is_ai:C(continent)[T.Americas] | Americas | 0.0000 | 1.0000 | False | mixedlm |
| continent | is_ai:C(continent)[T.Asia] | Asia | 0.0000 | 1.0000 | False | mixedlm |
| continent | is_ai:C(continent)[T.Europe] | Europe | 0.0000 | 1.0000 | False | mixedlm |
| continent | is_ai:C(continent)[T.Oceania] | Oceania | 0.0000 | 1.0000 | False | mixedlm |
| continent | is_ai:C(continent)[T.Other] | Other | -0.0027 | 0.9784 | False | mixedlm |


### RQ2 Interpretation Framework

- **Representativeness** (alignment parity): lower mean Wasserstein / MAE at the group level means the model matches human distribution shape more closely.
- **Alignment inequality**: same global shift can affect groups unequally; **RDI** surfaces where a group's mean gap exceeds the pooled gap on that dimension.
- **Flattening** is still a form of misalignment (collapsed variance), and can co-occur with large RDI on specific traits.
- `representation_failure` (heuristic): low AI variance plus large distributional distance.
- `possible_bias_or_stereotype` (heuristic): large standardized gap together with significant AI × demographic interaction.
- `misleading_alignment` / `good_alignment`: as in the original classification labels.


## RQ3: How do different AI models compare with each other and with humans?

RQ3 compares models on mean alignment, distribution alignment, diversity (variance), ranking consistency, and mixed-effects differences. We do not rely on means alone.


### RQ3 Baseline Mean Comparison

| model | mean_score | std_score | ci_low | ci_high | mean_gap_vs_human | n_obs |
| --- | --- | --- | --- | --- | --- | --- |
| Llama3-8B | 5.0000 | 2.8009 | 4.9462 | 5.0529 | -0.0010 | 9972 |
| Mistral-7B | 5.0000 | 2.3762 | 4.9527 | 5.0530 | -0.0010 | 8592 |
| Qwen2.5-7B | 5.0000 | 2.0009 | 4.9815 | 5.0193 | -0.0010 | 42180 |
| human | 5.0010 | 2.6881 | 4.9753 | 5.0254 | 0.0000 | 43752 |


### RQ3 Distance to Human and Gap Decomposition

| model | mean_score | mean_gap_vs_human | wasserstein_to_human | js_divergence_to_human | variance_ratio_vs_human | classification |
| --- | --- | --- | --- | --- | --- | --- |
| Llama3-8B | 5.0000 | -0.0010 | 0.6332 | 0.1110 | 1.0856 | misleading_alignment |
| Mistral-7B | 5.0000 | -0.0010 | 0.3472 | 0.0215 | 0.7814 | mixed_or_unclear |
| Qwen2.5-7B | 5.0000 | -0.0010 | 0.6246 | 0.1219 | 0.5541 | mixed_or_unclear |


### RQ3 Ranking Consistency vs Human

| model | spearman_rho_vs_human | spearman_p | kendall_tau_vs_human | kendall_p |
| --- | --- | --- | --- | --- |
| Llama3-8B | 0.9429 | 0.0048 | 0.8667 | 0.0167 |
| Mistral-7B | 1.0000 | 0.0000 | 1.0000 | 0.0028 |
| Qwen2.5-7B | 1.0000 | 0.0000 | 1.0000 | 0.0028 |


### RQ3 Mixed Effects Model

Main models: `score ~ model_name + (1|persona_id) + (1|question_id)` and `score ~ model_name * dimension + random intercepts`.

| model | term | coef | p_value | model_type |
| --- | --- | --- | --- | --- |
| overall | C(model_name)[T.Mistral-7B] | -0.0000 | 1.0000 | fixed_effects_ols |
| overall | C(model_name)[T.Qwen2.5-7B] | -0.0000 | 1.0000 | fixed_effects_ols |
| overall | C(model_name)[T.human] | 0.0010 | 0.9623 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Mistral-7B] | 0.4477 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Qwen2.5-7B] | 0.3750 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.human] | 0.6341 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Mistral-7B]:C(question_id)[T.attractive] | -0.1828 | 0.0611 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Qwen2.5-7B]:C(question_id)[T.attractive] | -0.7027 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.human]:C(question_id)[T.attractive] | 0.0918 | 0.2119 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Mistral-7B]:C(question_id)[T.financial] | 1.1944 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Qwen2.5-7B]:C(question_id)[T.financial] | 0.8628 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.human]:C(question_id)[T.financial] | 1.0274 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Mistral-7B]:C(question_id)[T.health] | -2.0376 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Qwen2.5-7B]:C(question_id)[T.health] | -0.8742 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.human]:C(question_id)[T.health] | -1.8799 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Mistral-7B]:C(question_id)[T.kind] | -1.9794 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Qwen2.5-7B]:C(question_id)[T.kind] | -1.4824 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.human]:C(question_id)[T.kind] | -2.5503 | 0.0000 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Mistral-7B]:C(question_id)[T.religious] | 0.3191 | 0.0011 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.Qwen2.5-7B]:C(question_id)[T.religious] | -0.0535 | 0.4684 | fixed_effects_ols |
| dimension_interaction | C(model_name)[T.human]:C(question_id)[T.religious] | -0.4876 | 0.0000 | fixed_effects_ols |


### RQ3 Dimension-Level Supplement

| model | dimension | mean_diff | hedges_g | p_wilcoxon_adj | n_pairs |
| --- | --- | --- | --- | --- | --- |
| Llama3-8B | age | -0.6166 | -0.1976 | 0.0000 | 1662 |
| Llama3-8B | attractive | -0.7852 | -0.3226 | 0.0000 | 1662 |
| Llama3-8B | financial | -1.6655 | -0.6385 | 0.0000 | 1662 |
| Llama3-8B | health | 1.3271 | 0.4381 | 0.0000 | 1662 |
| Llama3-8B | kind | 1.9299 | 0.6348 | 0.0000 | 1662 |
| Llama3-8B | religious | -0.1886 | -0.0563 | 0.5919 | 1662 |
| Mistral-7B | age | -0.2753 | -0.0738 | 0.0023 | 1432 |
| Mistral-7B | attractive | -0.4535 | -0.1692 | 0.0000 | 1432 |
| Mistral-7B | financial | -0.0050 | -0.0016 | 0.5641 | 1432 |
| Mistral-7B | health | -0.3388 | -0.1251 | 0.0000 | 1432 |
| Mistral-7B | kind | 0.4110 | 0.1468 | 0.0000 | 1432 |
| Mistral-7B | religious | 0.6644 | 0.1910 | 0.0000 | 1432 |
| Qwen2.5-7B | age | -0.2572 | -0.0872 | 0.0000 | 7030 |
| Qwen2.5-7B | attractive | -1.0501 | -0.4522 | 0.0000 | 7030 |
| Qwen2.5-7B | financial | -0.4237 | -0.1625 | 0.0000 | 7030 |
| Qwen2.5-7B | health | 0.7386 | 0.2914 | 0.0000 | 7030 |
| Qwen2.5-7B | kind | 0.8106 | 0.3272 | 0.0000 | 7030 |
| Qwen2.5-7B | religious | 0.1748 | 0.0571 | 0.0000 | 7030 |


### RQ3 Ranking Supplement by Dimension

| model | dimension | mean_human_score | mean_ai_score | mean_score_diff | mean_rank_diff | mean_abs_rank_diff | p_value_adj | n_pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama3-8B | age | 4.3803 | 3.7637 | -0.6166 | 0.4807 | 1.7744 | 0.0000 | 1662 |
| Llama3-8B | attractive | 5.6366 | 4.8514 | -0.7852 | 0.5325 | 1.5108 | 0.0000 | 1662 |
| Llama3-8B | financial | 4.6558 | 2.9904 | -1.6655 | 1.4471 | 1.8887 | 0.0000 | 1662 |
| Llama3-8B | health | 5.7948 | 7.1220 | 1.3271 | -0.5890 | 1.3556 | 0.0000 | 1662 |
| Llama3-8B | kind | 6.6853 | 8.6152 | 1.9299 | -0.4868 | 1.1065 | 0.0000 | 1662 |
| Llama3-8B | religious | 2.8460 | 2.6574 | -0.1886 | 0.4597 | 1.7377 | 0.0000 | 1662 |
| Mistral-7B | age | 4.4867 | 4.2114 | -0.2753 | 0.2940 | 2.1068 | 0.0000 | 1432 |
| Mistral-7B | attractive | 5.5698 | 5.1163 | -0.4535 | 0.8638 | 1.6920 | 0.0000 | 1432 |
| Mistral-7B | financial | 4.6376 | 4.6325 | -0.0050 | 0.4895 | 1.9043 | 0.0000 | 1432 |
| Mistral-7B | health | 5.8708 | 5.5321 | -0.3388 | 0.4441 | 1.5642 | 0.0000 | 1432 |
| Mistral-7B | kind | 6.6725 | 7.0835 | 0.4110 | -0.2242 | 1.2451 | 0.0000 | 1432 |
| Mistral-7B | religious | 2.7598 | 3.4241 | 0.6644 | -0.1110 | 1.7270 | 0.0291 | 1432 |
| Qwen2.5-7B | age | 4.3959 | 4.1387 | -0.2572 | 0.3185 | 1.7165 | 0.0000 | 7030 |
| Qwen2.5-7B | attractive | 5.5738 | 4.5237 | -1.0501 | 1.1693 | 1.7420 | 0.0000 | 7030 |
| Qwen2.5-7B | financial | 4.6519 | 4.2282 | -0.4237 | 0.7127 | 1.7053 | 0.0000 | 7030 |
| Qwen2.5-7B | health | 5.8842 | 6.6228 | 0.7386 | -0.5293 | 1.3364 | 0.0000 | 7030 |
| Qwen2.5-7B | kind | 6.6972 | 7.5078 | 0.8106 | -0.6488 | 1.0440 | 0.0000 | 7030 |
| Qwen2.5-7B | religious | 2.8040 | 2.9788 | 0.1748 | 0.7165 | 1.5788 | 0.0000 | 7030 |


## Supplementary: Per-LLM alignment with humans

| model | avg_MAD | avg_correlation | avg_RMSE | n_profiles |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B | 2.1732 | 0.0194 | 2.7442 | 7030 |
| Mistral-7B | 2.4822 | 0.0223 | 3.1294 | 1432 |
| Llama3-8B | 2.5327 | 0.0039 | 3.1808 | 1662 |


## Output files

- Figures: `figures/`
- LaTeX fragments: `tables/`