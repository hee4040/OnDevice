# Cell 12-A — exploratory pilot validation

Training: 16000 images per KD model, one epoch, one seed; official validation: 50,000 (previously exposed).

Latency: 200 identical internal holdout images, batch 1, FP32, 4 blocks, 50 warmups per policy/block. GPU-resident input; preprocessing/H2D excluded.

Fixed existing presets only; no new pilot routing optimization or full independent Engine accuracy audit. Cross-model latency is descriptive, not a paired significance test.

Completed latency configurations: 18/18

| model              | policy   |     n |   top1_pct |   top5_pct |    gmac | runtime   |   latency_ms |   block_mean_ms |   block_min_ms |   block_max_ms |   median_block_p95_ms |   images |   blocks |
|:-------------------|:---------|------:|-----------:|-----------:|--------:|:----------|-------------:|----------------:|---------------:|---------------:|----------------------:|---------:|---------:|
| baseline           | economy  | 50000 |     78.408 |     94.308 | 1.68001 | eager     |      6.96107 |         6.93101 |        6.78111 |        7.02078 |              10.4901  |      200 |        4 |
| baseline           | economy  | 50000 |     78.408 |     94.308 | 1.68001 | graph     |      3.28864 |         3.2829  |        3.23769 |        3.31662 |               4.70146 |      200 |        4 |
| baseline           | balanced | 50000 |     80.002 |     94.972 | 2.07129 | eager     |      8.6687  |         8.66705 |        7.20966 |       10.1212  |              13.9543  |      200 |        4 |
| baseline           | balanced | 50000 |     80.002 |     94.972 | 2.07129 | graph     |      3.70826 |         3.71793 |        3.7055  |        3.74969 |               5.51016 |      200 |        4 |
| baseline           | accuracy | 50000 |     80.418 |     95.106 | 2.26512 | eager     |      7.2449  |         7.65991 |        7.11834 |        9.03149 |              10.0717  |      200 |        4 |
| baseline           | accuracy | 50000 |     80.418 |     95.106 | 2.26512 | graph     |      3.84522 |         3.84985 |        3.81728 |        3.8917  |               6.13844 |      200 |        4 |
| meeting_standard   | economy  | 50000 |     78.098 |     94.094 | 1.64818 | eager     |      6.71814 |         6.73558 |        6.68277 |        6.82327 |              10.2084  |      200 |        4 |
| meeting_standard   | economy  | 50000 |     78.098 |     94.094 | 1.64818 | graph     |      3.19124 |         3.19479 |        3.17742 |        3.21927 |               4.71532 |      200 |        4 |
| meeting_standard   | balanced | 50000 |     79.496 |     94.806 | 2.00971 | eager     |      7.91409 |         7.89854 |        7.20164 |        8.56433 |              13.2711  |      200 |        4 |
| meeting_standard   | balanced | 50000 |     79.496 |     94.806 | 2.00971 | graph     |      3.61168 |         3.62539 |        3.60726 |        3.67094 |               5.52426 |      200 |        4 |
| meeting_standard   | accuracy | 50000 |     79.752 |     94.932 | 2.18776 | eager     |      7.53833 |         7.99572 |        7.28561 |        9.62063 |              11.1127  |      200 |        4 |
| meeting_standard   | accuracy | 50000 |     79.752 |     94.932 | 2.18776 | graph     |      3.78731 |         3.79456 |        3.76477 |        3.83884 |               6.13835 |      200 |        4 |
| meeting_correction | economy  | 50000 |     78.058 |     94.086 | 1.64867 | eager     |      6.7284  |         6.69519 |        6.57653 |        6.74745 |              10.1051  |      200 |        4 |
| meeting_correction | economy  | 50000 |     78.058 |     94.086 | 1.64867 | graph     |      3.20493 |         3.21722 |        3.18701 |        3.272   |               4.67794 |      200 |        4 |
| meeting_correction | balanced | 50000 |     79.528 |     94.854 | 2.0118  | eager     |      7.06734 |         7.4176  |        6.8797  |        8.65603 |              10.3698  |      200 |        4 |
| meeting_correction | balanced | 50000 |     79.528 |     94.854 | 2.0118  | graph     |      3.60409 |         3.6197  |        3.59307 |        3.67754 |               5.54006 |      200 |        4 |
| meeting_correction | accuracy | 50000 |     79.84  |     94.966 | 2.18935 | eager     |      7.3282  |         8.00748 |        7.12332 |       10.2502  |              10.7875  |      200 |        4 |
| meeting_correction | accuracy | 50000 |     79.84  |     94.966 | 2.18935 | graph     |      3.7313  |         3.73427 |        3.71823 |        3.75626 |               6.11315 |      200 |        4 |

## Paired accuracy (exploratory; Holm across 9 comparisons)

| policy   | candidate          | reference        |   delta_pp | ci                             |   wins |   losses |   mcnemar_two_sided |   p_superiority |   p_noninferiority |   mcnemar_holm |
|:---------|:-------------------|:-----------------|-----------:|:-------------------------------|-------:|---------:|--------------------:|----------------:|-------------------:|---------------:|
| economy  | meeting_standard   | baseline         |     -0.31  | [-0.498, -0.122]               |   1068 |     1223 |         0.00128854  |       0.999444  |        0.985877    |    0.00515417  |
| economy  | meeting_correction | baseline         |     -0.35  | [-0.534, -0.164]               |   1020 |     1195 |         0.000216556 |       0.999909  |        0.996049    |    0.00108278  |
| economy  | meeting_correction | meeting_standard |     -0.04  | [-0.148, 0.066]                |    359 |      379 |         0.484328    |       0.780234  |        0.134732    |    0.968655    |
| balanced | meeting_standard   | baseline         |     -0.506 | [-0.6859999999999999, -0.328]  |    897 |     1150 |         2.45165e-08 |       1         |        0.999996    |    1.71615e-07 |
| balanced | meeting_correction | baseline         |     -0.474 | [-0.65005, -0.3]               |    873 |     1110 |         1.12207e-07 |       1         |        0.999987    |    6.73242e-07 |
| balanced | meeting_correction | meeting_standard |      0.032 | [-0.07200000000000001, 0.132]  |    344 |      328 |         0.562866    |       0.281433  |        0.00544991  |    0.968655    |
| accuracy | meeting_standard   | baseline         |     -0.666 | [-0.844, -0.4939500000000007]  |    826 |     1159 |         8.08218e-14 |       1         |        1           |    7.27396e-13 |
| accuracy | meeting_correction | baseline         |     -0.578 | [-0.752, -0.406]               |    812 |     1101 |         4.19744e-11 |       1         |        1           |    3.35795e-10 |
| accuracy | meeting_correction | meeting_standard |      0.088 | [-0.010049999999999955, 0.186] |    339 |      295 |         0.0876032   |       0.0438016 |        9.46007e-05 |    0.26281     |