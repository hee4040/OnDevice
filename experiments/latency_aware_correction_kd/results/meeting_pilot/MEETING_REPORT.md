# Meeting pilot — NOT full KD training

Train images per model: 16000; classes represented: 1000; same initial weights and subset; one seed. Validation: 50,000; previously exposed. No new latency or routing optimization claimed for pilot models.

| model              | policy   |     n |    top1 |    top5 |    gmac |
|:-------------------|:---------|------:|--------:|--------:|--------:|
| baseline           | economy  | 50000 | 0.78408 | 0.94308 | 1.68001 |
| baseline           | balanced | 50000 | 0.80002 | 0.94972 | 2.07129 |
| baseline           | accuracy | 50000 | 0.80418 | 0.95106 | 2.26512 |
| baseline           | kd50     | 50000 | 0.79652 | 0.9496  | 2.08032 |
| baseline           | full     | 50000 | 0.80042 | 0.9514  | 2.92893 |
| baseline           | forced_0 | 50000 | 0.73502 | 0.92032 | 1.28262 |
| baseline           | forced_1 | 50000 | 0.79136 | 0.94608 | 2.38225 |
| baseline           | forced_2 | 50000 | 0.80666 | 0.9537  | 3.48999 |
| baseline           | forced_3 | 50000 | 0.8104  | 0.95482 | 4.64198 |
| baseline           | forced_4 | 50000 | 0.81094 | 0.95564 | 5.83823 |
| meeting_standard   | economy  | 50000 | 0.78098 | 0.94094 | 1.64818 |
| meeting_standard   | balanced | 50000 | 0.79496 | 0.94806 | 2.00971 |
| meeting_standard   | accuracy | 50000 | 0.79752 | 0.94932 | 2.18776 |
| meeting_standard   | kd50     | 50000 | 0.79236 | 0.94708 | 2.01644 |
| meeting_standard   | full     | 50000 | 0.79612 | 0.94974 | 2.79709 |
| meeting_standard   | forced_0 | 50000 | 0.73548 | 0.91966 | 1.28262 |
| meeting_standard   | forced_1 | 50000 | 0.78768 | 0.94474 | 2.38225 |
| meeting_standard   | forced_2 | 50000 | 0.80266 | 0.95154 | 3.48999 |
| meeting_standard   | forced_3 | 50000 | 0.8067  | 0.95352 | 4.64198 |
| meeting_standard   | forced_4 | 50000 | 0.80734 | 0.95464 | 5.83823 |
| meeting_correction | economy  | 50000 | 0.78058 | 0.94086 | 1.64867 |
| meeting_correction | balanced | 50000 | 0.79528 | 0.94854 | 2.0118  |
| meeting_correction | accuracy | 50000 | 0.7984  | 0.94966 | 2.18935 |
| meeting_correction | kd50     | 50000 | 0.792   | 0.94766 | 2.01741 |
| meeting_correction | full     | 50000 | 0.79624 | 0.9497  | 2.79909 |
| meeting_correction | forced_0 | 50000 | 0.73538 | 0.91982 | 1.28262 |
| meeting_correction | forced_1 | 50000 | 0.7878  | 0.94476 | 2.38225 |
| meeting_correction | forced_2 | 50000 | 0.80236 | 0.95236 | 3.48999 |
| meeting_correction | forced_3 | 50000 | 0.80714 | 0.95392 | 4.64198 |
| meeting_correction | forced_4 | 50000 | 0.80774 | 0.95468 | 5.83823 |

## Paired exploratory comparison

| policy   |   delta_pp | ci                             |   wins |   losses |   mcnemar_two_sided |   p_superiority |   p_noninferiority |
|:---------|-----------:|:-------------------------------|-------:|---------:|--------------------:|----------------:|-------------------:|
| economy  |     -0.04  | [-0.148, 0.066]                |    359 |      379 |           0.484328  |       0.780234  |        0.134732    |
| balanced |      0.032 | [-0.07200000000000001, 0.132]  |    344 |      328 |           0.562866  |       0.281433  |        0.00544991  |
| accuracy |      0.088 | [-0.010049999999999955, 0.186] |    339 |      295 |           0.0876032 |       0.0438016 |        9.46007e-05 |
| kd50     |     -0.036 | [-0.124, 0.052]                |    252 |      270 |           0.456867  |       0.797173  |        0.0806705   |
| full     |      0.012 | [-0.058, 0.082]                |    161 |      155 |           0.778554  |       0.389277  |        0.000816223 |
| forced_0 |     -0.01  | [-0.08, 0.058]                 |    155 |      160 |           0.821732  |       0.632312  |        0.00561683  |
| forced_1 |      0.012 | [-0.104, 0.128]                |    447 |      441 |           0.866761  |       0.433381  |        0.0301102   |
| forced_2 |     -0.03  | [-0.124, 0.06]                 |    268 |      283 |           0.550934  |       0.752244  |        0.0679785   |
| forced_3 |      0.044 | [-0.034, 0.122]                |    206 |      184 |           0.287598  |       0.143799  |        0.000133379 |
| forced_4 |      0.04  | [-0.027999999999999997, 0.108] |    159 |      139 |           0.271025  |       0.135513  |        2.51046e-05 |