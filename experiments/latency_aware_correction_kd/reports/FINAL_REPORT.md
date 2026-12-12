# Full ImageNet-1K final report

Single seed; previously exposed validation; train holdout may have been seen in original pretraining. Specialized KD is not native shared-weight KD. RTX UNVERIFIED. Test accuracy unavailable.

## Status

| phase                    | status   | counts                                                  | source                                                                                      |          images |   predictions |   validation |   steps |   epochs |   images_per_model |   blocks |
|:-------------------------|:---------|:--------------------------------------------------------|:--------------------------------------------------------------------------------------------|----------------:|--------------:|-------------:|--------:|---------:|-------------------:|---------:|
| environment              | PASS     | nan                                                     | nan                                                                                         |   nan           | nan           |          nan |     nan |      nan |                nan |      nan |
| model                    | PASS     | nan                                                     | nan                                                                                         |   nan           | nan           |          nan |     nan |      nan |                nan |      nan |
| gpu_smoke                | PASS     | nan                                                     | nan                                                                                         |   nan           | nan           |          nan |     nan |      nan |                nan |      nan |
| statistics_unit_tests    | PASS     | nan                                                     | nan                                                                                         |   nan           | nan           |          nan |     nan |      nan |                nan |      nan |
| old_candidates           | PASS     | nan                                                     | nan                                                                                         |   nan           | nan           |          nan |     nan |      nan |                nan |      nan |
| full_dataset             | PASS     | {'train': 1281167, 'validation': 50000, 'test': 100000} | https://huggingface.co/datasets/ILSVRC/imagenet-1k@49e2ee26f3810fb5a7536bbf732a7b07389a47b5 |   nan           | nan           |          nan |     nan |      nan |                nan |      nan |
| baseline_full_cache      | PASS     | nan                                                     | nan                                                                                         |     1.43117e+06 |   7.15584e+06 |          nan |     nan |      nan |                nan |      nan |
| baseline_routing         | PASS     | nan                                                     | nan                                                                                         |   nan           | nan           |          nan |     nan |      nan |                nan |      nan |
| meeting_standard_pilot   | PASS     | nan                                                     | nan                                                                                         | 16000           | nan           |        50000 |     nan |      nan |                nan |      nan |
| meeting_standard         | PASS     | nan                                                     | nan                                                                                         |   nan           | nan           |          nan |    1000 |        1 |                nan |      nan |
| meeting_correction_pilot | PASS     | nan                                                     | nan                                                                                         | 16000           | nan           |        50000 |     nan |      nan |                nan |      nan |
| meeting_correction       | PASS     | nan                                                     | nan                                                                                         |   nan           | nan           |          nan |    1000 |        1 |                nan |      nan |
| meeting_pilot            | PASS     | nan                                                     | nan                                                                                         |   nan           | nan           |        50000 |     nan |      nan |              16000 |      nan |
| meeting_validation_12a   | PASS     | nan                                                     | nan                                                                                         |   200           | nan           |        50000 |     nan |      nan |                nan |        4 |

## baseline

|   group | policy             |     n |    top1 |    top5 |    gmac | routes                          |   corrections |   new_errors |
|--------:|:-------------------|------:|--------:|--------:|--------:|:--------------------------------|--------------:|-------------:|
|       3 | economy            | 50000 | 0.78408 | 0.94308 | 1.68001 | [31931, 18069, 0, 0, 0]         |          3634 |         1181 |
|       3 | balanced           | 50000 | 0.80002 | 0.94972 | 2.07129 | [27468, 9301, 13231, 0, 0]      |          4426 |         1176 |
|       3 | accuracy           | 50000 | 0.80418 | 0.95106 | 2.26512 | [26188, 8706, 9718, 5388, 0]    |          4637 |         1179 |
|       3 | kd50               | 50000 | 0.79652 | 0.9496  | 2.08032 | [31931, 0, 18069, 0, 0]         |          4013 |          938 |
|       3 | full               | 50000 | 0.80042 | 0.9514  | 2.92893 | [31931, 0, 0, 0, 18069]         |          4161 |          891 |
|       3 | forced_0           | 50000 | 0.73502 | 0.92032 | 1.28262 | [50000, 0, 0, 0, 0]             |             0 |            0 |
|       3 | forced_1           | 50000 | 0.79136 | 0.94608 | 2.38225 | [0, 50000, 0, 0, 0]             |          4368 |         1551 |
|       3 | forced_2           | 50000 | 0.80666 | 0.9537  | 3.48999 | [0, 0, 50000, 0, 0]             |          4804 |         1222 |
|       3 | forced_3           | 50000 | 0.8104  | 0.95482 | 4.64198 | [0, 0, 0, 50000, 0]             |          4930 |         1161 |
|       3 | forced_4           | 50000 | 0.81094 | 0.95564 | 5.83823 | [0, 0, 0, 0, 50000]             |          4963 |         1167 |
|       3 | gmac_economy_A     | 50000 | 0.78408 | 0.94308 | 1.68001 | [31931, 18069, 0, 0, 0]         |          3634 |         1181 |
|       3 | gmac_economy_B     | 50000 | 0.78408 | 0.94308 | 1.68001 | [31931, 18069, 0, 0, 0]         |          3634 |         1181 |
|       3 | eager_economy_A    | 50000 | 0.78976 | 0.94868 | 2.48813 | [36769, 0, 0, 0, 13231]         |          3416 |          679 |
|       3 | eager_economy_B    | 50000 | 0.80042 | 0.95128 | 2.81318 | [31931, 0, 0, 4838, 13231]      |          4164 |          894 |
|       3 | graph_economy_A    | 50000 | 0.78376 | 0.94504 | 1.72608 | [33922, 12022, 4056, 0, 0]      |          3460 |         1023 |
|       3 | graph_economy_B    | 50000 | 0.78408 | 0.94404 | 1.71648 | [32933, 14935, 1892, 0, 240]    |          3560 |         1107 |
|       3 | gmac_balanced_A    | 50000 | 0.7997  | 0.94948 | 2.04484 | [26188, 13158, 10601, 0, 53]    |          4492 |         1258 |
|       3 | gmac_balanced_B    | 50000 | 0.80008 | 0.9497  | 2.06274 | [26188, 12350, 11409, 0, 53]    |          4503 |         1250 |
|       3 | eager_balanced_A   | 50000 | 0.80046 | 0.9513  | 2.85804 | [31931, 0, 0, 2963, 15106]      |          4163 |          891 |
|       3 | eager_balanced_B   | 50000 | 0.8068  | 0.95268 | 3.11303 | [27468, 0, 0, 9301, 13231]      |          4641 |         1052 |
|       3 | graph_balanced_A   | 50000 | 0.80022 | 0.94996 | 2.10618 | [28635, 6259, 14530, 336, 240]  |          4361 |         1101 |
|       3 | graph_balanced_B   | 50000 | 0.8002  | 0.95002 | 2.11198 | [28635, 6259, 14084, 969, 53]   |          4362 |         1103 |
|       3 | gmac_accuracy_A    | 50000 | 0.80254 | 0.95052 | 2.19239 | [24921, 9973, 14084, 1022, 0]   |          4635 |         1259 |
|       3 | gmac_accuracy_B    | 50000 | 0.80276 | 0.95094 | 2.24246 | [22702, 12192, 14084, 969, 53]  |          4674 |         1287 |
|       3 | eager_accuracy_A   | 50000 | 0.80338 | 0.95212 | 3.12618 | [29766, 0, 0, 0, 20234]         |          4396 |          978 |
|       3 | eager_accuracy_B   | 50000 | 0.8086  | 0.95296 | 3.16954 | [26188, 0, 1280, 9301, 13231]   |          4770 |         1091 |
|       3 | graph_accuracy_A   | 50000 | 0.8029  | 0.9509  | 2.22175 | [26188, 6745, 16045, 446, 576]  |          4592 |         1198 |
|       3 | graph_accuracy_B   | 50000 | 0.80342 | 0.95092 | 2.23929 | [26188, 6745, 14935, 1892, 240] |          4613 |         1193 |
|       3 | old_eager_accuracy | 50000 | 0.8069  | 0.95268 | 3.05138 | [27468, 0, 0, 11878, 10654]     |          4642 |         1048 |
|       3 | old_graph_economy  | 50000 | 0.7851  | 0.94644 | 1.81086 | [36769, 2577, 10601, 53, 0]     |          3245 |          741 |

## Limitations

No independent RTX run, no multi-seed or long ablation. HF validation uses source ClassLabel indices; independent WNID mapping not established. Old local validation mapping remains historical. Exact-byte duplicate audit does not detect near duplicates. Latency excludes image decoding and host-to-device transfer. No official Test labels.