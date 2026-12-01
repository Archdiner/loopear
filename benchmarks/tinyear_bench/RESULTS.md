# TinyEar bench v2

CPU only. No training and no sealed audio. Each baseline keeps its native hop, then a causal hold maps completed frames onto a shared 20 ms grid.

A comparison gate passes when the 95% recording-grouped bootstrap interval of run5 minus the other score lies entirely above zero.

## Gates

| gate | result | detail |
| --- | --- | --- |
| silent NCE run5_attn_slots > 4.290 | PASS | silent NCE 4.6094 |
| silent NCE run1_attn > 4.290 | PASS | silent NCE 4.6307 |
| track1 run5 beats spectral subtraction on R@FPR5 | FAIL | 0.0400 [-0.1807, 0.2286] |
| track1 run5 beats run1_attn on R@FPR5 | FAIL | run1 is scored; paired interval was not recomputed because run5 was not rerun |
| track3 run5 beats run1 on same-class overlap | FAIL | run1 is scored; paired interval was not recomputed because run5 was not rerun |
| track3 run5 beats run1 on 2-to-3 entry | FAIL | run1 is scored; paired interval was not recomputed because run5 was not rerun |

## Models

- run5_attn_slots: scored silent NCE 4.6094
- run1_attn: scored silent NCE 4.6307
- silero_vad_v6: skipped silero_vad is not installed
- ten_vad: skipped ten_vad is not installed
- firered_vad: skipped fireredvad is not installed
- mobilenet_v3: skipped efficientat and yamnet are not installed

## Track 1, ego wake-up

Mechanical beds, with speech, claps, knocks, and alarms mixed at the listed SNRs. Half the trials are bed-only. Unsupervised scores are spectral-subtraction flux, or the max Mahalanobis slot jump against the calibration covariance. R@FPR is the highest recall whose false-positive rate does not exceed the target, so a tie in the scores can make the operating point stricter than 5% or 1%. Probe and k-NN vectors are pooled on the same 0.6 s span for positive and negative trials. Positives 175, negatives 175, recording groups 51.

| model | readout | R@FPR5 | R@FPR1 | pAUC |
| --- | --- | ---: | ---: | ---: |
| spectral_subtraction_flux | unsup | 0.0686 [0.0187, 0.3539] | 0.0686 [0.0176, 0.2464] | 0.5115 [0.4859, 0.6313] |
| spectral_subtraction_flux | probe_mean | 0.1429 [0.0451, 0.3500] | 0.0857 [0.0343, 0.2400] | 0.5472 [0.5012, 0.6419] |
| spectral_subtraction_flux | probe_max | 0.1600 [0.0483, 0.3950] | 0.0914 [0.0333, 0.3081] | 0.5476 [0.5066, 0.6635] |
| spectral_subtraction_flux | knn | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.4986 [0.4926, 0.5110] |
| run5_attn_slots | unsup | 0.1086 [0.0500, 0.3001] | 0.1086 [0.0529, 0.2970] | 0.5334 [0.5034, 0.6371] |
| run5_attn_slots | probe_mean | 0.4114 [0.1312, 0.6118] | 0.1886 [0.0967, 0.5188] | 0.6567 [0.5571, 0.7755] |
| run5_attn_slots | probe_max | 0.4286 [0.2432, 0.6629] | 0.3086 [0.2051, 0.5897] | 0.7005 [0.6085, 0.8037] |
| run5_attn_slots | knn | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.5414 [0.5061, 0.7238] |
| run1_attn | unsup | 0.2286 [0.1473, 0.3704] | 0.2286 [0.1459, 0.3742] | 0.5970 [0.5510, 0.6707] |
| run1_attn | probe_mean | 0.3943 [0.2270, 0.5796] | 0.3143 [0.2105, 0.5284] | 0.6692 [0.5968, 0.7714] |
| run1_attn | probe_max | 0.2971 [0.2057, 0.5936] | 0.2971 [0.2062, 0.5451] | 0.6378 [0.5838, 0.7646] |
| run1_attn | knn | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.5166 [0.4975, 0.5976] |

| model | onset latency s | hit rate |
| --- | ---: | ---: |
| spectral_subtraction_flux | 0.1800 | 0.0686 |
| run5_attn_slots | 0.4600 | 0.1314 |
| run1_attn | 0.0600 | 0.3429 |

## Track 2, cough and breath

Cough and breath are low-pass filtered before the mix. The 8000 Hz condition is a 4th-order causal Butterworth. At 16 kHz its normalized cutoff is capped at 0.99, which is 7920 Hz.

Recording counts: {"cough": {"train": 0, "test": 1}, "breath": {"train": 8, "test": 8}, "speech": {"train": 10, "test": 10}}

| condition | model | Se@Sp95 | macro AP | k-NN AP | ECE | speech FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1500Hz_0dB | spectral_subtraction_flux | 0.1183 | 0.1152 | 0.0603 | 0.4086 | 0.1470 |
| 1500Hz_0dB | run5_attn_slots | 0.1004 | 0.0915 | 0.1895 | 0.0811 | 0.1004 |
| 1500Hz_0dB | run1_attn | 0.1756 | 0.1335 | 0.3065 | 0.1542 | 0.1541 |
| 1500Hz_-5dB | spectral_subtraction_flux | 0.0968 | 0.0916 | 0.0576 | 0.4024 | 0.1004 |
| 1500Hz_-5dB | run5_attn_slots | 0.0932 | 0.0792 | 0.1549 | 0.1393 | 0.0717 |
| 1500Hz_-5dB | run1_attn | 0.1541 | 0.1129 | 0.2268 | 0.1579 | 0.1254 |
| 1500Hz_-10dB | spectral_subtraction_flux | 0.0896 | 0.0748 | 0.0607 | 0.3884 | 0.0860 |
| 1500Hz_-10dB | run5_attn_slots | 0.0358 | 0.0621 | 0.1662 | 0.1664 | 0.0358 |
| 1500Hz_-10dB | run1_attn | 0.0681 | 0.0927 | 0.1000 | 0.1696 | 0.0609 |
| 8000Hz_0dB | spectral_subtraction_flux | 0.1290 | 0.1197 | 0.0605 | 0.4138 | 0.1720 |
| 8000Hz_0dB | run5_attn_slots | 0.0502 | 0.0738 | 0.2801 | 0.0918 | 0.0645 |
| 8000Hz_0dB | run1_attn | 0.1398 | 0.1538 | 0.2355 | 0.1428 | 0.1541 |
| 8000Hz_-5dB | spectral_subtraction_flux | 0.1075 | 0.0913 | 0.0641 | 0.4008 | 0.1326 |
| 8000Hz_-5dB | run5_attn_slots | 0.0573 | 0.0703 | 0.1997 | 0.1715 | 0.0645 |
| 8000Hz_-5dB | run1_attn | 0.1470 | 0.1506 | 0.1725 | 0.1444 | 0.1111 |
| 8000Hz_-10dB | spectral_subtraction_flux | 0.0932 | 0.0783 | 0.0647 | 0.3756 | 0.1004 |
| 8000Hz_-10dB | run5_attn_slots | 0.0645 | 0.0752 | 0.1305 | 0.2096 | 0.0215 |
| 8000Hz_-10dB | run1_attn | 0.1685 | 0.0990 | 0.1471 | 0.1260 | 0.0753 |

## Track 3, STARSS23 counts

Channel 0, causal resample to 16 kHz. Labels come from labels/train and labels/valid. The occupancy threshold is the 99th percentile of the mechanical-bed calibration, not a fit on STARSS labels. A model that stays at count 0 therefore has a low K=0 false-trigger rate and almost no 2-to-3 recall.

| model | exact | MAE | K=0 false trigger | same-class AUROC | 2-to-3 recall | probe AUROC | k-NN AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| spectral_subtraction_flux | 0.1806 | 1.0106 | 0.0000 | 0.5187 [0.4242, 0.6043] | 0.0000 | 0.5193 | 0.4733 |
| run5_attn_slots | 0.1847 | 1.0056 | 0.0077 | 0.4595 [0.3900, 0.5109] | 0.0000 | 0.6336 | 0.5292 |
| run1_attn | 0.1857 | 1.0037 | 0.0085 | 0.4554 [0.4159, 0.5054] | 0.0000 | 0.6138 | 0.4912 |

| model | count | support | recall |
| --- | --- | ---: | ---: |
| spectral_subtraction_flux | 0 | 4815 | 1.0000 |
| spectral_subtraction_flux | 1 | 17115 | 0.0000 |
| spectral_subtraction_flux | 2 | 4371 | 0.0000 |
| spectral_subtraction_flux | 3 | 363 | 0.0000 |
| spectral_subtraction_flux | 4+ | 0 | — |
| run5_attn_slots | 0 | 4815 | 0.9923 |
| run5_attn_slots | 1 | 17115 | 0.0081 |
| run5_attn_slots | 2 | 4371 | 0.0018 |
| run5_attn_slots | 3 | 363 | 0.0028 |
| run5_attn_slots | 4+ | 0 | — |
| run1_attn | 0 | 4815 | 0.9915 |
| run1_attn | 1 | 17115 | 0.0103 |
| run1_attn | 2 | 4371 | 0.0000 |
| run1_attn | 3 | 363 | 0.0000 |
| run1_attn | 4+ | 0 | — |

## Track 4, cost

| model | params | FP32 kB | INT8 kB | MMACs/s | native hop s |
| --- | ---: | ---: | ---: | ---: | ---: |
| spectral_subtraction_flux | 0 | 0.0000 | 0.0000 | — | 0.0200 |
| run5_attn_slots | 724992 | 2832.0000 | 708.0000 | 125.4338 | 0.0400 |
| run1_attn | 677856 | 2647.8750 | 661.9688 | 112.7364 | 0.0400 |

| model | 10 ms | 16 ms | 20 ms | 32 ms | 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| spectral_subtraction_flux | 0.0020 | 0.0012 | 0.0010 | 0.0006 | — |
| run5_attn_slots | — | — | — | — | 0.0135 |
| run1_attn | — | — | — | — | 0.0063 |

- spectral_subtraction_flux long stream 600.0 s: wall 0.4470 s, RSS 1093.1719 MB, peak 1322.3906 MB
- run5_attn_slots long stream 600.0 s: wall 8.0231 s, RSS 1093.1875 MB, peak 1322.3906 MB
- run5_attn_slots slot cosine minute-1 0.0836, minute-10 0.2376, drift 0.1540, same-slot -0.0472
- run5_attn_slots FP32 vs INT8: {"status": "ok", "method": "weight_roundtrip", "mae": 0.36714454247942474, "corr": 0.9980476180749079, "n": 99}
- run1_attn long stream 600.0 s: wall 4.0590 s, RSS 962.7070 MB, peak 1300.0039 MB
- run1_attn FP32 vs INT8: {"status": "ok", "method": "dynamic_linear", "mae": 0.4525512273737192, "corr": 0.9910485855871776, "n": 99}
- Peak MB is the process VmHWM when that 600 s stream ends, so it includes memory from the earlier tracks.

## Phase 2

- ego_real: skipped data/external/ego_real is absent
- ncstate_cough: skipped data/external/ncstate_cough is absent

Elapsed 347.777 s. Seed 42.
