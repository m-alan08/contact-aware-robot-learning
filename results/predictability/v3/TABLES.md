# Predictability v3 (unique GelSight updates, physical time, dynamic targets)

Effective GelSight rate (updates/s): chip 10.06 (range 9.95-10.20); wipe 10.18 (range 10.10-10.28)

Primary family (dD, h = 0.3 s, L = 0.5 s), Holm-adjusted over 8 contrasts:

- chip: Q1 AR-lin vs zero (skill): p_holm = 0.3828
- chip: Q2 VPA vs zero (skill): p_holm = 0.7812
- chip: Q3 VPA+H vs VPA (nMSE reduction): p_holm = 0.0625
- chip: Q4 VPA+H vs AR-lin (nMSE reduction): p_holm = 0.5156
- wipe: Q1 AR-lin vs zero (skill): p_holm = 1.0000
- wipe: Q2 VPA vs zero (skill): p_holm = 1.0000
- wipe: Q3 VPA+H vs VPA (nMSE reduction): p_holm = 1.0000
- wipe: Q4 VPA+H vs AR-lin (nMSE reduction): p_holm = 1.0000

## chip dD (h 0.3 s, L 0.5 s)

| model | skill vs zero change (mean) | nMSE (mean) |
|---|---|---|
| AR-lin | +0.110 | 0.890 |
| AR-nl | +0.080 | 0.920 |
| VPA | +0.076 | 0.924 |
| VPA+H | +0.194 | 0.806 |
| VPA+H-nl | +0.343 | 0.657 |

- Q1 AR-lin vs zero (skill): +0.110 [+0.032, +0.160], dz +1.01, 7/8 pos, p 0.0547
- Q2 VPA vs zero (skill): +0.076 [-0.005, +0.165], dz +0.58, 7/8 pos, p 0.1562
- Q3 VPA+H vs VPA (nMSE reduction): +0.118 [+0.050, +0.212], dz +0.89, 8/8 pos, p 0.0078
- Q4 VPA+H vs AR-lin (nMSE reduction): +0.085 [+0.010, +0.159], dz +0.73, 7/8 pos, p 0.0859
- AR-nl vs AR-lin (nMSE reduction): -0.030 [-0.106, +0.047], dz -0.25, 2/8 pos, p 0.4922
- VPA+H-nl vs VPA+H (nMSE reduction): +0.148 [+0.054, +0.250], dz +0.95, 7/8 pos, p 0.0312

## chip dPC (h 0.3 s, L 0.5 s)

| model | skill vs zero change (mean) | nMSE (mean) |
|---|---|---|
| AR-lin | +0.085 | 0.915 |
| AR-nl | -0.366 | 1.366 |
| VPA | -0.193 | 1.193 |
| VPA+H | -0.055 | 1.055 |
| VPA+H-nl | -0.358 | 1.358 |

- Q1 AR-lin vs zero (skill): +0.085 [+0.047, +0.117], dz +1.56, 6/8 pos, p 0.0312
- Q2 VPA vs zero (skill): -0.193 [-0.363, -0.031], dz -0.75, 3/8 pos, p 0.0859
- Q3 VPA+H vs VPA (nMSE reduction): +0.138 [+0.074, +0.197], dz +1.42, 7/8 pos, p 0.0156
- Q4 VPA+H vs AR-lin (nMSE reduction): -0.140 [-0.322, +0.012], dz -0.55, 3/8 pos, p 0.1562
- AR-nl vs AR-lin (nMSE reduction): -0.451 [-0.646, -0.240], dz -1.43, 1/8 pos, p 0.0156
- VPA+H-nl vs VPA+H (nMSE reduction): -0.303 [-0.746, +0.011], dz -0.52, 2/8 pos, p 0.1484

## chip trans (h 0.3 s, L 0.5 s)

| model | skill vs zero change (mean) | nMSE (mean) |
|---|---|---|
| AR-lin | +0.097 | 0.997 |
| AR-nl | +0.163 | 0.925 |
| VPA | +0.226 | 0.856 |
| VPA+H | +0.186 | 0.900 |
| VPA+H-nl | +0.387 | 0.679 |

- Q1 AR-lin vs zero (skill): +0.097 [+0.086, +0.108], dz +5.63, 8/8 pos, p 0.0078
- Q2 VPA vs zero (skill): +0.226 [+0.120, +0.329], dz +1.36, 7/8 pos, p 0.0156
- Q3 VPA+H vs VPA (nMSE reduction): -0.044 [-0.121, +0.018], dz -0.40, 4/8 pos, p 0.3672
- Q4 VPA+H vs AR-lin (nMSE reduction): +0.098 [-0.031, +0.217], dz +0.50, 6/8 pos, p 0.1875
- AR-nl vs AR-lin (nMSE reduction): +0.072 [-0.029, +0.179], dz +0.45, 4/8 pos, p 0.2500
- VPA+H-nl vs VPA+H (nMSE reduction): +0.221 [+0.102, +0.374], dz +1.05, 7/8 pos, p 0.0156
- AUROC VPA+H vs VPA: +0.038 [+0.020, +0.058], dz +1.30, 7/8 pos, p 0.0156

## wipe dD (h 0.3 s, L 0.5 s)

| model | skill vs zero change (mean) | nMSE (mean) |
|---|---|---|
| AR-lin | -1.184 | 2.216 |
| AR-nl | -0.754 | 1.777 |
| VPA | -0.893 | 1.910 |
| VPA+H | -0.647 | 1.668 |
| VPA+H-nl | -0.102 | 1.115 |

- Q1 AR-lin vs zero (skill): -1.184 [-4.118, +0.321], dz -0.29, 7/8 pos, p 1.0000
- Q2 VPA vs zero (skill): -0.893 [-3.138, +0.285], dz -0.28, 6/8 pos, p 0.9922
- Q3 VPA+H vs VPA (nMSE reduction): +0.241 [-2.069, +2.667], dz +0.07, 5/8 pos, p 0.5312
- Q4 VPA+H vs AR-lin (nMSE reduction): +0.548 [-0.678, +2.229], dz +0.25, 6/8 pos, p 0.5156
- AR-nl vs AR-lin (nMSE reduction): +0.439 [-0.267, +1.648], dz +0.27, 4/8 pos, p 0.8906
- VPA+H-nl vs VPA+H (nMSE reduction): +0.553 [+0.008, +1.309], dz +0.55, 6/8 pos, p 0.1250

## wipe dPC (h 0.3 s, L 0.5 s)

| model | skill vs zero change (mean) | nMSE (mean) |
|---|---|---|
| AR-lin | +0.136 | 0.867 |
| AR-nl | -0.400 | 1.405 |
| VPA | -0.046 | 1.051 |
| VPA+H | +0.148 | 0.855 |
| VPA+H-nl | -0.012 | 1.016 |

- Q1 AR-lin vs zero (skill): +0.136 [+0.048, +0.215], dz +1.04, 6/8 pos, p 0.0391
- Q2 VPA vs zero (skill): -0.046 [-0.447, +0.193], dz -0.08, 6/8 pos, p 0.9922
- Q3 VPA+H vs VPA (nMSE reduction): +0.196 [-0.099, +0.543], dz +0.41, 7/8 pos, p 0.3359
- Q4 VPA+H vs AR-lin (nMSE reduction): +0.012 [-0.100, +0.104], dz +0.08, 6/8 pos, p 0.8281
- AR-nl vs AR-lin (nMSE reduction): -0.538 [-1.145, -0.084], dz -0.63, 2/8 pos, p 0.0703
- VPA+H-nl vs VPA+H (nMSE reduction): -0.161 [-0.381, -0.004], dz -0.53, 3/8 pos, p 0.1406

## wipe trans (h 0.3 s, L 0.5 s)

| model | skill vs zero change (mean) | nMSE (mean) |
|---|---|---|
| AR-lin | -5255713408.924 | 5255713409.984 |
| AR-nl | -9813239787.503 | 9813239788.572 |
| VPA | -1171445756.157 | 1171445757.225 |
| VPA+H | -1054618795.763 | 1054618796.828 |
| VPA+H-nl | -2169155975.479 | 2169155976.547 |

- Q1 AR-lin vs zero (skill): -5255713408.924 [-13775920038.399, -226776751.125], dz -0.44, 5/8 pos, p 0.2500
- Q2 VPA vs zero (skill): -1171445756.157 [-2342891512.406, -248968154.236], dz -0.69, 4/8 pos, p 0.1484
- Q3 VPA+H vs VPA (nMSE reduction): +116826960.397 [+24910035.609, +233653920.749], dz +0.68, 8/8 pos, p 0.0078
- Q4 VPA+H vs AR-lin (nMSE reduction): +4201094613.156 [-438419453.555, +12492394731.719], dz +0.37, 3/8 pos, p 0.4766
- AR-nl vs AR-lin (nMSE reduction): -4557526378.589 [-16102293274.018, +2176807436.000], dz -0.29, 5/8 pos, p 0.8984
- VPA+H-nl vs VPA+H (nMSE reduction): -1114537179.719 [-2503704288.553, -143085676.280], dz -0.57, 3/8 pos, p 0.2031
- AUROC VPA+H vs VPA: +0.033 [-0.008, +0.080], dz +0.60, 3/5 pos, p 0.3750