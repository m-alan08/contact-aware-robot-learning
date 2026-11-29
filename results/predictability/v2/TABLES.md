# Predictability v2: results tables

Episode-level means over 8 held-out episodes per task (LOEO), 95% episode-bootstrap CIs.
Skill vs persistence > 0 means the model beats 'touch stays as it is'; R2 is whole-episode, held-out.

## chip|D|current

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | -0.21 [-1.10, +0.43] | +1.00 [+0.72, +1.34] | +0.11 [-0.34, +0.49] | -57.19 [-92.30, -29.75] |
| ridge V+P+H | +0.97 [+0.96, +0.98] | +0.16 [+0.13, +0.20] | +0.98 [+0.97, +0.98] | -0.43 [-0.88, -0.06] |
| ridge H | +0.98 [+0.98, +0.98] | +0.14 [+0.13, +0.15] | +0.98 [+0.98, +0.99] | +0.03 [+0.01, +0.05] |
| hgb V+P | +0.18 [-0.60, +0.69] | +0.79 [+0.54, +1.12] | +0.42 [+0.05, +0.71] | -37.08 [-67.15, -16.28] |
| hgb V+P+H | +0.92 [+0.84, +0.97] | +0.23 [+0.16, +0.35] | +0.94 [+0.86, +0.98] | -2.67 [-6.56, -0.42] |
| hgb H | +0.94 [+0.86, +0.98] | +0.21 [+0.15, +0.32] | +0.95 [+0.88, +0.98] | -2.06 [-5.47, -0.26] |

Incremental history (ridge): normalised-MSE reduction +1.18 [+0.54, +2.06], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.856 (n=8, p=0.008); pre +3.161 (n=8, p=0.008); onset +1.732 (n=8, p=0.008); sustained +1.306 (n=8, p=0.008); loss +0.864 (n=8, p=0.008)
  - by phase (proprio labels): free +0.597 (n=8, p=0.008); pre +0.979 (n=8, p=0.008); onset +5.252 (n=5, p=0.062); sustained +1.812 (n=8, p=0.008); loss +0.873 (n=8, p=0.016); recovery +1.195 (n=3, p=0.250)

Incremental history (hgb): normalised-MSE reduction +0.75 [+0.23, +1.54], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.130 (n=8, p=0.008); pre +3.032 (n=8, p=0.039); onset +3.075 (n=8, p=0.008); sustained +1.086 (n=8, p=0.008); loss +0.629 (n=8, p=0.016)
  - by phase (proprio labels): free +0.025 (n=8, p=0.023); pre +0.070 (n=8, p=0.008); onset +2.381 (n=5, p=0.062); sustained +1.771 (n=8, p=0.008); loss +0.690 (n=8, p=0.008); recovery +1.050 (n=3, p=0.250)

## chip|D|future

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | -0.16 [-0.92, +0.42] | +0.99 [+0.72, +1.30] | +0.12 [-0.29, +0.48] | -3.59 [-6.50, -1.29] |
| ridge V+P+H | +0.68 [+0.60, +0.75] | +0.56 [+0.49, +0.63] | +0.73 [+0.68, +0.78] | -0.27 [-0.60, +0.01] |
| ridge H | +0.78 [+0.75, +0.81] | +0.47 [+0.44, +0.50] | +0.81 [+0.79, +0.83] | +0.14 [+0.09, +0.18] |
| hgb V+P | +0.51 [+0.36, +0.67] | +0.68 [+0.57, +0.79] | +0.60 [+0.48, +0.70] | -0.90 [-1.43, -0.38] |
| hgb V+P+H | +0.76 [+0.66, +0.83] | +0.48 [+0.41, +0.57] | +0.79 [+0.71, +0.86] | +0.09 [-0.18, +0.29] |
| hgb H | +0.69 [+0.60, +0.78] | +0.55 [+0.47, +0.63] | +0.74 [+0.68, +0.80] | -0.20 [-0.48, +0.07] |

Incremental history (ridge): normalised-MSE reduction +0.84 [+0.32, +1.52], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.640 (n=8, p=0.055); pre +2.593 (n=8, p=0.008); onset +0.983 (n=8, p=0.461); sustained +0.855 (n=8, p=0.008); loss +0.608 (n=8, p=0.016)
  - by phase (proprio labels): free +0.548 (n=8, p=0.039); pre +0.472 (n=8, p=0.008); onset +2.783 (n=5, p=0.125); sustained +1.271 (n=8, p=0.008); loss +0.489 (n=8, p=0.062); recovery +0.525 (n=3, p=0.250)

Incremental history (hgb): normalised-MSE reduction +0.25 [+0.11, +0.40], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.039 (n=8, p=0.484); pre +0.435 (n=8, p=0.211); onset +0.676 (n=8, p=0.031); sustained +0.494 (n=8, p=0.016); loss +0.393 (n=8, p=0.031)
  - by phase (proprio labels): free +0.031 (n=8, p=0.477); pre -0.007 (n=8, p=0.578); onset +0.522 (n=5, p=0.188); sustained +0.509 (n=8, p=0.008); loss +0.450 (n=8, p=0.031); recovery +1.264 (n=3, p=0.250)

## chip|C|current

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | -0.00 [-0.03, +0.02] | +1.00 [+0.99, +1.01] | +0.00 [-0.02, +0.02] | +0.62 [+0.60, +0.63] |
| ridge V+P+H | +0.46 [+0.36, +0.55] | +0.73 [+0.67, +0.80] | +0.46 [+0.36, +0.55] | +0.79 [+0.75, +0.83] |
| ridge H | +0.46 [+0.36, +0.56] | +0.73 [+0.66, +0.79] | +0.47 [+0.36, +0.56] | +0.79 [+0.75, +0.84] |
| hgb V+P | -0.04 [-0.11, +0.02] | +1.02 [+0.99, +1.05] | -0.04 [-0.11, +0.02] | +0.61 [+0.58, +0.63] |
| hgb V+P+H | +0.54 [+0.43, +0.65] | +0.67 [+0.59, +0.75] | +0.55 [+0.43, +0.65] | +0.82 [+0.77, +0.87] |
| hgb H | +0.50 [+0.38, +0.62] | +0.69 [+0.61, +0.78] | +0.51 [+0.39, +0.62] | +0.81 [+0.76, +0.86] |

Incremental history (ridge): normalised-MSE reduction +0.46 [+0.36, +0.55], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.329 (n=8, p=0.008); pre +0.618 (n=8, p=0.008); onset +1.087 (n=8, p=0.008); sustained +0.506 (n=8, p=0.008); loss +0.783 (n=8, p=0.047)
  - by phase (proprio labels): free +0.355 (n=8, p=0.008); pre +0.341 (n=8, p=0.008); onset +0.698 (n=5, p=0.062); sustained +0.565 (n=8, p=0.008); loss +0.362 (n=8, p=0.008); recovery +0.887 (n=3, p=0.250)

Incremental history (hgb): normalised-MSE reduction +0.59 [+0.45, +0.70], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.386 (n=8, p=0.008); pre +0.805 (n=8, p=0.008); onset +1.302 (n=8, p=0.008); sustained +0.705 (n=8, p=0.008); loss +1.048 (n=8, p=0.031)
  - by phase (proprio labels): free +0.432 (n=8, p=0.008); pre +0.595 (n=8, p=0.008); onset +0.638 (n=5, p=0.125); sustained +0.774 (n=8, p=0.008); loss +0.286 (n=8, p=0.070); recovery +1.048 (n=3, p=0.250)

## chip|C|future

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | -0.01 [-0.02, +0.01] | +1.00 [+1.00, +1.01] | -0.00 [-0.01, +0.01] | -0.08 [-0.25, +0.10] |
| ridge V+P+H | +0.30 [+0.22, +0.37] | +0.83 [+0.79, +0.88] | +0.31 [+0.23, +0.38] | +0.28 [+0.23, +0.33] |
| ridge H | +0.30 [+0.21, +0.38] | +0.83 [+0.79, +0.88] | +0.30 [+0.22, +0.38] | +0.28 [+0.23, +0.32] |
| hgb V+P | -0.05 [-0.09, -0.02] | +1.02 [+1.01, +1.04] | -0.04 [-0.08, -0.02] | -0.12 [-0.31, +0.06] |
| hgb V+P+H | +0.30 [+0.23, +0.37] | +0.83 [+0.79, +0.87] | +0.31 [+0.24, +0.38] | +0.28 [+0.20, +0.35] |
| hgb H | +0.32 [+0.24, +0.40] | +0.82 [+0.77, +0.87] | +0.32 [+0.24, +0.41] | +0.30 [+0.23, +0.35] |

Incremental history (ridge): normalised-MSE reduction +0.31 [+0.23, +0.38], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.198 (n=8, p=0.008); pre +0.483 (n=8, p=0.008); onset +0.901 (n=8, p=0.016); sustained +0.367 (n=8, p=0.016); loss +0.267 (n=8, p=0.305)
  - by phase (proprio labels): free +0.209 (n=8, p=0.016); pre +0.210 (n=8, p=0.039); onset +0.442 (n=5, p=0.125); sustained +0.391 (n=8, p=0.016); loss +0.148 (n=8, p=0.281); recovery +0.842 (n=3, p=0.250)

Incremental history (hgb): normalised-MSE reduction +0.35 [+0.28, +0.42], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.214 (n=8, p=0.008); pre +0.490 (n=8, p=0.023); onset +1.072 (n=8, p=0.016); sustained +0.465 (n=8, p=0.008); loss +0.156 (n=8, p=0.805)
  - by phase (proprio labels): free +0.217 (n=8, p=0.008); pre -0.057 (n=8, p=0.781); onset +0.814 (n=5, p=0.062); sustained +0.498 (n=8, p=0.008); loss +0.108 (n=8, p=0.648); recovery +1.065 (n=3, p=0.250)

## chip|PC|current

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | -7.16 [-14.23, -2.39] | +2.54 [+1.78, +3.54] | -2.47 [-5.19, -0.61] | -269.73 [-482.24, -125.57] |
| ridge V+P+H | +0.94 [+0.92, +0.95] | +0.25 [+0.21, +0.28] | +0.97 [+0.96, +0.98] | -1.39 [-2.24, -0.69] |
| ridge H | +0.97 [+0.96, +0.98] | +0.17 [+0.15, +0.19] | +0.99 [+0.98, +0.99] | +0.01 [+0.00, +0.03] |
| hgb V+P | -8.89 [-17.44, -1.94] | +2.63 [+1.54, +3.86] | -3.86 [-8.48, -0.14] | -319.61 [-580.59, -114.71] |
| hgb V+P+H | +0.75 [+0.59, +0.89] | +0.45 [+0.31, +0.61] | +0.86 [+0.75, +0.95] | -8.66 [-15.69, -2.65] |
| hgb H | +0.87 [+0.80, +0.93] | +0.33 [+0.26, +0.42] | +0.93 [+0.88, +0.97] | -4.06 [-7.46, -1.39] |

Incremental history (ridge): normalised-MSE reduction +8.09 [+3.33, +15.16], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +6.482 (n=8, p=0.008); pre +6.502 (n=8, p=0.008); onset +6.564 (n=8, p=0.008); sustained +11.080 (n=8, p=0.008); loss +11.157 (n=8, p=0.008)
  - by phase (proprio labels): free +6.442 (n=8, p=0.008); pre +6.072 (n=8, p=0.008); onset +9.461 (n=5, p=0.062); sustained +10.648 (n=8, p=0.008); loss +11.331 (n=8, p=0.008); recovery +8.090 (n=3, p=0.250)

Incremental history (hgb): normalised-MSE reduction +9.64 [+2.71, +18.22], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +1.481 (n=8, p=0.008); pre +17.962 (n=8, p=0.008); onset +23.598 (n=8, p=0.008); sustained +21.261 (n=8, p=0.008); loss +12.021 (n=8, p=0.016)
  - by phase (proprio labels): free +0.674 (n=8, p=0.016); pre +2.545 (n=8, p=0.008); onset +2.764 (n=5, p=0.062); sustained +22.115 (n=8, p=0.008); loss +15.174 (n=8, p=0.016); recovery +15.371 (n=3, p=0.250)

## chip|PC|future

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | -7.17 [-14.64, -2.32] | +2.53 [+1.77, +3.56] | -2.46 [-5.32, -0.57] | -20.87 [-38.65, -9.25] |
| ridge V+P+H | -0.44 [-1.34, +0.26] | +1.11 [+0.85, +1.44] | +0.37 [+0.02, +0.66] | -2.94 [-5.05, -1.33] |
| ridge H | +0.67 [+0.58, +0.74] | +0.57 [+0.51, +0.64] | +0.83 [+0.74, +0.89] | +0.05 [+0.01, +0.08] |
| hgb V+P | -6.73 [-14.84, -1.61] | +2.37 [+1.56, +3.46] | -2.50 [-5.68, -0.09] | -19.37 [-39.15, -7.43] |
| hgb V+P+H | -1.73 [-4.12, +0.14] | +1.41 [+0.90, +2.04] | -0.39 [-1.67, +0.65] | -5.77 [-11.41, -1.91] |
| hgb H | -0.15 [-0.59, +0.25] | +1.03 [+0.84, +1.23] | +0.44 [+0.14, +0.67] | -2.29 [-3.24, -1.36] |

Incremental history (ridge): normalised-MSE reduction +6.73 [+2.53, +13.33], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +5.808 (n=8, p=0.008); pre +5.270 (n=8, p=0.008); onset +5.233 (n=8, p=0.008); sustained +8.638 (n=8, p=0.008); loss +8.651 (n=8, p=0.008)
  - by phase (proprio labels): free +5.774 (n=8, p=0.008); pre +5.373 (n=8, p=0.008); onset +8.218 (n=5, p=0.062); sustained +8.462 (n=8, p=0.008); loss +8.522 (n=8, p=0.008); recovery +4.520 (n=3, p=0.250)

Incremental history (hgb): normalised-MSE reduction +5.00 [+1.51, +10.88], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.975 (n=8, p=0.016); pre +11.723 (n=8, p=0.094); onset +10.313 (n=8, p=0.242); sustained +10.961 (n=8, p=0.008); loss +5.681 (n=8, p=0.023)
  - by phase (proprio labels): free +0.691 (n=8, p=0.047); pre +0.309 (n=8, p=0.648); onset +3.111 (n=5, p=0.250); sustained +11.535 (n=8, p=0.008); loss +5.406 (n=8, p=0.016); recovery -0.213 (n=3, p=1.000)

## wipe|D|current

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | +0.19 [-0.09, +0.43] | +0.88 [+0.75, +1.02] | +0.33 [+0.14, +0.50] | -33.94 [-60.83, -15.67] |
| ridge V+P+H | +0.96 [+0.95, +0.97] | +0.20 [+0.17, +0.22] | +0.97 [+0.96, +0.97] | -0.26 [-0.48, -0.06] |
| ridge H | +0.97 [+0.96, +0.98] | +0.18 [+0.15, +0.20] | +0.97 [+0.97, +0.98] | +0.03 [+0.00, +0.06] |
| hgb V+P | +0.22 [-0.02, +0.42] | +0.87 [+0.75, +0.99] | +0.36 [+0.22, +0.50] | -32.32 [-58.16, -15.34] |
| hgb V+P+H | +0.96 [+0.94, +0.97] | +0.20 [+0.16, +0.23] | +0.96 [+0.95, +0.98] | -0.28 [-0.59, -0.03] |
| hgb H | +0.96 [+0.95, +0.97] | +0.19 [+0.16, +0.22] | +0.97 [+0.96, +0.98] | -0.14 [-0.37, +0.03] |

Incremental history (ridge): normalised-MSE reduction +0.77 [+0.53, +1.05], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.574 (n=8, p=0.008); pre +1.296 (n=8, p=0.008); onset +0.523 (n=8, p=0.031); sustained +0.752 (n=8, p=0.008)
  - by phase (proprio labels): free +0.732 (n=8, p=0.008); pre +0.795 (n=8, p=0.008); loss +0.959 (n=6, p=0.031); recovery +0.616 (n=3, p=0.250)

Incremental history (hgb): normalised-MSE reduction +0.74 [+0.54, +0.98], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.149 (n=8, p=0.070); pre +0.544 (n=8, p=0.148); onset +1.366 (n=8, p=0.008); sustained +0.791 (n=8, p=0.008)
  - by phase (proprio labels): free +0.605 (n=8, p=0.008); pre +0.926 (n=8, p=0.008); loss +1.004 (n=6, p=0.031); recovery +0.477 (n=3, p=0.250)

## wipe|D|future

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | -0.33 [-0.92, +0.18] | +1.11 [+0.89, +1.34] | -0.11 [-0.69, +0.32] | -3.01 [-5.56, -0.89] |
| ridge V+P+H | +0.32 [+0.13, +0.50] | +0.81 [+0.71, +0.92] | +0.44 [+0.26, +0.59] | -0.93 [-2.00, -0.10] |
| ridge H | +0.63 [+0.55, +0.70] | +0.60 [+0.55, +0.67] | +0.69 [+0.63, +0.76] | +0.11 [-0.08, +0.24] |
| hgb V+P | +0.06 [-0.33, +0.37] | +0.94 [+0.77, +1.12] | +0.26 [+0.04, +0.47] | -1.86 [-4.11, -0.35] |
| hgb V+P+H | +0.57 [+0.45, +0.67] | +0.65 [+0.56, +0.73] | +0.66 [+0.60, +0.72] | -0.17 [-0.89, +0.28] |
| hgb H | +0.51 [+0.38, +0.61] | +0.69 [+0.62, +0.78] | +0.60 [+0.52, +0.69] | -0.17 [-0.42, +0.05] |

Incremental history (ridge): normalised-MSE reduction +0.65 [+0.27, +1.10], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.406 (n=8, p=0.023); pre +0.820 (n=8, p=0.023); onset +0.270 (n=8, p=0.727); sustained +0.698 (n=8, p=0.023); loss -0.028 (n=3, p=1.000)
  - by phase (proprio labels): free +0.620 (n=8, p=0.008); pre +0.640 (n=8, p=0.008); onset -0.029 (n=4, p=0.875); loss +0.840 (n=6, p=0.031); recovery +0.900 (n=3, p=0.250)

Incremental history (hgb): normalised-MSE reduction +0.51 [+0.22, +0.83], 7/8 episodes positive, exact sign-flip p = 0.0234
  - by phase (GelSight labels): free +0.064 (n=8, p=0.453); pre +0.428 (n=8, p=0.164); onset +0.315 (n=8, p=0.469); sustained +0.582 (n=8, p=0.031); loss +0.063 (n=3, p=0.250)
  - by phase (proprio labels): free +0.489 (n=8, p=0.016); pre +0.444 (n=8, p=0.125); onset +0.150 (n=4, p=0.750); loss +0.619 (n=6, p=0.031); recovery +0.895 (n=3, p=0.250)

## wipe|C|current

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | +0.02 [-0.00, +0.04] | +0.99 [+0.98, +1.00] | +0.03 [+0.01, +0.05] | +0.56 [+0.54, +0.57] |
| ridge V+P+H | +0.25 [+0.19, +0.32] | +0.87 [+0.82, +0.90] | +0.25 [+0.20, +0.32] | +0.66 [+0.63, +0.69] |
| ridge H | +0.24 [+0.19, +0.32] | +0.87 [+0.82, +0.90] | +0.25 [+0.19, +0.32] | +0.66 [+0.63, +0.69] |
| hgb V+P | -0.06 [-0.19, +0.05] | +1.03 [+0.97, +1.09] | -0.05 [-0.17, +0.06] | +0.52 [+0.46, +0.57] |
| hgb V+P+H | +0.46 [+0.39, +0.53] | +0.73 [+0.69, +0.78] | +0.46 [+0.39, +0.53] | +0.75 [+0.72, +0.79] |
| hgb H | +0.31 [+0.20, +0.43] | +0.82 [+0.75, +0.89] | +0.32 [+0.21, +0.43] | +0.69 [+0.63, +0.74] |

Incremental history (ridge): normalised-MSE reduction +0.22 [+0.18, +0.29], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free -0.007 (n=8, p=0.500); pre +0.031 (n=8, p=0.273); onset +1.215 (n=8, p=0.008); sustained +0.202 (n=8, p=0.008)
  - by phase (proprio labels): free +0.197 (n=8, p=0.008); pre +0.114 (n=8, p=0.047); loss +0.671 (n=6, p=0.031); recovery -0.344 (n=3, p=0.750)

Incremental history (hgb): normalised-MSE reduction +0.52 [+0.40, +0.63], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.090 (n=8, p=0.008); pre +0.043 (n=8, p=0.836); onset +2.180 (n=8, p=0.008); sustained +0.463 (n=8, p=0.008)
  - by phase (proprio labels): free +0.450 (n=8, p=0.008); pre +0.176 (n=8, p=0.062); loss +0.940 (n=6, p=0.031); recovery +0.940 (n=3, p=0.500)

## wipe|C|future

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | +0.03 [+0.00, +0.05] | +0.99 [+0.97, +1.00] | +0.04 [+0.01, +0.06] | +0.39 [+0.34, +0.43] |
| ridge V+P+H | +0.07 [+0.03, +0.11] | +0.96 [+0.95, +0.99] | +0.08 [+0.04, +0.11] | +0.42 [+0.38, +0.45] |
| ridge H | +0.04 [+0.01, +0.07] | +0.98 [+0.96, +0.99] | +0.05 [+0.02, +0.08] | +0.40 [+0.36, +0.43] |
| hgb V+P | -0.11 [-0.22, -0.01] | +1.05 [+1.00, +1.10] | -0.10 [-0.21, +0.00] | +0.31 [+0.25, +0.37] |
| hgb V+P+H | +0.08 [-0.06, +0.20] | +0.95 [+0.89, +1.02] | +0.09 [-0.05, +0.20] | +0.43 [+0.34, +0.50] |
| hgb H | +0.08 [+0.01, +0.14] | +0.96 [+0.92, +0.99] | +0.08 [+0.02, +0.15] | +0.43 [+0.39, +0.47] |

Incremental history (ridge): normalised-MSE reduction +0.04 [+0.02, +0.06], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free -0.015 (n=8, p=0.203); pre +0.003 (n=8, p=0.734); onset +0.125 (n=8, p=0.109); sustained +0.044 (n=8, p=0.008); loss +0.182 (n=3, p=0.250)
  - by phase (proprio labels): free +0.023 (n=8, p=0.008); pre +0.029 (n=8, p=0.039); onset +0.038 (n=4, p=1.000); loss +0.203 (n=6, p=0.031); recovery +0.021 (n=3, p=0.750)

Incremental history (hgb): normalised-MSE reduction +0.19 [+0.13, +0.25], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free -0.033 (n=8, p=0.109); pre +0.051 (n=8, p=0.602); onset +1.091 (n=8, p=0.016); sustained +0.130 (n=8, p=0.062); loss +0.163 (n=3, p=0.500)
  - by phase (proprio labels): free +0.160 (n=8, p=0.039); pre -0.035 (n=8, p=0.602); onset +0.206 (n=4, p=0.625); loss +0.596 (n=6, p=0.031); recovery +0.192 (n=3, p=0.750)

## wipe|PC|current

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | -2.07 [-4.68, -0.28] | +1.57 [+1.12, +2.15] | -0.10 [-0.49, +0.21] | -67.42 [-130.02, -24.78] |
| ridge V+P+H | +0.93 [+0.92, +0.94] | +0.27 [+0.25, +0.28] | +0.96 [+0.95, +0.97] | -0.54 [-0.80, -0.30] |
| ridge H | +0.95 [+0.94, +0.96] | +0.22 [+0.20, +0.24] | +0.97 [+0.96, +0.98] | +0.02 [-0.00, +0.04] |
| hgb V+P | -5.87 [-15.53, -0.24] | +1.97 [+1.08, +3.30] | -0.83 [-2.60, +0.25] | -158.99 [-388.54, -25.83] |
| hgb V+P+H | +0.91 [+0.87, +0.93] | +0.30 [+0.26, +0.35] | +0.95 [+0.94, +0.97] | -1.01 [-1.80, -0.46] |
| hgb H | +0.91 [+0.89, +0.93] | +0.29 [+0.26, +0.33] | +0.96 [+0.95, +0.97] | -0.81 [-1.39, -0.40] |

Incremental history (ridge): normalised-MSE reduction +3.00 [+1.21, +5.60], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.668 (n=8, p=0.008); pre +0.981 (n=8, p=0.008); onset +3.890 (n=8, p=0.008); sustained +3.754 (n=8, p=0.008)
  - by phase (proprio labels): free +2.543 (n=8, p=0.008); pre +3.862 (n=8, p=0.008); loss +5.350 (n=6, p=0.031); recovery +6.155 (n=3, p=0.250)

Incremental history (hgb): normalised-MSE reduction +6.78 [+1.16, +16.43], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +2.444 (n=8, p=0.008); pre +2.934 (n=8, p=0.008); onset +8.546 (n=8, p=0.008); sustained +8.006 (n=8, p=0.008)
  - by phase (proprio labels): free +6.276 (n=8, p=0.008); pre +8.806 (n=8, p=0.008); loss +10.552 (n=6, p=0.031); recovery +14.699 (n=3, p=0.250)

## wipe|PC|future

| model | R2 | NRMSE | skill vs mean | skill vs persistence |
|---|---|---|---|---|
| ridge V+P | -2.20 [-4.52, -0.51] | +1.64 [+1.22, +2.18] | -0.16 [-0.47, +0.12] | -5.60 [-11.04, -1.42] |
| ridge V+P+H | -0.06 [-0.59, +0.30] | +0.99 [+0.83, +1.21] | +0.54 [+0.40, +0.64] | -1.05 [-2.31, -0.11] |
| ridge H | +0.48 [+0.40, +0.56] | +0.71 [+0.67, +0.77] | +0.71 [+0.58, +0.82] | +0.10 [+0.02, +0.18] |
| hgb V+P | -7.15 [-18.29, -0.83] | +2.22 [+1.30, +3.61] | -1.14 [-2.90, -0.03] | -16.55 [-41.13, -2.19] |
| hgb V+P+H | -0.16 [-0.71, +0.29] | +1.03 [+0.84, +1.26] | +0.48 [+0.28, +0.63] | -1.33 [-2.75, -0.16] |
| hgb H | +0.23 [+0.12, +0.36] | +0.87 [+0.79, +0.94] | +0.58 [+0.43, +0.73] | -0.37 [-0.63, -0.10] |

Incremental history (ridge): normalised-MSE reduction +2.14 [+0.80, +3.94], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +0.500 (n=8, p=0.008); pre +0.854 (n=8, p=0.008); onset +1.632 (n=8, p=0.047); sustained +2.640 (n=8, p=0.008); loss +0.610 (n=3, p=0.250)
  - by phase (proprio labels): free +1.862 (n=8, p=0.008); pre +2.842 (n=8, p=0.008); onset +0.393 (n=4, p=0.375); loss +3.566 (n=6, p=0.062); recovery +3.418 (n=3, p=0.250)

Incremental history (hgb): normalised-MSE reduction +7.00 [+1.01, +17.99], 8/8 episodes positive, exact sign-flip p = 0.0078
  - by phase (GelSight labels): free +1.942 (n=8, p=0.039); pre +3.648 (n=8, p=0.023); onset +8.034 (n=8, p=0.008); sustained +8.145 (n=8, p=0.008); loss +0.769 (n=3, p=0.250)
  - by phase (proprio labels): free +6.478 (n=8, p=0.031); pre +8.894 (n=8, p=0.008); onset +0.276 (n=4, p=0.500); loss +10.891 (n=6, p=0.062); recovery +17.329 (n=3, p=0.250)

## Robustness (ridge; skill vs persistence, V+P and V+P+H; incremental-history mean)

| cell | main V+P | main V+P+H | 12x16 V+P | 12x16 V+P+H | wide-alpha V+P | wide-alpha V+P+H | inc main / 12x16 / wide |
|---|---|---|---|---|---|---|---|
| chip|D|current | -57.19 | -0.43 | -41.44 | -0.19 | -47.94 | -0.43 | +1.184 / +0.816 / +0.948 |
| chip|D|future | -3.59 | -0.27 | -2.71 | -0.24 | -2.94 | -0.81 | +0.836 / +0.582 / +0.533 |
| chip|C|current | +0.62 | +0.79 | +0.64 | +0.85 | +0.62 | +0.79 | +0.462 / +0.597 / +0.458 |
| chip|C|future | -0.08 | +0.28 | -0.36 | +0.21 | -0.08 | +0.23 | +0.309 / +0.404 / +0.278 |
| chip|PC|current | -269.73 | -1.39 | -730.86 | -3.58 | -87.33 | -8.52 | +8.090 / +42.958 / +2.045 |
| chip|PC|future | -20.87 | -2.94 | -82.77 | -11.95 | -6.15 | -3.15 | +6.731 / +32.761 / +0.823 |
| wipe|D|current | -33.94 | -0.26 | -46.65 | -0.28 | -34.53 | -0.26 | +0.771 / +1.048 / +0.790 |
| wipe|D|future | -3.01 | -0.93 | -3.31 | -0.71 | -2.90 | -0.93 | +0.654 / +0.778 / +0.649 |
| wipe|C|current | +0.56 | +0.66 | +0.57 | +0.68 | +0.56 | +0.66 | +0.225 / +0.261 / +0.225 |
| wipe|C|future | +0.39 | +0.42 | +0.36 | +0.41 | +0.39 | +0.42 | +0.040 / +0.071 / +0.041 |
| wipe|PC|current | -67.42 | -0.54 | -75.42 | -0.62 | -66.25 | -0.54 | +2.998 / +4.211 / +2.904 |
| wipe|PC|future | -5.60 | -1.05 | -9.30 | -1.47 | -5.30 | -1.05 | +2.142 / +4.011 / +1.934 |