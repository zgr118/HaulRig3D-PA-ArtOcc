# HaulRig3D ESWA Benchmark Results Summary (All 10 Experiments)

All models trained on `train` (`Town04_Opt` + `Town03_Opt`, 132 scenes / 5,280 2 Hz anchors), model-selected on `val` (`Town05_Opt`, 19 scenes / 760 anchors), and evaluated once on held-out `test` (`Town06_Opt` + `Town07_Opt`, 37 scenes / 1,480 anchors).

## Table 1: Main Benchmark & Ablations (Held-Out Test Split)

| Model | Inputs | Res | Sup | Geo-IoU | Sem-mIoU | Clean-mIoU | FG-mIoU | Onb-mIoU | Aux-mIoU | Aux-Rec | Left | Right | Rear | Swing≥5° | Opp≥5° | ≥10° | Regular | Long-Tail | Rain/Fog | Night |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1: Cam-BEVOcc | 8C (1f) | 0.4m | Full | 49.76 | **22.29** | 22.38 | 22.51 | 29.86 | 17.11 | 55.66 | 22.49 | 28.77 | **15.23** | 19.26 | 25.09 | 18.74 | 22.21 | 21.72 | 27.21 | 23.16 |
| B2: Cam-TempOcc | 8C (4f) | 0.4m | Full | 53.96 | **23.48** | 23.42 | 21.31 | 31.73 | 18.72 | 55.76 | 28.88 | 26.75 | **16.23** | 23.13 | 27.06 | 19.88 | 23.40 | 23.25 | 29.30 | 25.09 |
| B3: LiDAR-SpOcc | 3L | 0.4m | Full | 73.79 | **36.88** | 37.54 | 27.34 | 45.07 | 27.07 | 68.25 | 35.15 | 35.36 | **18.19** | 16.44 | 31.89 | 30.18 | 36.92 | 39.50 | 45.99 | 41.61 |
| A1: LiDAR (Onb-Only) | 3L | 0.4m | Onb-Only | 71.26 | **36.73** | 37.41 | 27.26 | 45.53 | 17.10 | 53.96 | 34.98 | 35.11 | **15.68** | 18.50 | 31.06 | 29.11 | 36.64 | 39.57 | 43.23 | 41.06 |
| A2: LiDAR + PAWS | 3L | 0.4m | PAWS | 73.96 | **36.72** | 37.36 | 26.85 | 45.59 | 26.03 | 67.86 | 34.61 | 35.75 | **19.35** | 15.61 | 33.35 | 29.06 | 36.65 | 39.43 | 43.45 | 41.64 |
| C1: LiDAR (0.2m) | 3L | 0.2m | Full | 67.52 | **35.53** | 35.45 | 25.88 | 46.64 | 25.85 | 68.46 | 32.50 | 32.44 | **15.46** | 20.45 | 31.09 | 26.85 | 35.24 | 39.61 | 41.23 | 40.23 |
| M1: Cam + LiDAR | 8C+3L | 0.4m | Full | 72.34 | **41.27** | 41.80 | 35.05 | 50.56 | 29.43 | 65.18 | 47.05 | 46.76 | **26.88** | 27.83 | 37.74 | 31.78 | 41.42 | 42.18 | 43.84 | 43.70 |
| B4: MM-BEVOcc | 8C+3L+5R | 0.4m | Full | 75.21 | **43.86** | 44.44 | 37.23 | 53.59 | 28.75 | 68.35 | 46.82 | 47.34 | **26.67** | 24.06 | 41.76 | 35.05 | 43.97 | 46.88 | 50.51 | 45.85 |
| M2: MM + ATGE | 8C+3L+5R+ATGE | 0.4m | Full | 75.31 | **45.89** | 46.35 | 38.13 | 55.32 | 29.68 | 67.47 | 48.90 | 51.83 | **30.43** | 30.73 | 43.06 | 40.07 | 45.93 | 46.10 | 48.29 | 48.33 |
| Ours: PA-ArtOcc | 8C+3L+5R+ATGE | 0.4m | PAWS | 75.37 | **45.21** | 45.73 | 38.42 | 55.10 | 29.94 | 69.04 | 48.19 | 52.14 | **33.47** | 31.40 | 45.17 | 36.11 | 45.16 | 47.70 | 51.06 | 46.92 |

## Table 2: Per-Class Test IoU (%)

| Model | Road | RoadLine | Sidewalk | Terrain | Vegetation | Building | Wall | Barrier | PoleSign | Car | HeavyVehicle | VRU | Obstacle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1: Cam-BEVOcc | 74.67 | 5.09 | 7.80 | 46.18 | 18.85 | 7.89 | 16.72 | 9.94 | 12.61 | 38.33 | 49.45 | 1.13 | 1.12 |
| B2: Cam-TempOcc | 76.13 | 5.50 | 12.08 | 49.33 | 26.46 | 6.77 | 15.89 | 5.51 | 22.27 | 36.06 | 46.73 | 0.46 | 1.99 |
| B3: LiDAR-SpOcc | 60.34 | 0.99 | 8.11 | 46.00 | 48.04 | 60.59 | 62.81 | 35.23 | 48.00 | 43.11 | 60.17 | 3.56 | 2.52 |
| A1: LiDAR (Onb-Only) | 63.03 | 1.05 | 9.72 | 42.93 | 46.45 | 54.88 | 60.62 | 34.18 | 55.56 | 42.25 | 58.55 | 5.80 | 2.43 |
| A2: LiDAR + PAWS | 63.19 | 0.87 | 8.51 | 50.34 | 47.91 | 57.67 | 59.52 | 33.19 | 48.71 | 42.37 | 59.55 | 3.02 | 2.45 |
| C1: LiDAR (0.2m) | 63.81 | 6.52 | 11.92 | 47.29 | 41.53 | 52.68 | 58.21 | 24.13 | 52.25 | 38.03 | 57.11 | 3.95 | 4.45 |
| M1: Cam + LiDAR | 77.05 | 6.05 | 7.79 | 64.22 | 48.01 | 53.28 | 62.76 | 27.28 | 49.82 | 53.91 | 67.66 | 15.98 | 2.63 |
| B4: MM-BEVOcc | 77.94 | 6.18 | 13.35 | 68.01 | 48.05 | 52.52 | 67.43 | 39.54 | 48.21 | 57.31 | 68.72 | 19.19 | 3.70 |
| M2: MM + ATGE | 79.16 | 7.20 | 17.63 | 67.30 | 48.32 | 54.17 | 70.24 | 40.65 | 59.37 | 57.19 | 68.87 | 23.37 | 3.09 |
| Ours: PA-ArtOcc | 78.15 | 6.63 | 17.59 | 68.51 | 48.19 | 54.90 | 66.14 | 37.87 | 56.01 | 58.47 | 69.64 | 21.88 | 3.70 |

## Generated Figures (`eval_results/figures/`)
- `eswa_fig1_main_benchmark.png` (.pdf): Main benchmark & challenging regime progression
- `eswa_fig2_ablations_and_classes.png` (.pdf): Provenance supervision ablation, 0.4 m vs 0.2 m thin-class ablation, and per-class IoU heatmap
- `eswa_fig3_qualitative_bev.png` (.pdf): Qualitative BEV visual comparison on 3 held-out test scenes (sharp turn, long-tail, adverse weather)
