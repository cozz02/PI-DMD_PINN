@echo off
setlocal

cd /d "%~dp0"

python compare_advection_data_pidmd.py ^
  --out outputs_compare_final_data_dmd_T200_c1over32_periodic_time32_adam8000_no_ssb ^
  --t-final 200 ^
  --cx 0.03125 ^
  --cy 0.03125 ^
  --time-feature-scale 0.03125 ^
  --dynabench-path data\advection\grid\high\advection_train_grid_high_0_499.h5 ^
  --data-path data\advection\cloud\low\advection_train_cloud_low_0_499.h5 ^
  --pidmd-path data\advection\grid\high\advection_train_grid_high_0_499.h5 ^
  --times 0.1 0.25 0.5 0.75 1.3 1.8 2.3 4.5 4.9 5 6.4 7.3 7.8 9.9 50.5 100.75 150.8 180.2 199.9 200 ^
  --ranks 5 7 10 ^
  --periodic-time ^
  --periodic-bc ^
  --no-trainable-periodic-frequencies ^
  --width 128 ^
  --depth 3 ^
  --modes 8 ^
  --n-pde 16384 ^
  --n-ic 2993 ^
  --n-bc 0 ^
  --bc-weight 0.0 ^
  --data-skip-initial ^
  --batch-dmd-times 16 ^
  --dmd-time-mode linspace ^
  --dmd-delta 1.0 ^
  --epochs 8000 ^
  --data-weight 10.0 ^
  --pidmd-weight 0.1 ^
  --optimizer adam ^
  --lr 0.001 ^
  --plot-every 250 ^
  --print-every 250
