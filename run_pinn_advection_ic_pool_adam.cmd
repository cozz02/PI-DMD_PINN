@echo off
setlocal

cd /d "%~dp0"

python pinn_advection_2d.py ^
  --ic-kind dynabench ^
  --ic-pool ^
  --ic-pool-path dynabench_ic_pool_sim00000_t000.npz ^
  --dynabench-path data\advection\grid\high\advection_train_grid_high_0_499.h5 ^
  --data-path data\advection\cloud\low\advection_train_cloud_low_0_499.h5 ^
  --t-final 200 ^
  --cx 0.03125 ^
  --cy 0.03125 ^
  --times 0 0.1 0.25 0.5 0.75 1.3 1.8 2.3 4.5 4.9 5 6.4 7.3 7.8 9.9 50.5 100.75 150.8 180.2 199.9 200 ^
  --periodic-time ^
  --time-feature-scale 0.03125 ^
  --no-trainable-periodic-frequencies ^
  --no-fixed-time-features ^
  --no-trainable-time-features ^
  --time-poly-degree 0 ^
  --data-warmup-epochs 1000 ^
  --width 128 ^
  --depth 3 ^
  --modes 8 ^
  --no-periodic-output-layer ^
  --n-pde 16384 ^
  --n-ic 2993 ^
  --n-bc 0 ^
  --bc-weight 0.0 ^
  --data-source trajectory ^
  --n-data 4096 ^
  --n-data-times 200 ^
  --data-skip-initial ^
  --data-weight 10.0 ^
  --optimizer adam ^
  --lr 0.001 ^
  --epochs 8000 ^
  --plot-every 250 ^
  --out outputs_ic_pool_T200_cloud_low_data_all45000_w10_c1over32_periodic_time32_datawarm1000_adam8000_depth3_npde16384
