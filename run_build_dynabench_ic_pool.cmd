@echo off
setlocal

cd /d "%~dp0"
python build_dynabench_ic_pool.py --data-root data --output dynabench_ic_pool_sim00000_t000.npz
