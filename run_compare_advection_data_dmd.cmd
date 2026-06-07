@echo off
setlocal

cd /d "%~dp0"
call run_compare_advection_data_pidmd.cmd
