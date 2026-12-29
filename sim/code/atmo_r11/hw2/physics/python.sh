R=/home/zy/data/zy-data/学校/课设
export LP_NUM_THREADS=1 MESA_SHADER_CACHE_DISABLE=true
export PYTHONPATH="$R:$R/atmo_repro/.venv/lib/python3.10/site-packages" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MUJOCO_GL=egl
exec "$R/deliverables/vlm/venv/bin/python" -B "$@"
