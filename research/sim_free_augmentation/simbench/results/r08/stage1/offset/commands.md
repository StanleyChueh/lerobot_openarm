# Calibration replay
Starting source is main-pipeline at 14be040 with the Stage 1 sfagen calibration changes installed. From the experiment staging directory (contains the sfagen Python package and offset evidence folder), run:
```
env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 ~/Stanley_ws/lerobot_openarm/.venv/bin/python -B offset/setup.py ~/Stanley_ws/lerobot_openarm_simbench
env -u PYTHONPATH -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ~/Stanley_ws/lerobot_openarm/.venv/bin/python -B -m sfagen calibrate offset/config.yaml --refine --device cuda:0
```
The setup copies fixed calibration and creates read-only reference links to existing R06/F reconstructions and mask observations. Demo 1's missing R06 mask was computed with the original geometry into the fresh local cache before fitting. The calibration CLI also creates it when absent. Each mask stays fixed while the tested geometry changes. Candidate offsets enter a separate all-frame invariant test; calibrate does not install them.
