"""Independent Track B zero-bias check (recording ON vs OFF vs saved disk summary.json).

Run with: /home/zy/.venvs/r36_rl/bin/python deliverables/r36/videos/verify_zero_bias_track_b.py
Strictly read-only w.r.t. atmo_r35/, atmo_r36/, and deliverables/r36/rl_harsh/.
Updates only deliverables/r36/videos/video_report.json["recording_on_vs_off"].
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from stable_baselines3 import PPO

from atmo_r36.rl_harsh.env import run_eval_episode

torch.set_num_threads(1)

REPORT_JSON = ROOT / "deliverables/r36/videos/video_report.json"
MODEL_PATH = ROOT / "deliverables/r36/rl_harsh/models/ppo_v1/best_model.zip"
SAVED_SUMMARY = ROOT / "deliverables/r36/rl_harsh/runs/residual_ppo/ditch_harsh_s3500/summary.json"

KEYS = (
    "n_substeps",
    "x_end_m",
    "max_abs_y_m",
    "max_yaw_deg",
    "max_roll_deg",
    "max_pitch_deg",
    "z_max_m",
    "mode_switches",
    "nonwheel_events",
    "t_goal_s",
    "peak_esc_A",
    "min_flight_V",
    "flight_Wh",
    "ground_Wh",
)


def main() -> None:
    saved = json.loads(SAVED_SUMMARY.read_text(encoding="utf-8"))
    policy = PPO.load(str(MODEL_PATH), device="cpu")

    sum_on, rows_on = run_eval_episode(
        method="residual_ppo",
        scene="ditch",
        level="harsh",
        seed=3500,
        policy=policy,
        raw_stride=4,
        save_raw=True,
    )
    del rows_on
    gc.collect()

    sum_off, rows_off = run_eval_episode(
        method="residual_ppo",
        scene="ditch",
        level="harsh",
        seed=3500,
        policy=policy,
        raw_stride=4,
        save_raw=False,
    )
    del rows_off
    gc.collect()

    diffs_on_vs_off = {k: abs(float(sum_on[k]) - float(sum_off[k])) for k in KEYS}
    diffs_on_vs_disk = {k: abs(float(sum_on[k]) - float(saved[k])) for k in KEYS}
    max_diff_oo = max(diffs_on_vs_off.values())
    max_diff_od = max(diffs_on_vs_disk.values())
    max_diff = max(max_diff_oo, max_diff_od)

    result = dict(
        case_id="residual_ppo/ditch_harsh_s3500",
        model_path=str(MODEL_PATH.relative_to(ROOT)),
        exact_match=(max_diff == 0.0),
        pass_lt_1e12=(max_diff < 1e-12),
        max_abs_diff=float(max_diff),
        max_abs_diff_on_vs_off=float(max_diff_oo),
        max_abs_diff_on_vs_disk=float(max_diff_od),
        diffs_on_vs_off=diffs_on_vs_off,
        diffs_on_vs_disk=diffs_on_vs_disk,
        saved_end=[saved["x_end_m"], saved["max_abs_y_m"], saved["max_yaw_deg"], saved["t_goal_s"]],
        fresh_on_end=[sum_on["x_end_m"], sum_on["max_abs_y_m"], sum_on["max_yaw_deg"], sum_on["t_goal_s"]],
        fresh_off_end=[sum_off["x_end_m"], sum_off["max_abs_y_m"], sum_off["max_yaw_deg"], sum_off["t_goal_s"]],
    )
    print(json.dumps(result, indent=2))

    existing = json.loads(REPORT_JSON.read_text(encoding="utf-8")) if REPORT_JSON.exists() else {}
    rov = dict(existing.get("recording_on_vs_off") or {})
    rov["track_b_residual_ppo"] = result
    all_ok = all(bool(v.get("pass_lt_1e12")) for v in rov.values() if isinstance(v, dict))
    g_max = max((float(v.get("max_abs_diff", 0.0)) for v in rov.values() if isinstance(v, dict)), default=0.0)
    existing["recording_on_vs_off"] = rov
    existing["recording_on_vs_off_zero_diff"] = dict(
        max_abs_diff=g_max,
        exact_zero=(g_max == 0.0),
        pass_lt_1e12=all_ok,
        **{k: v for k, v in rov.items()},
    )
    REPORT_JSON.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
