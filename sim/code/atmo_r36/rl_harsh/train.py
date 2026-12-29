"""PPO training script for R36 Track B harsh-disturbance anti-chattering RL.

Performance & safety features:
  - Forces single-thread BLAS/OMP inside every worker process to prevent contention.
  - Uses SubprocVecEnv for parallel 1200 Hz MuJoCo rollouts (default 16 workers on 32-core host).
  - Logs real rollout metrics to `training_log.csv` + TensorBoard, printing fps & ETA regularly.
  - Periodic validation on disjoint `VAL_SEEDS` (36500..36507) — NEVER touches test seeds!
  - Hard wall-clock timeout fuse + early-stopping patience + best-model checkpointing.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time
from typing import Any

# Set single-thread BLAS before importing numpy/torch in main process too
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from atmo_r36.rl_harsh.env import (
    HARSH_SCENES,
    HarshAntiChatterEnv,
    TRAIN_SEEDS,
    VAL_SEEDS,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "deliverables/r36/rl_harsh"


def _make_env_fn(rank: int, seed: int, scenes: tuple[str, ...], level_probs: dict[str, float], max_dur_s: float):
    # Pin each worker to a single scene so each process holds only ONE ~2.7 GB R9 MjModel!
    pinned_scene = (scenes[rank % len(scenes)],)

    def _init():
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[var] = "1"
        os.environ.setdefault("MUJOCO_GL", "egl")
        torch.set_num_threads(1)
        return HarshAntiChatterEnv(
            scenes=pinned_scene,
            seed_pool=TRAIN_SEEDS,
            level_probs=level_probs,
            max_dur_s=max_dur_s,
            use_model_cache=True,
            rng_seed=seed + rank * 101,
        )

    return _init


def _eval_on_val(model: PPO, val_scenes: tuple[str, ...], val_seeds: tuple[int, ...], level: str = "harsh") -> dict[str, float]:
    import gc
    rewards, stricts, travs, switches, ys, yaws, nws = [], [], [], [], [], [], []
    env = HarshAntiChatterEnv(
        scenes=(val_scenes[0],),
        seed_pool=val_seeds,
        level_probs={level: 1.0},
        max_dur_s=24.0,
        use_model_cache=True,
        rng_seed=999,
    )
    for sc in val_scenes:
        for sd in val_seeds:
            obs, _ = env.reset(options={"scene": sc, "level": level, "dr_seed": sd})
            done = False
            info = {}
            while not done:
                act, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(act)
                done = term or trunc
            rewards.append(float(info.get("ep_reward", 0.0)))
            stricts.append(1.0 if info.get("strict_ok") else 0.0)
            travs.append(1.0 if info.get("traversal_ok") else 0.0)
            switches.append(float(info.get("mode_switches", 0)))
            ys.append(float(info.get("max_abs_y_m", 0.0)))
            yaws.append(float(info.get("max_yaw_deg", 0.0)))
            nws.append(float(info.get("nonwheel_events", 0)))
    env._plant_cache.clear()
    env._base_props_cache.clear()
    del env
    gc.collect()
    return {
        "val_mean_reward": float(np.mean(rewards)),
        "val_strict_rate": float(np.mean(stricts)),
        "val_trav_rate": float(np.mean(travs)),
        "val_mean_switches": float(np.mean(switches)),
        "val_mean_max_y": float(np.mean(ys)),
        "val_mean_max_yaw": float(np.mean(yaws)),
        "val_mean_nw": float(np.mean(nws)),
    }


class TrackBLoggingCallback(BaseCallback):
    """Logs real rollout statistics to CSV, enforces wall-clock fuse & val early stopping."""

    def __init__(
        self,
        *,
        csv_path: Path,
        best_model_path: Path,
        total_timesteps: int,
        eval_freq_steps: int,
        max_wall_s: float,
        patience_evals: int,
        val_seeds: tuple[int, ...],
        val_scenes: tuple[str, ...] = HARSH_SCENES,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.csv_path = csv_path
        self.best_model_path = best_model_path
        self.total_timesteps = int(total_timesteps)
        self.eval_freq_steps = int(eval_freq_steps)
        self.max_wall_s = float(max_wall_s)
        self.patience_evals = int(patience_evals)
        self.val_seeds = val_seeds
        self.val_scenes = val_scenes
        self.t0 = time.perf_counter()
        self._last_eval_step = 0
        self._best_score = -1e9
        self._no_improve_count = 0
        self._ep_buf: list[dict[str, Any]] = []
        self._header_written = False
        self.stop_reason: str | None = None
        self.eval_history: list[dict[str, Any]] = []

    def _on_training_start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._header_written:
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "timesteps", "wall_s", "fps", "eta_s",
                    "ep_rew_mean", "ep_len_mean", "strict_rate", "trav_rate",
                    "mean_switches", "mean_max_y", "mean_max_yaw", "mean_nw",
                    "approx_kl", "entropy_loss", "policy_loss", "value_loss",
                    "val_score", "val_strict_rate", "val_mean_nw", "val_mean_max_yaw", "val_mean_switches",
                ])
            self._header_written = True

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "ep_reward" in info:
                self._ep_buf.append(info)
        if (time.perf_counter() - self.t0) >= self.max_wall_s:
            self.stop_reason = f"wall_clock_timeout_{self.max_wall_s:.0f}s"
            print(f"[FUSE] Stopping at step={self.num_timesteps} due to {self.stop_reason}", flush=True)
            return False
        return True

    def _on_rollout_end(self) -> None:
        elapsed = max(1e-3, time.perf_counter() - self.t0)
        fps = self.num_timesteps / elapsed
        eta = max(0.0, (self.total_timesteps - self.num_timesteps) / max(1e-3, fps))

        recent = self._ep_buf[-32:]
        ep_rew = float(np.mean([e["ep_reward"] for e in recent])) if recent else 0.0
        ep_len = float(np.mean([e["episode"]["l"] for e in recent if "episode" in e])) if any("episode" in e for e in recent) else 0.0
        strict_r = float(np.mean([1.0 if e.get("strict_ok") else 0.0 for e in recent])) if recent else 0.0
        trav_r = float(np.mean([1.0 if e.get("traversal_ok") else 0.0 for e in recent])) if recent else 0.0
        sw_m = float(np.mean([e.get("mode_switches", 0.0) for e in recent])) if recent else 0.0
        y_m = float(np.mean([e.get("max_abs_y_m", 0.0) for e in recent])) if recent else 0.0
        yaw_m = float(np.mean([e.get("max_yaw_deg", 0.0) for e in recent])) if recent else 0.0
        nw_m = float(np.mean([e.get("nonwheel_events", 0.0) for e in recent])) if recent else 0.0

        log_dict = self.model.logger.name_to_value if self.model.logger else {}
        akl = float(log_dict.get("train/approx_kl", 0.0))
        ent = float(log_dict.get("train/entropy_loss", 0.0))
        pl = float(log_dict.get("train/policy_gradient_loss", 0.0))
        vl = float(log_dict.get("train/value_loss", 0.0))

        val_res: dict[str, float] = {}
        do_eval = self.eval_freq_steps > 0 and (self.num_timesteps - self._last_eval_step) >= self.eval_freq_steps
        if do_eval:
            self._last_eval_step = self.num_timesteps
            val_res = _eval_on_val(self.model, self.val_scenes, self.val_seeds, level="harsh")
            # Composite score: reward + strong bonus for strict rate & lower yaw/nw
            score = (
                val_res["val_mean_reward"]
                + 15.0 * val_res["val_strict_rate"]
                - 0.05 * val_res["val_mean_max_yaw"]
            )
            val_res["val_score"] = score
            self.eval_history.append({"timesteps": int(self.num_timesteps), **val_res})
            if score > self._best_score + 1e-4:
                self._best_score = score
                self._no_improve_count = 0
                self.model.save(str(self.best_model_path))
                tag = "NEW BEST"
            else:
                self._no_improve_count += 1
                tag = f"no_imp={self._no_improve_count}/{self.patience_evals}"
            print(
                f"[VAL @{self.num_timesteps:6d}] score={score:6.2f} strict={val_res['val_strict_rate']:.2f} "
                f"trav={val_res['val_trav_rate']:.2f} sw={val_res['val_mean_switches']:.2f} "
                f"|y|={val_res['val_mean_max_y']:.2f} yaw={val_res['val_mean_max_yaw']:.1f} "
                f"nw={val_res['val_mean_nw']:.1f} [{tag}]",
                flush=True,
            )
            if self.patience_evals > 0 and self._no_improve_count >= self.patience_evals:
                self.stop_reason = f"early_stop_patience_{self.patience_evals}"
                print(f"[EARLY STOP] {self.stop_reason} at step={self.num_timesteps}", flush=True)

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                int(self.num_timesteps), round(elapsed, 2), round(fps, 2), round(eta, 1),
                round(ep_rew, 3), round(ep_len, 1), round(strict_r, 3), round(trav_r, 3),
                round(sw_m, 2), round(y_m, 3), round(yaw_m, 2), round(nw_m, 2),
                round(akl, 5), round(ent, 4), round(pl, 5), round(vl, 4),
                round(val_res.get("val_score", float("nan")), 3) if val_res else "",
                round(val_res.get("val_strict_rate", float("nan")), 3) if val_res else "",
                round(val_res.get("val_mean_nw", float("nan")), 2) if val_res else "",
                round(val_res.get("val_mean_max_yaw", float("nan")), 2) if val_res else "",
                round(val_res.get("val_mean_switches", float("nan")), 2) if val_res else "",
            ])

        print(
            f"[TRN {self.num_timesteps:6d}/{self.total_timesteps}] t={elapsed:5.1f}s fps={fps:5.1f} eta={eta:5.0f}s "
            f"rew={ep_rew:6.2f} strict={strict_r:.2f} trav={trav_r:.2f} sw={sw_m:.1f} |y|={y_m:.2f} yaw={yaw_m:.1f} nw={nw_m:.1f} vl={vl:.2f}",
            flush=True,
        )

        if self.stop_reason is not None:
            self.model.num_timesteps = self.total_timesteps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="ppo_v1")
    ap.add_argument("--steps", type=int, default=24576)
    ap.add_argument("--n-envs", type=int, default=12)
    ap.add_argument("--n-steps", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-freq", type=int, default=4096)
    ap.add_argument("--max-wall-s", type=float, default=600.0)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--max-dur-s", type=float, default=24.0)
    ap.add_argument("--stress-prob", type=float, default=0.20)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = OUT_ROOT / "models" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = out_dir / "tb"

    if args.smoke:
        args.steps = 512
        args.n_envs = 2
        args.n_steps = 64
        args.batch_size = 64
        args.n_epochs = 2
        args.eval_freq = 0
        args.max_wall_s = 120.0

    level_probs = {
        "harsh": max(0.1, 0.88 - args.stress_prob),
        "stress": args.stress_prob,
        "mild": 0.08,
        "nominal": 0.04,
    }
    val_seeds = (VAL_SEEDS[0],) if args.smoke else (VAL_SEEDS[0], VAL_SEEDS[1])

    t_start = time.perf_counter()
    env_fns = [_make_env_fn(i, args.seed, HARSH_SCENES, level_probs, args.max_dur_s) for i in range(args.n_envs)]
    vec_env = DummyVecEnv(env_fns) if args.n_envs == 1 else SubprocVecEnv(env_fns, start_method="spawn")
    vec_env = VecMonitor(vec_env)

    # Zero-ish initial policy output so PPO starts safely near neutral `smoothbus_fsm`!
    policy_kwargs = dict(
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
        activation_fn=torch.nn.Tanh,
        log_std_init=-1.8,
    )
    torch.set_num_threads(4)
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=args.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(tb_dir),
        seed=args.seed,
        device="cpu",
        verbose=0,
    )
    # Near-zero final actor layer init so initial residual actions ≈ 0 (safe start)
    with torch.no_grad():
        if hasattr(model.policy, "action_net"):
            model.policy.action_net.weight.mul_(0.02)
            model.policy.action_net.bias.zero_()

    csv_path = out_dir / "training_log.csv"
    best_path = out_dir / "best_model"
    final_path = out_dir / "final_model"
    cb = TrackBLoggingCallback(
        csv_path=csv_path,
        best_model_path=best_path,
        total_timesteps=args.steps,
        eval_freq_steps=args.eval_freq,
        max_wall_s=args.max_wall_s,
        patience_evals=args.patience,
        val_seeds=val_seeds,
    )

    try:
        model.learn(total_timesteps=args.steps, callback=cb, progress_bar=False)
    finally:
        model.save(str(final_path))
        if not (out_dir / "best_model.zip").exists():
            model.save(str(best_path))
        vec_env.close()

    total_wall = round(time.perf_counter() - t_start, 2)
    meta = {
        "run_name": args.run_name,
        "steps_requested": args.steps,
        "steps_completed": int(model.num_timesteps),
        "n_envs": args.n_envs,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "n_epochs": args.n_epochs,
        "lr": args.lr,
        "ent_coef": args.ent_coef,
        "seed": args.seed,
        "level_probs": level_probs,
        "train_scenes": list(HARSH_SCENES),
        "train_seed_range": [min(TRAIN_SEEDS), max(TRAIN_SEEDS)],
        "val_seeds": list(val_seeds),
        "heldout_test_seeds_excluded": [3500, 3501, 3502, 3700, 3701, 3702, 3800, 3801, 3802],
        "oracle": False,
        "decision_hz": 10,
        "physics_hz": 1200,
        "stop_reason": cb.stop_reason or "completed",
        "best_val_score": float(cb._best_score) if cb.eval_history else None,
        "eval_history": cb.eval_history,
        "total_wall_s": total_wall,
        "avg_fps": round(model.num_timesteps / max(1e-3, total_wall), 2),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {args.run_name} wall={total_wall}s steps={model.num_timesteps} avg_fps={meta['avg_fps']} stop={meta['stop_reason']}", flush=True)


if __name__ == "__main__":
    main()
