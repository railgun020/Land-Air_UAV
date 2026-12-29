"""Parallel PPO residual training for R38 truth-free broadside climb (oracle=false).

Safety & performance:
  - Single-thread BLAS/OMP/Torch inside every worker.
  - Default `n_envs=4` (~11.5 GB total RSS on 31 GB available RAM).
  - Periodic validation strictly on disjoint `VAL_SEEDS` (never touches `TEST_SEEDS`).
  - Zero-initialized policy head residual bias via small initial `log_std` so PPO starts
    near the working `oracle_false_base` baseline instead of thrashing on step 0.
  - Wall-clock fuse + best-model checkpointing + CSV learning curve log.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from atmo_r38.rl_env import R38BroadsideRLEnv, TRAIN_SEEDS, VAL_SEEDS

OUT_ROOT = ROOT / "deliverables/r38/rl"


def _make_env_fn(rank: int, seed: int, thetas: tuple[float, ...], level_probs: dict[str, float], max_dur_s: float):
    th = float(thetas[rank % len(thetas)])

    def _init():
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[var] = "1"
        torch.set_num_threads(1)
        return R38BroadsideRLEnv(
            theta_deg=th,
            seed_pool=TRAIN_SEEDS,
            level_probs=level_probs,
            max_dur_s=max_dur_s,
            rng_seed=seed + rank * 131,
            rl_only_climb_rollout=True,
        )

    return _init


def _eval_on_val(model: PPO, val_thetas: tuple[float, ...], val_seeds: tuple[int, ...], levels: tuple[str, ...]) -> dict[str, float]:
    import gc
    strict_list, pass_list, nw_list = [], [], []
    for th in val_thetas:
        env = R38BroadsideRLEnv(
            theta_deg=th,
            seed_pool=val_seeds,
            level_probs={"harsh": 1.0},
            max_dur_s=24.0 if th < 39.0 else 25.0,
            rng_seed=777,
            rl_only_climb_rollout=True,
        )
        for lvl in levels:
            for sd in val_seeds[:2]:
                obs, _ = env.reset(options={"level": lvl, "dr_seed": sd})
                done = False
                info = {}
                while not done:
                    act, _ = model.predict(obs, deterministic=True)
                    obs, _, term, trunc, info = env.step(act)
                    done = term or trunc
                strict_list.append(float(info.get("strict_4w_up_ng_nw_s", 0.0)))
                pass_list.append(1.0 if info.get("pass_10s") else 0.0)
                nw_list.append(float(info.get("total_nw_steps", 0)))
        del env
        gc.collect()
    return {
        "val_mean_strict_s": float(np.mean(strict_list)),
        "val_pass_rate": float(np.mean(pass_list)),
        "val_mean_nw": float(np.mean(nw_list)),
    }


class R38TrainCallback(BaseCallback):
    def __init__(
        self,
        *,
        csv_path: Path,
        best_model_path: Path,
        total_timesteps: int,
        eval_freq_steps: int,
        max_wall_s: float,
        val_thetas: tuple[float, ...],
        val_seeds: tuple[int, ...],
        val_levels: tuple[str, ...] = ("mild", "harsh"),
    ):
        super().__init__(verbose=1)
        self.csv_path = csv_path
        self.best_model_path = best_model_path
        self.total_timesteps = int(total_timesteps)
        self.eval_freq_steps = int(eval_freq_steps)
        self.max_wall_s = float(max_wall_s)
        self.val_thetas = val_thetas
        self.val_seeds = val_seeds
        self.val_levels = val_levels
        self.t0 = time.perf_counter()
        self._last_eval_step = 0
        self._best_score = -1e9
        self._ep_buf: list[dict[str, Any]] = []
        self.stop_reason: str | None = None
        self.eval_history: list[dict[str, Any]] = []
        self._header = False

    def _on_training_start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._header:
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "timesteps", "wall_s", "fps", "eta_s",
                    "mean_strict_s", "pass_rate", "mean_nw",
                    "policy_loss", "value_loss", "entropy_loss",
                    "val_score", "val_mean_strict_s", "val_pass_rate", "val_mean_nw",
                ])
            self._header = True
        # Anchor score at step 0 (exact zero-residual base policy!)
        v0 = _eval_on_val(self.model, self.val_thetas, self.val_seeds, self.val_levels)
        s0 = v0["val_mean_strict_s"] + 4.0 * v0["val_pass_rate"] - 0.01 * min(v0["val_mean_nw"], 200.0)
        self._best_score = s0
        self.model.save(str(self.best_model_path))
        self.eval_history.append({"timesteps": 0, "val_score": s0, **v0})
        print(
            f"[VAL @    0] score={s0:6.2f} strict={v0['val_mean_strict_s']:.2f}s "
            f"pass={v0['val_pass_rate']:.2f} nw={v0['val_mean_nw']:.1f} [BASE ANCHOR]",
            flush=True,
        )

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "strict_4w_up_ng_nw_s" in info:
                self._ep_buf.append(info)
        if (time.perf_counter() - self.t0) >= self.max_wall_s:
            self.stop_reason = f"wall_clock_timeout_{self.max_wall_s:.0f}s"
            print(f"[FUSE] Stopping at step={self.num_timesteps}: {self.stop_reason}", flush=True)
            return False
        return True

    def _on_rollout_end(self) -> None:
        elapsed = max(1e-3, time.perf_counter() - self.t0)
        fps = self.num_timesteps / elapsed
        eta = max(0.0, (self.total_timesteps - self.num_timesteps) / max(1e-3, fps))
        recent = self._ep_buf[-24:]
        m_strict = float(np.mean([e["strict_4w_up_ng_nw_s"] for e in recent])) if recent else 0.0
        p_rate = float(np.mean([1.0 if e["pass_10s"] else 0.0 for e in recent])) if recent else 0.0
        m_nw = float(np.mean([e["total_nw_steps"] for e in recent])) if recent else 0.0

        ld = self.model.logger.name_to_value if self.model.logger else {}
        pl = float(ld.get("train/policy_gradient_loss", 0.0))
        vl = float(ld.get("train/value_loss", 0.0))
        ent = float(ld.get("train/entropy_loss", 0.0))

        val_res: dict[str, float] = {}
        if self.eval_freq_steps > 0 and (self.num_timesteps - self._last_eval_step) >= self.eval_freq_steps:
            self._last_eval_step = self.num_timesteps
            val_res = _eval_on_val(self.model, self.val_thetas, self.val_seeds, self.val_levels)
            score = val_res["val_mean_strict_s"] + 4.0 * val_res["val_pass_rate"] - 0.01 * min(val_res["val_mean_nw"], 200.0)
            val_res["val_score"] = score
            self.eval_history.append({"timesteps": int(self.num_timesteps), **val_res})
            if score > self._best_score + 1e-4:
                self._best_score = score
                self.model.save(str(self.best_model_path))
                tag = "NEW BEST"
            else:
                tag = "keep"
            print(
                f"[VAL @{self.num_timesteps:5d}] score={score:6.2f} strict={val_res['val_mean_strict_s']:.2f}s "
                f"pass={val_res['val_pass_rate']:.2f} nw={val_res['val_mean_nw']:.1f} [{tag}]",
                flush=True,
            )

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                int(self.num_timesteps), round(elapsed, 2), round(fps, 2), round(eta, 1),
                round(m_strict, 3), round(p_rate, 3), round(m_nw, 1),
                round(pl, 5), round(vl, 4), round(ent, 4),
                round(val_res.get("val_score", float("nan")), 3) if val_res else "",
                round(val_res.get("val_mean_strict_s", float("nan")), 3) if val_res else "",
                round(val_res.get("val_pass_rate", float("nan")), 3) if val_res else "",
                round(val_res.get("val_mean_nw", float("nan")), 1) if val_res else "",
            ])
        print(
            f"[TRN {self.num_timesteps:5d}/{self.total_timesteps}] t={elapsed:5.1f}s fps={fps:5.1f} eta={eta:4.0f}s "
            f"strict={m_strict:5.2f}s pass={p_rate:.2f} nw={m_nw:5.1f} vl={vl:.3f}",
            flush=True,
        )
        if self.stop_reason is not None:
            self.model.num_timesteps = self.total_timesteps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="ppo_r38_v1")
    ap.add_argument("--steps", type=int, default=8192)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--n-steps", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--eval-freq", type=int, default=2048)
    ap.add_argument("--max-wall-s", type=float, default=900.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_num_threads(1)
    run_dir = OUT_ROOT / "models" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "training_log.csv"
    best_path = run_dir / "best_model.zip"
    final_path = run_dir / "final_model.zip"
    meta_path = run_dir / "train_meta.json"

    thetas = (30.0, 35.0, 40.0, 30.0)
    level_probs = {"nominal": 0.25, "mild": 0.40, "harsh": 0.35}
    env = SubprocVecEnv([
        _make_env_fn(i, args.seed, thetas, level_probs, 24.5)
        for i in range(args.n_envs)
    ])
    env = VecMonitor(env)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.15,
        target_kl=0.015,
        ent_coef=args.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        seed=args.seed,
        policy_kwargs=dict(
            net_arch=dict(pi=[64, 64], vf=[64, 64]),
            activation_fn=torch.nn.Tanh,
            log_std_init=-2.4,  # smooth conservative exploration (~0.09 std) around working base
        ),
        device="cpu",
        verbose=0,
    )
    # Zero-initialize final policy action layer so initial policy == exact oracle_false_base!
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()

    cb = R38TrainCallback(
        csv_path=csv_path,
        best_model_path=best_path,
        total_timesteps=args.steps,
        eval_freq_steps=args.eval_freq,
        max_wall_s=args.max_wall_s,
        val_thetas=(30.0, 40.0),
        val_seeds=VAL_SEEDS,
        val_levels=("mild", "harsh"),
    )

    t0 = time.perf_counter()
    try:
        model.learn(total_timesteps=args.steps, callback=cb, progress_bar=False)
    finally:
        model.save(str(final_path))
        if not best_path.exists():
            model.save(str(best_path))
        env.close()

    total_s = time.perf_counter() - t0
    meta = dict(
        run_name=args.run_name,
        steps_completed=int(model.num_timesteps),
        steps_requested=int(args.steps),
        n_envs=int(args.n_envs),
        thetas=list(thetas),
        level_probs=level_probs,
        lr=args.lr,
        ent_coef=args.ent_coef,
        seed=args.seed,
        wall_s=round(total_s, 2),
        avg_fps=round(float(model.num_timesteps / max(1e-3, total_s)), 2),
        stop_reason=cb.stop_reason or "completed",
        best_score=float(cb._best_score),
        eval_history=cb.eval_history,
        best_model_path=str(best_path),
        final_model_path=str(final_path),
    )
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] {args.run_name}: {meta['steps_completed']} steps in {total_s:.1f}s ({meta['avg_fps']} rl-steps/s) -> {meta_path}")


if __name__ == "__main__":
    main()
