"""Stage 0 runner: scripted policy x harness arms x physical conditions x paired seeds (CPU only, no LLM).

  python scripts/reflex/stage0.py --config configs/r000_stage0.yaml --out results/r000 [--seeds 0:3] [--arms a,b] [--workers 8]

Writes one JSON line per episode to OUT/episodes.jsonl (append; existing (arm, task, seed, policy) rows are skipped,
so an interrupted run resumes). Every arm sees the same seeds, so the hidden physics and the disturbance schedule are
identical across arms within a seed (paired design).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))


def episode_config(task, seed, ep, out):
    from forceharness.agent.loop import EpisodeConfig
    return EpisodeConfig(task=task, model="scripted", interface="force", seed=seed, run_name="stage0",
                         out_dir=str(out / "transcripts"), fmt="phys2", vision=False, **ep)


def make_sim(task, cfg, control_freq=20):
    """ForceHarness eval.runner._make_sim (733407c), plus the control rate (ForceSim's control_freq; FH default 20 Hz)."""
    import dataclasses
    from forceharness.backends.mujoco.env import ForceSim
    from forceharness.hiddenphys.tasks import env_kwargs_for, get_task
    spec = get_task(task)
    spec = dataclasses.replace(spec, env_kwargs={**spec.env_kwargs, **env_kwargs_for(spec, cfg.seed)})
    noise = max(cfg.scene_noise_pos, float(spec.extra.get("min_scene_noise_pos", 0.0)))
    return ForceSim(spec, seed=cfg.seed, kp=cfg.kp, control_freq=control_freq, render=False, scene_noise_pos=noise,
                    scene_noise_yaw_deg=cfg.scene_noise_yaw_deg, force_sign=cfg.force_sign, force_noise_std=cfg.force_noise_std,
                    force_bias_std=cfg.force_bias_std, grip_force_scale=float(spec.extra.get("grip_force_scale", 1.0)))


def run_one(job):
    os.environ.setdefault("MUJOCO_GL", "osmesa" if sys.platform.startswith("linux") else "glfw")
    import harness as hz
    import scripted
    import slip_task  # noqa: F401  (registers the tasks)
    task, seed, arm_d, pol_d, ep, out = job
    ep = dict(ep)
    for cname, over in (ep.pop("condition_override", None) or {}).items():     # calibration sweeps (calibrate.py)
        import dataclasses as _dc
        slip_task.CONDITIONS[cname] = _dc.replace(slip_task.CONDITIONS[cname], **{k: tuple(v) if isinstance(v, list) else v for k, v in over.items()})
    hz_ = int(ep.pop("control_freq", 20))
    cfg = episode_config(task, seed, ep, Path(out))
    t0 = time.time()
    sim = make_sim(task, cfg, hz_)
    arm = hz.Arm(**arm_d)
    agent = scripted.TransportPolicy(**{k: v for k, v in pol_d.items() if k != "name"})
    rec = hz.ReflexEpisode(sim, agent, cfg, arm).run()
    sim.close()
    rec.update(policy=pol_d["name"], wall_s=round(time.time() - t0, 2))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", help="a:b slice override of the config's seed range")
    ap.add_argument("--arms", help="comma-separated subset of arm names")
    ap.add_argument("--conditions", help="comma-separated subset of tasks")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tuned", help="tuned.json from tune.py: per-arm reflex_overrides / policy_params (equal budget)")
    ap.add_argument("--control-freq", type=int, help="override episode.control_freq (Hz)")
    ap.add_argument("--dev", action="store_true", help="use the development seed block (calibration only, never reported)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    lo, hi = map(int, (a.seeds or f"{cfg['seeds'][0]}:{cfg['seeds'][1]}").split(":"))
    base = cfg["dev_seed_base"] if a.dev else cfg["seed_base"]
    seeds = range(base + lo, base + hi)
    arms = [x for x in cfg["arms"] if not a.arms or x["name"] in a.arms.split(",")]
    tasks = [t for t in cfg["tasks"] if not a.conditions or t in a.conditions.split(",")]
    if a.control_freq:
        cfg["episode"]["control_freq"] = a.control_freq
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    path = out / "episodes.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["arm"], r["task"], r["seed"], r["policy"]))
    jobs = []
    tuned = json.loads(Path(a.tuned).read_text()) if a.tuned else {}
    for arm0 in arms:
        pname = arm0.get("policy", cfg["default_policy"])
        tn = tuned.get(arm0.get("tuned_as", arm0["name"]), {})
        pol = dict(cfg["policies"][pname], name=pname, **tn.get("policy_params", {}))
        arm = {k: v for k, v in arm0.items() if k not in ("policy", "tuned_as")}
        if tn.get("reflex_overrides"):
            arm["reflex_overrides"] = {**arm.get("reflex_overrides", {}), **tn["reflex_overrides"]}
        for t in tasks:
            for s in seeds:
                if (arm["name"], t, s, pol["name"]) not in done:
                    jobs.append((t, s, arm, pol, cfg["episode"], str(out)))
    print(f"{len(jobs)} episodes to run ({len(done)} already in {path})", flush=True)
    (out / "config.json").write_text(json.dumps(dict(cfg=cfg, args=vars(a), tuned=tuned), indent=1))
    pool = ProcessPoolExecutor(a.workers) if a.workers > 1 else None
    it = pool.map(run_one, jobs) if pool else map(run_one, jobs)
    with open(path, "a") as f:
        for rec in it:
            f.write(json.dumps(rec, default=str) + "\n"); f.flush()
            print(json.dumps({k: rec[k] for k in ("arm", "task", "seed", "success", "drops", "crushed", "reflex_fires",
                                                   "reflex_false", "sim_time_s", "wall_s")}), flush=True)


if __name__ == "__main__":
    main()
