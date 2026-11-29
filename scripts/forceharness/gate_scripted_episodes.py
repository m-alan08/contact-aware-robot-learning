"""Scripted peg episodes in session.py's on-disk layout, to validate replay_gate.py without agent logs (CPU, no LLM).

Policies: ForceHarness's expert (force search + insert), its position-only baseline, and "naive": move to the
(noisy) hole estimate, descend to contact, release, move up, and always claim success, which produces false claims.
These are NOT agent behaviour: the confusion matrices they give check the replay code and the rules' plausibility only.

  python scripts/forceharness/gate_scripted_episodes.py --out /tmp/gate_dev --seeds 9000:9010 --workers 8
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from forceharness.agent.llm import LLMResponse, ToolCall
from forceharness.agent.loop import Episode, EpisodeConfig
from forceharness.baselines.expert import _find

EP = dict(fmt="phys2", vision=False, max_turns=40, max_tool_calls=80, max_sim_time=300.0, scene_noise_pos=0.004,
          scene_noise_yaw_deg=2.0, f_contact=3.0, f_cap=25.0, force_noise_std=0.5, force_bias_std=0.3, proprio="minimal")


class Naive:
    kind = "scripted"

    def __init__(self):
        self.stage, self.n = 0, 0

    def _tc(self, name, **a):
        self.n += 1
        return ToolCall(f"n{self.n}", name, a)

    def decide(self, ctx):
        s, self.stage = self.stage, self.stage + 1
        if s == 0:
            calls = [self._tc("scene")]
        elif s == 1:
            h = _find(ctx["last_scene"], "hole")["pos"]
            calls = [self._tc("move_to", x=h[0], y=h[1], z=h[2] + 0.07), self._tc("move_until_contact", direction=[0, 0, -1], max_dist=0.1)]
        elif s == 2:
            calls = [self._tc("release"), self._tc("move_by", dx=0, dy=0, dz=0.06)]
        else:
            calls = [self._tc("done", success=True, note="naive")]
        return LLMResponse(text="", tool_calls=calls, usage_in=0, usage_out=0, latency_s=0.0)


def agent(policy, task):
    if policy == "expert":
        from forceharness.baselines.expert import ScriptedAgent
        return ScriptedAgent(task, "force")
    if policy == "posonly":
        from forceharness.baselines.classical import PositionOnlyPeg
        return PositionOnlyPeg(task, "force")
    return Naive()


def one(job):
    policy, task, seed, k, out = job
    from forceharness.eval.runner import _make_sim
    ec = EpisodeConfig(task=task, model="scripted", interface="force", seed=seed, run_name=f"heldout{k}",
                       out_dir=str(Path(out) / f"{policy}_sessions0" / "transcripts"), **EP)
    sim = _make_sim(task, ec, "robosuite")
    rec = Episode(sim, agent(policy, task), ec).run()
    sim.close()
    return policy, seed, rec["success"], rec["claimed_success"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--seeds", default="9000:9010")
    ap.add_argument("--task", default="peg_in_hole_hard"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--policies", default="expert,posonly,naive")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split(":"))
    jobs = [(p, a.task, s, k, a.out) for p in a.policies.split(",") for k, s in enumerate(range(lo, hi))]
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(one, jobs):
            print(*r, flush=True)


if __name__ == "__main__":
    sys.exit(main())
