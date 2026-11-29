"""V-001 (#8): completion verification on peg, using session.py's protocol unchanged except for done() handling.

Conditions (one per process, paired seeds across conditions):
  A0   notes memory (session.py A0, unchanged)
  A0r  identical replicate of A0 (arm-to-arm variance)
  B1   A0 + the surface-reference line (session.py B1: additional textual contact evidence, already tested in B-001/A-005)
  V1   A0 + externally enforced completion check, verdict only ("done REJECTED ... attempt continues")
  V2   A0 + the same check with structured corrective feedback (which check failed, measured value, what passes)
  VO   A0 + the PRIVILEGED oracle check (the simulator's task check), verdict only: a labelled ceiling, never a method
The sensor rule is the one the offline replay selected (replay_gate.py), read from the config; the runner refuses
to start paid runs unless that replay's held-out decision was "go" (--bypass-gate overrides and is recorded).

  python scripts/forceharness/gate_session.py --config configs/v001.yaml --cond V2 --session 0 --out results/v001

Added per-attempt fields: gate_rejects, gate_false_rejects (rejected while the simulator said success; evaluation
only), gate_forced_accept, prims_after_first_reject (physical retries), calls_after_first_reject, tokens_after_first_reject.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import forceharness
import yaml
from dotenv import load_dotenv
from forceharness.agent.llm import LLMClient

import completion_gate as cg
import session as S

GATED = {"V1", "V2", "VO"}


class GatedEpisode(S.SessionEpisode):
    rule = "R_scene0"
    max_rejects = 3
    last = None                       # the most recent episode (run_attempt keeps it local)

    def run(self):
        GatedEpisode.last = self
        self.gate_log, self.first_reject = [], None
        if self.sess.cond not in GATED:
            return super().run()
        return self._gated_run()

    def _gate(self):
        if self.sess.cond == "VO":
            res = cg.oracle(self.sim)
            return res, cg.oracle_feedback(res)
        res = cg.check(self.rule, self.reports, self.last_scene_initial)
        return res, cg.feedback(res, structured=self.sess.cond == "V2")

    def _gated_run(self):
        """ForceHarness 733407c Episode.run with one change, marked GATE (as in scripts/reflex/harness.py)."""
        cfg = self.cfg
        t_wall0 = time.time()
        self.messages = [{"role": "system", "text": self.system_prompt()}]
        self.pregrasp = None
        if getattr(self.task, "pregrasp_hook", None) is not None:
            try:
                self.pregrasp = self.task.pregrasp_hook(self.sim, self.prims)
            except Exception as e:
                self.pregrasp = dict(error=f"{type(e).__name__}: {e}")
        intro = (f"TASK: {self.task.instruction}\n\n{self.scene_text()}\n\nSafety: the controller aborts any motion whose wrist force exceeds "
                 f"{cfg.f_cap:g} N. Begin.")
        self.last_scene_initial = list(self.last_scene)
        self.messages.append({"role": "user", "parts": [{"type": "text", "text": intro}] + self.image_parts()})
        finished, claimed, verdict, note, stop_reason, error = False, None, "", "", "budget", None
        n_rej, forced = 0, False
        for turn in range(cfg.max_turns):
            ctx = dict(messages=self.messages, tools=self.tools, reports=self.reports, last_scene=self.last_scene,
                       interface=cfg.interface, task=self.task, turn=turn, sim_state=self.state_text())
            try:
                resp = self.agent.decide(ctx)
            except Exception as e:
                error, stop_reason = f"agent error: {e}", "agent_error"
                break
            self.n_calls += 1
            self.usage_in += resp.usage_in
            self.usage_out += resp.usage_out
            self.cache_read += int(getattr(resp, "cache_read", 0) or 0)
            self.cache_write += int(getattr(resp, "cache_write", 0) or 0)
            amsg = {"role": "assistant", "text": resp.text, "tool_calls": resp.tool_calls}
            if getattr(resp, "provider_content", None):
                amsg["provider_content"] = resp.provider_content
            self.messages.append(amsg)
            if not resp.tool_calls:
                self.messages.append({"role": "user", "parts": [{"type": "text", "text": "Please act by calling a tool (or call done)."}]})
                continue
            for tc in resp.tool_calls:
                if tc.name == "done":
                    c = bool(tc.args.get("success", False))
                    if c:                                                               # GATE
                        res, txt = self._gate()
                        truth = bool(self.sim.success())                                # evaluation only
                        self.gate_log.append(dict(turn=turn, ok=res["ok"], failed=res["failed"], truth_success=truth,
                                                  n_prims=len(self.reports), calls=self.n_calls, tin=self.usage_in))
                        if not res["ok"] and n_rej < self.max_rejects:
                            n_rej += 1
                            if self.first_reject is None:
                                self.first_reject = dict(n_prims=len(self.reports), calls=self.n_calls, tin=self.usage_in)
                            self.messages.append({"role": "tool", "tool_call_id": tc.id, "name": "done", "parts": [{"type": "text", "text": txt}]})
                            continue
                        forced = not res["ok"]
                    claimed, finished = c, True
                    verdict, note = str(tc.args.get("verdict", "") or ""), str(tc.args.get("note", "") or "")
                    self.messages.append({"role": "tool", "tool_call_id": tc.id, "name": "done", "parts": [{"type": "text", "text": "episode ended"}]})
                    break
                parts = self.run_tool(tc)
                self.messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "parts": parts})
                if self.n_tool_calls >= cfg.max_tool_calls:
                    break
            if finished:
                stop_reason = "done"; break
            if self.n_tool_calls >= cfg.max_tool_calls:
                stop_reason = "max_tool_calls"; break
            if self.sim.sim_time > cfg.max_sim_time:
                stop_reason = "max_sim_time"; break
            if time.time() - t_wall0 > cfg.max_wall_time:
                stop_reason = "max_wall_time"; break
        success = False
        try:
            success = bool(self.sim.success())
        except Exception as e:
            error = (error or "") + f" success_check_error: {e}"
        self.n_rej, self.forced = n_rej, forced
        rec = dict(episode_id=cfg.episode_id, condition=cfg.condition, task=cfg.task, model=cfg.model, seed=cfg.seed,
                   success=success, claimed_success=claimed, verdict=verdict, note=note, truth=dict(self.sim.task_state),
                   n_model_calls=self.n_calls, n_tool_calls=self.n_tool_calls, tokens_in=self.usage_in, tokens_out=self.usage_out,
                   tokens_cache_read=self.cache_read, tokens_cache_write=self.cache_write, sim_time_s=round(self.sim.sim_time, 2),
                   wall_time_s=round(time.time() - t_wall0, 1), peak_wrench_N=round(float(self.sim.peak_wrench), 2),
                   stop_reason=stop_reason, error=error, gate_log=self.gate_log, gate_rule=self.rule)
        self._save(rec)
        return rec


def gate_fields(ep) -> dict:
    log = getattr(ep, "gate_log", []) or []
    fr = getattr(ep, "first_reject", None)
    out = dict(gate_rejects=sum(not g["ok"] for g in log[:GatedEpisode.max_rejects]),
               gate_false_rejects=sum((not g["ok"]) and g["truth_success"] for g in log),
               gate_forced_accept=bool(getattr(ep, "forced", False)), gate_log=log)
    if fr:
        out.update(prims_after_first_reject=len(ep.reports) - fr["n_prims"], calls_after_first_reject=ep.n_calls - fr["calls"],
                   tokens_after_first_reject=ep.usage_in - fr["tin"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cond", required=True, choices=["A0", "A0r", "B1", "V1", "V2", "VO"])
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bypass-gate", action="store_true", help="run although the offline replay did not say go (recorded)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if "base" in cfg:
        cfg = {**yaml.safe_load((Path(a.config).parent / cfg["base"]).read_text()), **cfg}
    rp = Path(cfg["replay_summary"])
    if not rp.is_absolute():                   # relative to the repository root (configs/ sits under it)
        rp = Path(a.config).resolve().parents[1] / rp
    rep = json.loads(rp.read_text()) if rp.exists() else {}
    if not a.bypass_gate and not rep.get("test_decision", {}).get("go"):
        raise SystemExit(f"BLOCKED: the offline replay ({rp}) has no held-out 'go' decision; run replay_gate.py on the "
                         "archived A-series logs first (docs/agent/PEG_GATE.md).")
    GatedEpisode.rule = rep.get("chosen_on_dev") or cfg.get("gate_rule_fallback", "R_scene0")
    GatedEpisode.max_rejects = int(cfg.get("gate_max_rejects", 3))
    S.SessionEpisode = GatedEpisode            # run_attempt builds the episode through this name
    cfg["task"] = cfg["tasks"][0] if "tasks" in cfg else cfg["task"]
    load_dotenv(Path(forceharness.__file__).resolve().parents[1] / ".env")
    sd = cfg["sessions"][a.session]
    out = Path(a.out) / f"{a.cond}_sessions{a.session}"
    if (out / "attempts.jsonl").exists():
        raise SystemExit(f"{out} already has results")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(dict(cfg=cfg, args=vars(a), gate_rule=GatedEpisode.rule, config_sha256=hashlib.sha256(
        Path(a.config).read_bytes()).hexdigest()), indent=1))
    m = cfg["model"]
    agent = S.CountingAgent(LLMClient(model=m["name"], provider=m["provider"], max_tokens=m["max_tokens"]))
    sess = S.Session(cond=a.cond, notes="", lib={}, phase="practice", k=0, n=len(sd["practice"]), seed=0)
    spent = 0.0
    for phase in ("practice", "heldout"):
        sess.phase, sess.n = phase, len(sd[phase])
        for k, seed in enumerate(sd[phase]):
            if spent >= cfg["budget_usd_per_session"]:
                row = dict(cond=a.cond, phase=phase, k=k, seed=seed, stop_reason="session_budget_exhausted")
            else:
                sess.k, sess.seed = k, seed
                row = S.run_attempt(cfg, agent, sess, out)
                row.update(gate_fields(GatedEpisode.last), gate_rule=GatedEpisode.rule)
                spent += row["cost_usd"]
            with open(out / "attempts.jsonl", "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            (out / f"notes_{phase}{k}.txt").write_text(sess.notes)
            print(json.dumps({x: row.get(x) for x in ("cond", "phase", "k", "success", "claimed", "gate_rejects", "model_calls", "cost_usd")}), flush=True)


if __name__ == "__main__":
    main()
