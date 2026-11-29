"""LLM session runner for the reflex experiments (R-002, R-003): same protocol as scripts/forceharness/session.py.

One session = n practice attempts that carry memory (notes, and in acquisition arms the reflex library, and in the
routine arm the routine library), each followed by the task-check result and a short review, then n held-out
attempts with memory frozen and no feedback. Arms (configs/r00*.yaml) are combinations of the switches in
harness.Arm plus ``routines`` (the A1s routine tools from scripts/forceharness/routines.py, unchanged semantics:
success judged after the last step).

  python scripts/reflex/reflex_session.py --config configs/r002_llm_mechanism.yaml --arm L_man --session 0 --out results/r002

Every attempt row records task success, false claims, drops, slip, damage, reflex fires / false triggers / latency,
invoked recoveries, gate rejections, model calls and tokens (practice and review separately), and cost.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "forceharness"))

import harness as hz          # noqa: E402
import reflexes as rx         # noqa: E402
import routines as rt         # noqa: E402  (Praneeth's A-series routine module, reused unchanged)
import slip_task  # noqa: E402,F401
from forceharness.agent.llm import ToolCall   # noqa: E402

NOTES_SCHEMA = dict(name="write_notes", description="Replace your session notes. They are shown to you at the start of "
                    "every later attempt in this session. Longer text is cut at {n} characters.",
                    parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})
END_SCHEMA = dict(name="end_review", description="Finish the review.", parameters={"type": "object", "properties": {}})


@dataclasses.dataclass
class Memory:
    notes: str = ""
    reflexes: Dict[str, rx.Reflex] = dataclasses.field(default_factory=dict)
    routines: Dict[str, rt.Routine] = dataclasses.field(default_factory=dict)


class SessionReflexEpisode(hz.ReflexEpisode):
    """ReflexEpisode plus notes in the prompt, the attempt header, and (optionally) A1s routines."""

    def __init__(self, sim, agent, cfg, arm, mem: Memory, phase, k, n, use_routines: bool, acquire_signals=None):
        self.mem, self.k, self.n, self.use_routines = mem, k, n, use_routines
        self.acquire_signals = acquire_signals
        super().__init__(sim, agent, cfg, arm, library=mem.reflexes, phase=phase,
                         provenance=dict(phase=phase, attempt=k, seed=cfg.seed))
        self.n_routine_runs = 0
        if use_routines:
            self.tools = self.tools[:-1] + ([rt.DEFINE_SCHEMA_LAST] if phase == "practice" else []) + [rt.RUN_SCHEMA] + self.tools[-1:]

    def system_prompt(self) -> str:
        if self.phase == "practice":
            head = (f"Learning session: this is practice attempt {self.k + 1} of {self.n} on this task. Every attempt starts "
                    "from a new random initial state. After the attempt you are told whether the task check passed, and you "
                    "can update your notes for later attempts.")
        else:
            head = (f"Learning session: this is test attempt {self.k + 1} of {self.n}. Every attempt starts from a new random "
                    "initial state. There is no feedback after test attempts. Use what you learned in practice.")
        txt = super().system_prompt() + "\n\n" + head + "\n\nYour notes from earlier attempts:\n" + (self.mem.notes or "(none yet)")
        if self.use_routines:
            txt += ("\n\nRoutines: you can run routines (run_routine)" + (" and define them (define_routine)" if self.phase == "practice" else "")
                    + ". Your routines:\n" + ("\n".join(r.listing() for r in self.mem.routines.values()) or "(none yet)"))
        return txt

    def define(self, spec):
        if self.acquire_signals is not None:
            sig = [str((spec.get("trigger") or {}).get("signal")), str((spec.get("success") or {}).get("signal", "none"))]
            bad = [s for s in sig if s not in self.acquire_signals + ["none"]]
            if bad:
                self.n_define += 1; self.n_define_err += 1
                return f"reflex rejected: signals {bad} are not available in this setup; allowed: {self.acquire_signals}"
        return super().define(spec)

    def run_tool(self, tc: ToolCall):
        if self.use_routines and tc.name == "define_routine" and self.phase == "practice":
            self.n_tool_calls += 1
            prim = [t["name"] for t in self.tools if t["name"] not in ("scene", "done", "define_routine", "run_routine",
                                                                        "define_reflex", "remove_reflex")]
            errs = rt.validate(tc.args, prim)
            if errs:
                return [{"type": "text", "text": "routine rejected: " + "; ".join(errs)}]
            r = rt.make(tc.args, dict(phase=self.phase, attempt=self.k, seed=self.cfg.seed, where="attempt"))
            self.mem.routines[r.name] = r
            return [{"type": "text", "text": f"routine {r.name} saved ({len(r.steps)} steps)."}]
        if self.use_routines and tc.name == "run_routine":
            return self._run_routine(tc.args)
        return super().run_tool(tc)

    def _run_routine(self, args):
        """A1s semantics (scripts/forceharness/session.py SessionEpisode.run_routine with cond A1s)."""
        self.n_routine_runs += 1
        r = self.mem.routines.get(args.get("name"))
        if r is None:
            self.n_tool_calls += 1
            return [{"type": "text", "text": f"tool error: no routine named {args.get('name')!r}"}]
        params = {**r.params, **{k: v for k, v in (args.get("params") or {}).items() if k in r.params}}
        last = self.reports[-1] if self.reports else None
        if not all(rt.holds(c, last, self.prims.grip_closed) for c in r.applies_if):
            self.n_tool_calls += 1
            return [{"type": "text", "text": f"routine {r.name} -> not_applicable (applies_if does not hold; nothing moved)"}]
        t0, parts, status, n_exec = self.sim.sim_time, [], None, 0
        for i, s in enumerate(r.steps):
            if self.n_tool_calls >= self.cfg.max_tool_calls:
                status = "action_budget"; break
            if self.sim.sim_time - t0 > r.timeout_s:
                status = "timeout"; break
            n_rep = len(self.reports)
            parts.append({"type": "text", "text": f"[routine {r.name}, step {i}]"})
            parts += self.run_tool(ToolCall(id=f"{r.name}-{i}", name=s["tool"], args=rt.bind(s.get("args"), params)))
            n_exec += 1
            if len(self.reports) == n_rep and s["tool"] not in ("set_grip_force", "recover_grip"):
                status = f"error at step {i}"; break
            rep = self.reports[-1] if self.reports else None
            hit = [j for j, c in enumerate(r.fail_if) if rt.holds(c, rep, self.prims.grip_closed)]
            if hit:
                status = f"failed (fail_if {hit[0]} held at step {i})"; break
        if status is None and r.success_if:
            ok = all(rt.holds(c, self.reports[-1] if self.reports else None, self.prims.grip_closed) for c in r.success_if)
            status = "success" if ok else "completed (success_if did not hold after the last step)"
        status = status or "completed"
        r.runs.append(dict(phase=self.phase, attempt=self.k, seed=self.cfg.seed, status=status.split(" ")[0], steps=n_exec))
        parts.append({"type": "text", "text": f"routine {r.name} -> {status} after {n_exec} of {len(r.steps)} steps"})
        return parts


def review(ep: SessionReflexEpisode, rec, turns: int, notes_max: int) -> Dict[str, Any]:
    tools = [dict(NOTES_SCHEMA, description=NOTES_SCHEMA["description"].format(n=notes_max))]
    if ep.arm.acquire:
        tools.append(rx.DEFINE_REFLEX_SCHEMA); tools.append(rx.REMOVE_REFLEX_SCHEMA)
    if ep.use_routines:
        tools.append(rt.DEFINE_SCHEMA_LAST)
    tools.append(END_SCHEMA)
    what = "notes" + (" and reflexes" if ep.arm.acquire else "") + (" and routines" if ep.use_routines else "")
    ep.messages.append({"role": "user", "parts": [{"type": "text", "text":
        f"Practice attempt {ep.k + 1} of {ep.n} is over (stopped: {rec['stop_reason']}). Task check: "
        f"{'PASSED' if rec['success'] else 'FAILED'}. Update your {what} for the next attempts, then call end_review."}]})
    u = dict(calls=0, tin=0, tout=0, tcache=0)
    t0 = time.time()
    for _ in range(turns):
        resp = ep.agent.decide(dict(messages=ep.messages, tools=tools))
        u["calls"] += 1; u["tin"] += resp.usage_in; u["tout"] += resp.usage_out; u["tcache"] += getattr(resp, "cache_read", 0)
        ep.messages.append({"role": "assistant", "text": resp.text, "tool_calls": resp.tool_calls})
        if not resp.tool_calls:
            ep.messages.append({"role": "user", "parts": [{"type": "text", "text": "Please call a tool (end_review when finished)."}]})
            continue
        end = False
        for tc in resp.tool_calls:
            if tc.name == "write_notes" and "text" in tc.args:
                ep.mem.notes = str(tc.args["text"])[:notes_max]; out = f"notes saved ({len(ep.mem.notes)} characters)."
            elif tc.name == "define_reflex" and ep.arm.acquire:
                ep.phase = "practice"; out = ep.define(tc.args)
            elif tc.name == "remove_reflex" and ep.arm.acquire:
                out = ep.remove(tc.args)
            elif tc.name == "define_routine" and ep.use_routines:
                errs = rt.validate(tc.args, [t["name"] for t in ep.tools if t["name"] not in ("scene", "done")])
                if errs:
                    out = "routine rejected: " + "; ".join(errs)
                else:
                    r = rt.make(tc.args, dict(phase="practice", attempt=ep.k, seed=ep.cfg.seed, where="review"))
                    ep.mem.routines[r.name] = r; out = f"routine {r.name} saved."
            elif tc.name == "end_review":
                end, out = True, "review ended"
            else:
                out = f"tool error: {tc.name} is not available in the review"
            ep.messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "parts": [{"type": "text", "text": out}]})
        if end:
            break
    u["wall_s"] = round(time.time() - t0, 1)
    return u


def cost(tin, tout, tcache, price):
    return ((tin - tcache) * price["in"] + tcache * price["cached_in"] + tout * price["out"]) / 1e6


def run_attempt(cfg, arm_cfg, agent, mem, task, seed, phase, k, n, out: Path):
    import stage0
    ep_kw = dict(cfg["episode"])
    hz_ = int(ep_kw.pop("control_freq", 100))
    from forceharness.agent.loop import EpisodeConfig
    ec = EpisodeConfig(task=task, model=cfg["model"]["name"], interface="force", seed=seed, run_name=f"{phase}{k}",
                       out_dir=str(out / "transcripts"), fmt="phys2", vision=False, **ep_kw)
    sim = stage0.make_sim(task, ec, hz_)
    arm_kw = {k_: v for k_, v in arm_cfg.items() if k_ in {f.name for f in dataclasses.fields(hz.Arm)}}
    tn = cfg.get("_tuned", {}).get(arm_cfg.get("tuned_as", ""), {})
    if tn.get("reflex_overrides"):
        arm_kw["reflex_overrides"] = {**arm_kw.get("reflex_overrides", {}), **tn["reflex_overrides"]}
    arm = hz.Arm(**arm_kw)
    ep = SessionReflexEpisode(sim, agent, ec, arm, mem, phase, k, n, bool(arm_cfg.get("routines")), arm_cfg.get("acquire_signals"))
    rec = ep.run()
    rv = review(ep, rec, cfg["review_turns"], cfg["notes_max_chars"]) if phase == "practice" else dict(calls=0, tin=0, tout=0, tcache=0, wall_s=0.0)
    ep._save(rec)
    sim.close()
    row = {k_: rec[k_] for k_ in ("task", "seed", "arm", "phase", "success", "claimed_success", "false_claim", "stop_reason",
                                  "error", "drops", "max_slip_mm", "damage", "crushed", "peak_pad_N", "reflex_fires",
                                  "reflex_false", "reflex_recovered", "reflex_escalations", "reflex_latency_med_s",
                                  "reflex_paused_s", "invoked_recoveries", "gate_rejects", "gate_forced_accept", "sim_time_s",
                                  "n_tool_calls", "n_define", "n_define_err", "library")}
    row.update(k=k, attempt_calls=rec["n_model_calls"], attempt_tin=rec["tokens_in"], attempt_tout=rec["tokens_out"],
               model_calls=rec["n_model_calls"] + rv["calls"], tokens_in=rec["tokens_in"] + rv["tin"],
               tokens_out=rec["tokens_out"] + rv["tout"], tokens_cached=rec["tokens_cache_read"] + rv["tcache"],
               review_calls=rv["calls"], routine_runs=ep.n_routine_runs, n_routines=len(mem.routines),
               n_reflexes=len(mem.reflexes), notes_chars=len(mem.notes), wall_s=round(rec["wall_time_s"] + rv["wall_s"], 1),
               fires=rec["fires"], gate_log=rec["gate_log"])
    row["cost_usd"] = round(cost(row["tokens_in"], row["tokens_out"], row["tokens_cached"], cfg["price"]), 4)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mock", action="store_true", help="scripted stand-in agent, no API calls (wiring check only)")
    ap.add_argument("--bypass-gate", action="store_true", help="run although the stage-0 gate has not passed (recorded in config.json)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    gate = cfg.get("requires_go")
    if gate and not a.mock and not a.bypass_gate:      # PROTOCOL: paid LLM stages stay blocked until stage 0 opens the gate
        ap_ = Path(gate["analysis"])
        ok = ap_.exists() and bool(json.loads(ap_.read_text()).get("go_no_go", {}).get(gate["key"]))
        if not ok:
            raise SystemExit(f"BLOCKED: {gate['key']} is not true in {ap_} (run stage 0 and analyze_reflex.py first; "
                             "docs/reflex/PROTOCOL.md). Use --mock for wiring checks.")
    if cfg.get("tuned"):
        tp = Path(cfg["tuned"])
        if not tp.exists() and not a.mock:
            raise SystemExit(f"missing {tp}: run scripts/reflex/tune.py first")
        cfg["_tuned"] = json.loads(tp.read_text()) if tp.exists() else {}
    arms = {x["name"]: x for x in cfg["arms"]}
    if a.arm not in arms:
        raise SystemExit(f"unknown arm {a.arm}; config has {list(arms)}")
    arm_cfg = arms[a.arm]
    sd = cfg["sessions"][a.session]
    out = Path(a.out) / f"{a.arm}_s{a.session}"
    if (out / "attempts.jsonl").exists():
        raise SystemExit(f"{out} already has results; use a new --out (sessions cannot resume: memory is sequential)")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(dict(cfg=cfg, args=vars(a), config_sha256=hashlib.sha256(
        Path(a.config).read_bytes()).hexdigest()), indent=1))
    if a.mock:
        import scripted
        agent = None
    else:
        import forceharness
        from dotenv import load_dotenv
        from forceharness.agent.llm import LLMClient
        from session import CountingAgent
        load_dotenv(Path(forceharness.__file__).resolve().parents[1] / ".env")
        m = cfg["model"]
        agent = CountingAgent(LLMClient(model=m["name"], provider=m["provider"], max_tokens=m["max_tokens"]))
    mem, spent = Memory(), 0.0
    for phase in ("practice", "heldout"):
        seeds = sd[phase]
        for k, seed in enumerate(seeds):
            task = sd.get(f"{phase}_task", cfg["task"]) if isinstance(sd.get(f"{phase}_task", cfg["task"]), str) else sd[f"{phase}_task"][k]
            if spent >= cfg["budget_usd_per_session"]:
                row = dict(arm=a.arm, phase=phase, k=k, seed=seed, task=task, stop_reason="session_budget_exhausted")
            else:
                ag = scripted.TransportPolicy(invoke=bool(arm_cfg.get("invoked"))) if a.mock else agent
                row = run_attempt(cfg, arm_cfg, ag, mem, task, seed, phase, k, len(seeds), out)
                spent += row["cost_usd"]
            with open(out / "attempts.jsonl", "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            (out / f"notes_{phase}{k}.txt").write_text(mem.notes)
            print(json.dumps({x: row.get(x) for x in ("arm", "phase", "k", "task", "success", "false_claim", "drops",
                                                      "reflex_fires", "model_calls", "tokens_in", "cost_usd")}), flush=True)
    (out / "library.json").write_text(json.dumps(dict(
        reflexes={n: dataclasses.asdict(r) for n, r in mem.reflexes.items()},
        routines={n: dataclasses.asdict(r) for n, r in mem.routines.items()}), indent=1, default=str))


if __name__ == "__main__":
    main()
