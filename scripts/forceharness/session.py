"""Track A session runner on ForceHarness HiddenPhys.

One session = n practice attempts that carry memory (each on a fresh initial state, followed by the task-check result
and a short review in which the agent may rewrite its notes), then n held-out attempts with the memory frozen and no
feedback. Conditions differ in one capability:
  A0: notes memory (write_notes in the review).
  A1: A0 + define_routine / run_routine (routines.py), run locally by the harness.
  B1: A0 + one surface-reference line in every primitive result (evidence.py); Track B, compared with A0.
  A0r: identical to A0 (a replicate arm that measures arm-to-arm variance; A-003).
  A1s: A1 with success_if judged once, after the last step (A-003).
Every executed primitive, inside a routine or not, counts toward the same physical action budget (max_tool_calls).

  python scripts/forceharness/session.py --config configs/a001.yaml --cond A1 --block sessions --session 0 --out results/a001
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import forceharness
import yaml
from dotenv import load_dotenv
from forceharness.agent.llm import LLMClient, ToolCall
from forceharness.agent.loop import Episode, EpisodeConfig, LLMAgent
from forceharness.eval.runner import _make_sim

import evidence as ev
import routines as rt

NOTES_SCHEMA = dict(name="write_notes", description="Replace your session notes. They are shown to you at the start of "
                    "every later attempt in this session. Longer text is cut at {n} characters.",
                    parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})
END_SCHEMA = dict(name="end_review", description="Finish the review.", parameters={"type": "object", "properties": {}})
NON_PRIM = {"scene", "done", "define_routine", "run_routine"}
ROUTINE_SCHEMA = {"A1": rt.DEFINE_SCHEMA, "A1s": rt.DEFINE_SCHEMA_LAST}     # conditions that get routines


@dataclasses.dataclass
class Session:
    cond: str
    notes: str
    lib: Dict[str, rt.Routine]
    phase: str          # practice / heldout
    k: int              # attempt index within the phase
    n: int
    seed: int


class CountingAgent(LLMAgent):
    """LLMAgent that also records cached input tokens from the OpenAI-compatible usage block."""

    def decide(self, ctx):
        r = self.client.chat(ctx["messages"], ctx["tools"])
        det = r.raw["usage"]["prompt_tokens_details"]
        r.cache_read = int((det["cached_tokens"] if det else 0) or 0)
        return r


class SessionEpisode(Episode):
    def __init__(self, sim, agent, cfg, sess: Session, notes_max: int):
        super().__init__(sim, agent, cfg)
        self.sess = sess
        self.notes_max = notes_max
        self.n_define = self.n_define_err = self.n_runs = 0
        self.prim_names = [t["name"] for t in self.tools if t["name"] not in NON_PRIM]
        if sess.cond in ROUTINE_SCHEMA:
            extra = ([ROUTINE_SCHEMA[sess.cond]] if sess.phase == "practice" else []) + [rt.RUN_SCHEMA]
            self.tools = self.tools[:-1] + extra + self.tools[-1:]

    def system_prompt(self) -> str:
        s = self.sess
        if s.phase == "practice":
            head = (f"Learning session: this is practice attempt {s.k + 1} of {s.n} on this task. Every attempt starts from a "
                    "new random initial state. After the attempt you are told whether the task check passed, and you can "
                    "update your notes for later attempts.")
        else:
            head = (f"Learning session: this is test attempt {s.k + 1} of {s.n}. Every attempt starts from a new random "
                    "initial state. There is no feedback after test attempts. Use what you learned in practice.")
        txt = super().system_prompt() + "\n\n" + head
        txt += "\n\nYour notes from earlier attempts:\n" + (s.notes or "(none yet)")
        if s.cond in ROUTINE_SCHEMA:
            txt += ("\n\nRoutines: you can run routines (run_routine)" +
                    (" and define them (define_routine)" if s.phase == "practice" else "") + ". Your routines:\n" +
                    ("\n".join(r.listing() for r in s.lib.values()) or "(none yet)"))
        return txt

    def run_tool(self, tc: ToolCall) -> List[Dict[str, Any]]:
        if tc.name == "define_routine":
            self.n_tool_calls += 1
            return [{"type": "text", "text": self.define(tc.args, "attempt")}]
        if tc.name == "run_routine":
            return self.run_routine(tc.args)
        n_rep = len(self.reports)
        parts = super().run_tool(tc)
        if self.sess.cond == "B1" and len(self.reports) > n_rep:          # B1: one line before the robot-state line
            parts.insert(len(parts) - 1, {"type": "text", "text": ev.surface_line(self.reports)})
        return parts

    def define(self, spec: Dict[str, Any], where: str) -> str:
        self.n_define += 1
        errs = rt.validate(spec, self.prim_names)
        if errs:
            self.n_define_err += 1
            return "routine rejected: " + "; ".join(errs)
        s = self.sess
        r = rt.make(spec, dict(phase=s.phase, attempt=s.k, seed=s.seed, where=where, turn=len(self.messages)))
        s.lib[r.name] = r
        return f"routine {r.name} saved ({len(r.steps)} steps)."

    def run_routine(self, args: Dict[str, Any]) -> List[Dict[str, Any]]:
        self.n_runs += 1
        name = args.get("name")
        if name not in self.sess.lib:
            self.n_tool_calls += 1
            return [{"type": "text", "text": f"tool error: no routine named {name!r}"}]
        r = self.sess.lib[name]
        over = args.get("params") or {}
        bad = [k for k in over if k not in r.params]
        if bad:
            self.n_tool_calls += 1
            return [{"type": "text", "text": f"tool error: unknown parameter(s) {bad}; valid: {list(r.params)}"}]
        params = {**r.params, **over}
        last = self.reports[-1] if self.reports else None
        if not all(rt.holds(c, last, self.prims.grip_closed) for c in r.applies_if):
            self.n_tool_calls += 1
            status, n_exec = "not_applicable (applies_if does not hold; nothing moved)", 0
            r.runs.append(dict(phase=self.sess.phase, attempt=self.sess.k, seed=self.sess.seed, status="not_applicable", steps=0, sim_time=0.0))
            return [{"type": "text", "text": f"routine {name} -> {status}"}]
        t0, parts, status, n_exec = self.sim.sim_time, [], None, 0
        for i, s in enumerate(r.steps):
            if self.n_tool_calls >= self.cfg.max_tool_calls:
                status = "action_budget"
                break
            if self.sim.sim_time - t0 > r.timeout_s:
                status = "timeout"
                break
            a = rt.bind(s.get("args"), params)
            n_rep = len(self.reports)
            parts.append({"type": "text", "text": f"[routine {name}, step {i}]"})
            parts += super().run_tool(ToolCall(id=f"{name}-{i}", name=s["tool"], args=a))
            n_exec += 1
            if len(self.reports) == n_rep:
                status = f"error at step {i}"
                break
            rep = self.reports[-1]
            hit = [j for j, c in enumerate(r.fail_if) if rt.holds(c, rep, self.prims.grip_closed)]
            if hit:
                status = f"failed (fail_if {hit[0]} held at step {i})"
                break
            if self.sess.cond != "A1s" and r.success_if and all(rt.holds(c, rep, self.prims.grip_closed) for c in r.success_if):
                status = "success"
                break
        if status is None and self.sess.cond == "A1s" and r.success_if:     # judged on the last step only
            ok = all(rt.holds(c, self.reports[-1], self.prims.grip_closed) for c in r.success_if)
            status = "success" if ok else "completed (success_if did not hold after the last step)"
        if status is None:
            status = "completed (success_if never held)" if r.success_if else "completed"
        r.runs.append(dict(phase=self.sess.phase, attempt=self.sess.k, seed=self.sess.seed, status=status.split(" ")[0],
                           steps=n_exec, sim_time=round(self.sim.sim_time - t0, 2)))
        parts.append({"type": "text", "text": f"routine {name} -> {status} after {n_exec} of {len(r.steps)} steps"})
        return parts


def review(ep: SessionEpisode, rec: Dict[str, Any], turns: int) -> Dict[str, Any]:
    """After a practice attempt: tell the agent the task-check result and let it rewrite notes (and routines in A1)."""
    s = ep.sess
    tools = [dict(NOTES_SCHEMA, description=NOTES_SCHEMA["description"].format(n=ep.notes_max))]
    tools += [ROUTINE_SCHEMA[s.cond]] if s.cond in ROUTINE_SCHEMA else []
    tools += [END_SCHEMA]
    what = "notes" + (" and routines (define_routine saves a sequence of steps that the harness then runs with one "
                      "run_routine call)" if s.cond in ROUTINE_SCHEMA else "")   # A-001 amendment 1 (after session 0)
    ep.messages.append({"role": "user", "parts": [{"type": "text", "text":
        f"Practice attempt {s.k + 1} of {s.n} is over (stopped: {rec['stop_reason']}). Task check: "
        f"{'PASSED' if rec['success'] else 'FAILED'}. Update your {what} for the next attempts, then call end_review."}]})
    u = dict(calls=0, tin=0, tout=0, tcache=0)
    t0 = time.time()
    for _ in range(turns):
        resp = ep.agent.decide(dict(messages=ep.messages, tools=tools))
        u["calls"] += 1
        u["tin"] += resp.usage_in
        u["tout"] += resp.usage_out
        u["tcache"] += resp.cache_read
        ep.messages.append({"role": "assistant", "text": resp.text, "tool_calls": resp.tool_calls})
        if not resp.tool_calls:
            ep.messages.append({"role": "user", "parts": [{"type": "text", "text": "Please call a tool (end_review when finished)."}]})
            continue
        end = False
        for tc in resp.tool_calls:
            if tc.name == "write_notes" and "text" not in tc.args:      # malformed model call: answer it, as ForceHarness does
                out = f"tool error: write_notes needs a text argument (got {sorted(tc.args)})"
            elif tc.name == "write_notes":
                s.notes = str(tc.args["text"])[:ep.notes_max]
                out = f"notes saved ({len(s.notes)} characters)."
            elif tc.name == "define_routine" and s.cond in ROUTINE_SCHEMA:
                out = ep.define(tc.args, "review")
            elif tc.name == "end_review":
                end, out = True, "review ended"
            else:
                out = f"tool error: {tc.name} is not available in the review"
            ep.messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "parts": [{"type": "text", "text": out}]})
        if end:
            break
    u["wall_s"] = round(time.time() - t0, 1)
    return u


def cost(tin: int, tout: int, tcache: int, price: Dict[str, float]) -> float:
    return ((tin - tcache) * price["in"] + tcache * price["cached_in"] + tout * price["out"]) / 1e6


def run_attempt(cfg: Dict[str, Any], agent, sess: Session, out: Path) -> Dict[str, Any]:
    ec = EpisodeConfig(task=cfg["task"], model=cfg["model"]["name"], interface="force", seed=sess.seed,
                       run_name=f"{sess.phase}{sess.k}", out_dir=str(out / "transcripts"), **cfg["episode"])
    t0 = time.time()
    sim = _make_sim(cfg["task"], ec, "robosuite")
    reset_s = time.time() - t0
    ep = SessionEpisode(sim, agent, ec, sess, cfg["notes_max_chars"])
    rec = ep.run()
    rv = review(ep, rec, cfg["review_turns"]) if sess.phase == "practice" else dict(calls=0, tin=0, tout=0, tcache=0, wall_s=0.0)
    ep._save(rec)                    # transcript again, now with the review
    sim.close()
    row = dict(cond=sess.cond, phase=sess.phase, k=sess.k, seed=sess.seed, success=rec["success"],
               claimed=rec["claimed_success"], stop_reason=rec["stop_reason"], error=rec["error"],
               model_calls=rec["n_model_calls"] + rv["calls"], tokens_in=rec["tokens_in"] + rv["tin"],
               tokens_out=rec["tokens_out"] + rv["tout"], tokens_cached=rec["tokens_cache_read"] + rv["tcache"],
               actions=ep.n_tool_calls, prims=len(ep.reports), sim_s=rec["sim_time_s"], wall_s=round(rec["wall_time_s"] + rv["wall_s"], 1),
               reset_s=round(reset_s, 2), review_calls=rv["calls"], routine_defs=ep.n_define, routine_def_errors=ep.n_define_err,
               routine_runs=ep.n_runs, peak_N=rec["peak_wrench_N"], notes_chars=len(sess.notes), n_routines=len(sess.lib))
    row["cost_usd"] = round(cost(row["tokens_in"], row["tokens_out"], row["tokens_cached"], cfg["price"]), 4)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cond", required=True, choices=["A0", "A0r", "A1", "A1s", "B1"])
    ap.add_argument("--block", required=True, choices=["calib", "sessions"])
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", help="bucket configs only: one of the config's tasks")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if "base" in cfg:                    # bucket config: protocol, model, prices and budget come from the base config
        cfg = {**yaml.safe_load((Path(args.config).parent / cfg["base"]).read_text()), **cfg}
    if ("tasks" in cfg) != (args.task is not None) or (args.task is not None and args.task not in cfg["tasks"]):
        raise SystemExit("--task is required for bucket configs (and only for them), and must be one of its tasks")
    if args.task is not None:
        cfg["task"] = args.task
    load_dotenv(Path(forceharness.__file__).resolve().parents[1] / ".env")
    sd = cfg[args.block][args.session]
    out = Path(args.out) / f"{args.cond}_{args.block}{args.session}"
    if (out / "attempts.jsonl").exists():
        raise SystemExit(f"{out} already has results; use a new --out (sessions cannot resume mid-way: memory is sequential)")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(dict(cfg=cfg, args=vars(args), config_sha256=hashlib.sha256(
        Path(args.config).read_bytes()).hexdigest()), indent=1))
    m = cfg["model"]
    agent = CountingAgent(LLMClient(model=m["name"], provider=m["provider"], max_tokens=m["max_tokens"]))
    sess = Session(cond=args.cond, notes="", lib={}, phase="practice", k=0, n=len(sd["practice"]), seed=0)
    spent = 0.0
    for phase in ("practice", "heldout"):
        sess.phase, sess.n = phase, len(sd[phase])
        for k, seed in enumerate(sd[phase]):
            if spent >= cfg["budget_usd_per_session"]:
                row = dict(cond=args.cond, phase=phase, k=k, seed=seed, stop_reason="session_budget_exhausted")
            else:
                sess.k, sess.seed = k, seed
                row = run_attempt(cfg, agent, sess, out)
                spent += row["cost_usd"]
            with open(out / "attempts.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            (out / f"notes_{phase}{k}.txt").write_text(sess.notes)
            print(json.dumps(row), flush=True)
    (out / "library.json").write_text(json.dumps({n: dataclasses.asdict(r) for n, r in sess.lib.items()}, indent=1))


if __name__ == "__main__":
    main()
