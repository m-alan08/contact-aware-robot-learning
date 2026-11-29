"""Closed-loop evaluation of unmodified N0-TWAM checkpoints in UniVTAC, with modality and temporal interventions and
per-step logging. Missing piece audited in docs/tactile_wam/CLOSED_LOOP_AUDIT.md: N0-TWAM ships a hardware-agnostic
streaming client (example_client/closed_loop_client.py: reset -> infer -> execute -> re-ground the KV cache) and
UniVTAC ships a policy interface (policy/<Name>/deploy_policy.py + scripts/eval_policy.py). Nothing connects the
two. NeoSim's clients, which DEPLOY.md points to, are not public (404). This file is that connection.

Mapping (from the checkpoint's own conversion script, norm/convert_univtac_single_rot6d.py):
  top <- observation.head.rgb, wrist_l <- observation.wrist.rgb,
  tactile_a <- tactile.left_tactile.<key>, tactile_b <- tactile.right_tactile.<key> (key "rgb": the model card says
  marker-less rgb),
  state = [ee xyz, rot6d(ee quat wxyz), gripper = embodiment.joint[7]] (10-D, arm 0 of the 20-D vector),
  action: absolute EE target (server de-normalises) -> task.take_action([x, y, z, qw, qx, qy, qz, gripper], 'ee').

Interventions (scripts/tactile_wam/interventions.StreamIntervention: delay, freeze, no_contact) are applied per
modality, and SEPARATELY to the frame sent at inference ("current", which feeds the model's local current-tactile
input and the chunk's cold frame) and to the keyframes sent at commit ("history", which re-ground the KV cache). This
gives the current-vs-history contrast in closed loop.
Scheduling (PR #16): N0-TWAM's protocol forbids mid-chunk interruption (an aborted chunk is not committed and the
episode must end), so call frequency is set per chunk through exec_slots, and observation sampling through the
keyframe rule (uniform, or extra keyframes on tactile change). The step count is fixed per server instance: one server
per step-count arm.

The core (TwamUniVTAC) has no torch, Isaac or UniVTAC import, so it runs under mocks; deploy_policy.py wraps it into
UniVTAC's BasePolicy.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

import interventions as iv

CAM_MAP = {"top": ("observation", "head"), "wrist_l": ("observation", "wrist")}
TAC_MAP = {"tactile_a": ("tactile", "left_tactile"), "tactile_b": ("tactile", "right_tactile")}


def _np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def quat_wxyz_to_rot6d(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / (np.linalg.norm(q) + 1e-12)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R[:, :2].T.reshape(-1)               # first two columns, column-major (norm/README.md item 2)


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 29601
    prompt: str = ""
    tactile_key: str = "rgb"
    exec_slots: int = 0                         # 0 = all slots of each frame (re-plan once per chunk)
    keyframes_per_frame: int = 4
    keyframe_rule: str = "uniform"              # uniform | touch (adds a keyframe when the tactile change exceeds keyframe_touch_thr)
    keyframe_touch_thr: float = 0.01
    interventions: List[Dict[str, Any]] = field(default_factory=list)
    # e.g. [{"kind": "delay", "modality": "tactile", "d": 5, "apply_at": "both"}]; apply_at: current | history | both
    contact_depth_mm: float = 0.5               # sensor-level contact flag: gel indentation from the tactile depth image
    log_dir: Optional[str] = None


class TwamUniVTAC:
    def __init__(self, cfg: Config, client=None, to_action: Optional[Callable] = None):
        """client: a TwamClient (or a test double with the same methods). to_action: numpy [8] -> what
        task.take_action wants (a torch tensor on the task device in UniVTAC; identity in tests)."""
        self.cfg = cfg
        if client is None:
            from closed_loop_client import TwamClient   # N0-TWAM example_client on sys.path (deploy_policy.py does this)
            client = TwamClient(cfg.host, cfg.port, prompt=cfg.prompt, num_arms=1,
                                video_keyframes_per_frame=cfg.keyframes_per_frame, exec_slots=cfg.exec_slots)
        self.client = client
        self._base_keyframe = client.is_keyframe_slot
        self._last_tac = None
        self.to_action = to_action or (lambda a: a)
        self.ivs = []
        for d in cfg.interventions:
            spec = iv.Spec(d["kind"], d.get("modality", "tactile"), d=int(d.get("d", 0)), anchor=d.get("anchor", "onset"),
                           level=float(d.get("level", 0.0)))
            self.ivs.append((spec, d.get("apply_at", "both"), {}))
        self.episode = None
        self.log: List[Dict[str, Any]] = []

    # ---------------------------------------------------------------- observation mapping
    def raw_frames(self, obs) -> Dict[str, Dict[str, np.ndarray]]:
        cams = {k: _np(obs[r][c]["rgb"]) for k, (r, c) in CAM_MAP.items()}
        tac = {k: _np(obs[r][c][self.cfg.tactile_key]) for k, (r, c) in TAC_MAP.items()}
        return dict(cams=cams, tactile=tac)

    def state(self, obs) -> np.ndarray:
        ee, joint = _np(obs["embodiment"]["ee"]).reshape(-1), _np(obs["embodiment"]["joint"]).reshape(-1)
        s = np.zeros(20, np.float32)
        s[:3], s[3:9], s[9] = ee[:3], quat_wxyz_to_rot6d(ee[3:7]), joint[7]
        return s

    def contact(self, obs) -> Optional[bool]:
        """Sensor-level contact flag from the simulated gel depth (if the task exports it); not privileged state."""
        try:
            d = [_np(obs["tactile"][c]["depth"]) for _, (_, c) in TAC_MAP.items()]
        except (KeyError, TypeError):
            return None
        far = max(float(x.max()) for x in d)
        return bool(any(far - float(x.min()) > self.cfg.contact_depth_mm for x in d))

    def _apply(self, frames, contact, where: str):
        """Apply the configured interventions to one observation (each intervention keeps its own stream state per
        application site, so 'current' and 'history' streams advance independently)."""
        out = dict(cams=dict(frames["cams"]), tactile=dict(frames["tactile"]))
        for spec, at, state in self.ivs:
            if at not in (where, "both") or spec.modality == "proprio":
                continue
            group = "tactile" if spec.modality == "tactile" else "cams"
            for k in list(out[group]):
                key = (where, k)
                if key not in state:
                    state[key] = iv.StreamIntervention(spec)
                out[group][k] = state[key](out[group][k], in_contact=contact)
        return out

    def _state_iv(self, s):
        for spec, at, state in self.ivs:
            if spec.modality != "proprio":
                continue
            key = ("current", "state")
            if key not in state:
                state[key] = iv.StreamIntervention(spec)
            s = state[key](s)
        return s

    # ---------------------------------------------------------------- episode loop (one chunk per call)
    def start(self, seed: int):
        self.client.reset(seed=int(seed))
        for _, _, state in self.ivs:
            state.clear()
        self.episode = dict(seed=int(seed), t0=time.time(), chunk=0, slot=0, exec_fail=0, protocol_error=None,
                            touched=False, last_contact=None, contact_frames=0)
        self.log = []

    def step_chunk(self, task, observation) -> bool:
        """Run one chunk bracket. Returns True when the episode should stop (success, step limit or abort)."""
        cfg, ep = self.cfg, self.episode
        c0 = self.contact(observation)
        cur = self._apply(self.raw_frames(observation), c0, "current")
        state = self._state_iv(self.state(observation))
        self._last_tac = cur["tactile"]["tactile_a"]

        def observe():
            o = task._get_observations()
            return tuple(self._apply(self.raw_frames(o), self.contact(o), "history")[g] for g in ("cams", "tactile"))

        def execute(poses, ctx):
            p = poses[0]
            a = np.r_[p.xyz, p.quat_wxyz, [p.gripper]].astype(np.float32)
            exec_ok, ok = task.take_action(self.to_action(a), action_type="ee")
            o = task._get_observations()
            con = self.contact(o)
            ep["exec_fail"] += int(not exec_ok)
            if con:
                ep["touched"], ep["contact_frames"] = True, ep["contact_frames"] + 1
            ep["last_contact"] = con
            self.log.append(dict(seed=ep["seed"], chunk=ep["chunk"], frame=ctx.frame, slot=ctx.slot, step=int(task.take_action_cnt),
                                 action=a.round(5).tolist(), ee=_np(o["embodiment"]["ee"]).round(5).tolist(),
                                 contact=con, exec_ok=bool(exec_ok), success=bool(ok), keyframe=bool(ctx.is_keyframe),
                                 actor={k: _np(v).round(5).tolist() for k, v in (o.get("actor") or {}).items()},
                                 interventions=[s.name + "@" + at for s, at, _ in self.ivs]))
            return bool(ok) or task.take_action_cnt >= task.cfg.step_lim

        if cfg.keyframe_rule == "touch":                                    # extra keyframes on tactile change (causal)
            base = self._base_keyframe

            def kf(slot, spf):
                v = self.raw_frames(task._get_observations())["tactile"]["tactile_a"]
                ch = float(np.abs(v.astype(np.int16) - self._last_tac.astype(np.int16)).mean() / 255.0)
                self._last_tac = v
                return base(slot, spf) or ch > cfg.keyframe_touch_thr
            self.client.is_keyframe_slot = kf
        try:
            res = self.client.run_chunk(cur["cams"], cur["tactile"], state, execute=execute, observe=observe)
        except RuntimeError as e:                                           # failed KV re-grounding: the episode is invalid
            ep["protocol_error"] = str(e)
            return True
        ep["chunk"] += 1
        self.log[-1]["server_timing"] = getattr(res.chunk, "server_timing", None) if self.log else None
        return bool(res.stopped)

    def finish(self, task) -> Dict[str, Any]:
        ep = self.episode
        success = bool(getattr(task, "eval_success", False))
        if ep["protocol_error"]:
            cat = "protocol_error"
        elif success:
            cat = "success"
        elif ep["exec_fail"]:
            cat = "execution_failure"                                       # IK / motion planning refused a target
        elif not ep["touched"]:
            cat = "never_contacted"
        elif ep["last_contact"] is False:
            cat = "contact_lost"
        else:
            ees = np.array([r["ee"][:3] for r in self.log[-max(1, len(self.log) // 4):]])
            cat = "stalled_in_contact" if len(ees) and np.linalg.norm(ees.max(0) - ees.min(0)) < 0.005 else "timeout_in_contact"
        rec = dict(seed=ep["seed"], success=success, category=cat, chunks=ep["chunk"], steps=int(task.take_action_cnt),
                   contact_frames=ep["contact_frames"], exec_failures=ep["exec_fail"], wall_s=round(time.time() - ep["t0"], 1),
                   interventions=[s.name + "@" + at for s, at, _ in self.ivs], exec_slots=self.cfg.exec_slots,
                   keyframe_rule=self.cfg.keyframe_rule, protocol_error=ep["protocol_error"])
        if self.cfg.log_dir:
            d = Path(self.cfg.log_dir); d.mkdir(parents=True, exist_ok=True)
            with open(d / f"steps_seed{ep['seed']}.jsonl", "w") as f:
                for r in self.log:
                    f.write(json.dumps(r, default=str) + "\n")
            with open(d / "episodes.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec
