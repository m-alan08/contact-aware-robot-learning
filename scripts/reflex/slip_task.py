"""Slip-transport benchmark: the smallest MuJoCo extension of ForceHarness HiddenPhys needed for slip experiments.

Built on robosuite Lift (the weight_sort scene), registered into ForceHarness's task table at import; ForceHarness itself
is not modified. What it adds, and why each piece exists:

* grip-force setpoint: ForceHarness grasp is binary at a fixed actuator force range, so grip force is not a decision.
  Here the per-finger force limit of the position-controlled Panda fingers is the grip setpoint (``set_grip_force``).
  The fingers saturate on the object, so the setpoint is the squeezing force (checked in tests).
* hidden friction (cube geom priority, so the cube's friction is used in every finger contact), hidden mass.
* external disturbances: smooth downward/lateral force pulses on the object at fixed times after lift-off (a bump or a
  jerk of the carrier). They push the load beyond what a static grip near the damage limit can hold.
* fragility: sustained squeezing above F_soft accumulates damage (in units of F_req*s, so the budget is comparable
  across masses and frictions); above F_hard, or above D_max damage, the object breaks. Without this, "always grip at maximum" is a trivial solution.

Every hidden value is drawn per seed from the condition's ranges (``CONDITIONS``); held-out conditions shift one range.
Ground truth (slip distance, drops, damage, true pad forces) is written to ``sim.task_state`` for evaluation only.
Sensor models the agent and the reflexes may read are in ``sensors.py``.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Optional

import numpy as np
from forceharness.hiddenphys import tasks as fh_tasks

G = 9.81
CUBE_BODY = "cube_main"
PAD_GEOMS = ("gripper0_right_finger1_pad_collision", "gripper0_right_finger2_pad_collision")
TARGET_XY = np.array([0.0, 0.22])          # placement zone centre (the cube starts near the origin)
ZONE_HALF = 0.06
DEFAULT_GRIP_N = 3.0                       # per-finger force limit at reset (marginal for most draws: slip is likely)
GRIP_MIN_N, GRIP_MAX_N = 0.5, 20.0         # the hardware range of the setpoint
LIFT_CLEAR = 0.03                          # cube more than 3 cm above its rest height counts as lifted


@dataclasses.dataclass(frozen=True)
class Condition:
    """Ranges of the hidden variables (uniform draws).

    Two families (docs/reflex/AUDIT.md section 2):
      "relative" (the first design, CONSTRUCTED): soft/hard are multiples of the hidden static need F_req and are stated
        exactly in the scene, so the stated limit leaks F_req (mass/friction) to within about +-10% to every method.
        Kept as a diagnostic only.
      "absolute" (the primary, physically motivated family, prefix ul_): the break force is an absolute per-object
        threshold drawn independently of mass and friction; fragility is a peak threshold only (no damage integral);
        the scene states only the population range of the break force; the number of disturbance pulses is random.
    """
    mu: tuple = (0.45, 0.8)
    mass: tuple = (0.2, 0.45)
    disturb_g: tuple = (0.5, 0.9)          # pulse peak, as a multiple of the object's weight
    n_pulses: int = 2
    pulse_s: float = 0.5                   # raised-cosine pulse length
    soft: tuple = (1.8, 2.2)               # pad force; holding statically needs about 1.05x (setpoint 1.3x, pad/setpoint 0.8)
    hard: tuple = (3.0, 3.5)
    damage_max: float = 1.0                # damage budget in F_req*s: integral of (pad force - F_soft) / F_req dt
    lateral_frac: float = 0.3              # lateral share of each pulse (random direction)
    hard_abs: Optional[tuple] = None       # absolute family: break threshold range in N (pad force); None = relative family
    n_pulses_range: Optional[tuple] = None # absolute family: number of pulses drawn uniformly from this integer range


CONDITIONS: Dict[str, Condition] = {
    "train": Condition(),
    "lowfric": Condition(mu=(0.25, 0.4)),          # held-out: slipperier
    "heavy": Condition(mass=(0.55, 0.8)),          # held-out: heavier
    "disturb": Condition(disturb_g=(0.9, 1.2), n_pulses=3),   # held-out: stronger and more pulses
    "fragile": Condition(soft=(1.35, 1.5), hard=(2.2, 2.5), damage_max=0.5),   # held-out: narrower force window
    # the condition the reflex question needs: pulses demand more than the sustained limit allows, less than the break
    # limit, so a static grip at the sustained limit fails and only a transient boost can succeed (validity gate, PROTOCOL)
    "window": Condition(disturb_g=(1.2, 1.6), n_pulses=2, soft=(1.2, 1.35), hard=(2.8, 3.2), damage_max=1.2),
    "calm": Condition(n_pulses=0),                 # control: no disturbance (false-trigger rate, nominal cost)
    # ---- physically motivated family (primary). Ranges fixed a priori from the object class (a small 4 cm object of
    # paper, plastic or rubber-coated surface; a gripper of up to about 16 N pad force), committed before any arm was run
    # on them, and never changed in response to results:
    #   friction 0.3-0.9, mass 0.1-0.5 kg -> static need F_req 0.5-8.2 N per finger;
    #   break force 4-10 N per finger (thin-walled or soft objects), independent of mass and friction;
    #   0-3 disturbance pulses of 0.3-1.0 x the object's weight at random times after lift-off.
    # Some seeds are infeasible for any controller (need above the break force); the privileged oracles measure that.
    "ul": Condition(mu=(0.3, 0.9), mass=(0.1, 0.5), disturb_g=(0.3, 1.0), n_pulses_range=(0, 3), hard_abs=(4.0, 10.0),
                    damage_max=None),
    "ul_calm": Condition(mu=(0.3, 0.9), mass=(0.1, 0.5), n_pulses=0, hard_abs=(4.0, 10.0), damage_max=None),
    "ul_lowfric": Condition(mu=(0.2, 0.35), mass=(0.1, 0.5), disturb_g=(0.3, 1.0), n_pulses_range=(0, 3), hard_abs=(4.0, 10.0), damage_max=None),
    "ul_heavy": Condition(mu=(0.3, 0.9), mass=(0.5, 0.8), disturb_g=(0.3, 1.0), n_pulses_range=(0, 3), hard_abs=(4.0, 10.0), damage_max=None),
    "ul_fragile": Condition(mu=(0.3, 0.9), mass=(0.1, 0.5), disturb_g=(0.3, 1.0), n_pulses_range=(0, 3), hard_abs=(2.5, 6.0), damage_max=None),
}
ABSOLUTE = {k for k, c in CONDITIONS.items() if c.hard_abs is not None}


def f_req(mass: float, mu: float) -> float:
    """Per-finger normal force that just holds the object statically (two friction contacts)."""
    return mass * G / (2.0 * mu)


def _ids(sim):
    if not hasattr(sim, "_slip_ids"):
        mj, m = sim.mujoco, sim.m
        sim._slip_ids = dict(
            cube=mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, CUBE_BODY),
            cube_geom=mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "cube_g0"),
            pads=[mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, g) for g in PAD_GEOMS],
            acts=[i for i in range(m.nu) if "gripper" in (mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, i) or "")],
            eef=mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "gripper0_right_eef"))
    return sim._slip_ids


def set_grip_force(sim, force_n: float) -> float:
    """Set the per-finger grip force limit (N); returns the clamped value. Takes effect on the next physics step."""
    f = float(np.clip(force_n, GRIP_MIN_N, GRIP_MAX_N))
    for i in _ids(sim)["acts"]:
        sim.m.actuator_forcerange[i] = [-f, f]
    sim.task_state["grip_setpoint_N"] = f
    return f


def pad_forces(sim) -> List[Dict[str, float]]:
    """True normal / tangential force (N) and contact count of each finger pad on the cube (ground truth; sensors.py
    adds noise and rate limits)."""
    mj, m, d = sim.mujoco, sim.m, sim.d
    ids = _ids(sim)
    out = [dict(fn=0.0, ft=0.0, n=0) for _ in ids["pads"]]
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        g = {int(c.geom1), int(c.geom2)}
        if ids["cube_geom"] not in g:
            continue
        for k, pg in enumerate(ids["pads"]):
            if pg in g:
                mj.mj_contactForce(m, d, i, f6)
                out[k]["fn"] += abs(float(f6[0]))
                out[k]["ft"] += float(np.hypot(f6[1], f6[2]))
                out[k]["n"] += 1
    return out


def rel_cube(sim) -> np.ndarray:
    """Cube position in the world frame minus the tool position (ground truth)."""
    return sim.body_pos(CUBE_BODY) - sim.eef_pos


def _reset(sim, rng):
    cond = CONDITIONS[sim.task.extra["condition"]]
    ids = _ids(sim)
    mu = float(rng.uniform(*cond.mu))
    mass = float(rng.uniform(*cond.mass))
    sim.set_body_mass(CUBE_BODY, mass)
    sim.m.geom_friction[ids["cube_geom"]][0] = mu
    sim.m.geom_priority[ids["cube_geom"]] = 5        # the cube's friction governs its contacts (MuJoCo otherwise takes the max)
    fr = f_req(mass, mu)
    if cond.hard_abs is None:                       # relative family (constructed; leaks F_req through the stated limits)
        soft, hard = float(rng.uniform(*cond.soft)) * fr, float(rng.uniform(*cond.hard)) * fr
        stated = dict(soft=round(soft, 1), hard=round(hard, 1), range=None)
    else:                                           # absolute family: peak threshold only; only the class range is stated
        hard = float(rng.uniform(*cond.hard_abs))
        soft = hard                                 # no sustained-damage regime
        stated = dict(soft=None, hard=None, range=[float(cond.hard_abs[0]), float(cond.hard_abs[1])])
    n_p = int(rng.integers(cond.n_pulses_range[0], cond.n_pulses_range[1] + 1)) if cond.n_pulses_range else cond.n_pulses
    pulses = []
    t = 0.0
    for k in range(n_p):
        t += float(rng.uniform(0.6, 1.4))          # seconds after lift-off
        a = float(rng.uniform(*cond.disturb_g)) * mass * G
        ang = float(rng.uniform(0, 2 * math.pi))
        lat = cond.lateral_frac * a
        pulses.append(dict(t=round(t, 3), f=[lat * math.cos(ang), lat * math.sin(ang), -a]))
        t += cond.pulse_s
    sim.task_state.update(condition=sim.task.extra["condition"], mass=mass, mu=mu, f_req_N=round(fr, 3),
                          f_soft_N=round(soft, 3), f_hard_N=round(hard, 3), damage_max=cond.damage_max, stated=stated,
                          pulses=pulses, pulse_s=cond.pulse_s, damage=0.0, crushed=False, crush_reason=None,
                          lift_t=None, lifted=False, holding=False, drops=0, max_slip_mm=0.0, slip_ref=None, peak_pad_N=0.0,
                          rest_z=float(sim.body_pos(CUBE_BODY)[2]), pulse_active=False, ticks=0)
    set_grip_force(sim, DEFAULT_GRIP_N)


def _step(sim, w):
    """Per control tick: disturbances, damage, drop and slip bookkeeping (ground truth only)."""
    ts = sim.task_state
    ids = _ids(sim)
    ts["ticks"] += 1
    cube_z = float(sim.body_pos(CUBE_BODY)[2])
    pads = pad_forces(sim)
    held = all(p["n"] > 0 for p in pads)
    lifted = cube_z > ts["rest_z"] + LIFT_CLEAR
    closed = float(getattr(sim, "grip_cmd", -1.0)) > 0
    if held and closed and not ts["holding"]:
        ts["holding"] = True
    if ts["holding"] and not held:
        if closed:
            ts["drops"] += 1                       # lost from a closed grip: an unintended drop
        ts["holding"], ts["lifted"], ts["lift_t"], ts["slip_ref"] = False, False, None, None
    if lifted and held and not ts["lifted"]:
        ts["lifted"], ts["lift_t"], ts["slip_ref"] = True, float(sim.sim_time), rel_cube(sim).tolist()
    if ts["slip_ref"] is not None and held:
        slip = float(np.linalg.norm(rel_cube(sim) - np.asarray(ts["slip_ref"]))) * 1000
        ts["max_slip_mm"] = max(ts["max_slip_mm"], round(slip, 2))
    # disturbance pulses (raised cosine), only while lifted
    f = np.zeros(3)
    ts["pulse_active"] = False
    if ts["lift_t"] is not None:
        tl = float(sim.sim_time) - ts["lift_t"]
        for p in ts["pulses"]:
            u = (tl - p["t"]) / ts["pulse_s"]
            if 0.0 <= u <= 1.0:
                f += np.asarray(p["f"]) * 0.5 * (1 - math.cos(2 * math.pi * u))
                ts["pulse_active"] = True
    sim.d.xfrc_applied[ids["cube"], :3] = f
    # fragility
    fn = max(p["fn"] for p in pads)
    ts["peak_pad_N"] = max(ts["peak_pad_N"], round(fn, 3))
    if ts["damage_max"] is not None and fn > ts["f_soft_N"]:
        ts["damage"] = round(ts["damage"] + (fn - ts["f_soft_N"]) / ts["f_req_N"] * sim.dt, 5)
    over_budget = ts["damage_max"] is not None and ts["damage"] > ts["damage_max"]
    if not ts["crushed"] and (fn > ts["f_hard_N"] or over_budget):
        ts["crushed"] = True
        ts["crush_reason"] = "hard_limit" if fn > ts["f_hard_N"] else "damage"


def _success(sim) -> bool:
    ts = sim.task_state
    cube = sim.body_pos(CUBE_BODY)
    in_zone = bool(np.all(np.abs(cube[:2] - TARGET_XY) < ZONE_HALF))
    resting = cube[2] < ts["rest_z"] + 0.01
    released = (sim.gripper_opening or 0) > 0.03 and CUBE_BODY not in sim.gripper_contact_state()["touching"]
    return bool(in_zone and resting and released and not ts["crushed"])


def _scene(sim) -> List[Dict[str, Any]]:
    top = fh_tasks._table_top(sim)
    cube = sim.body_pos(CUBE_BODY)
    pos, yaw = sim.noised("cube", cube, fh_tasks._yaw_from_wxyz(sim.body_quat_wxyz(CUBE_BODY)))
    ts = sim.task_state
    sd = ts["stated"]
    if sd["range"] is None:
        note = (f"fragile: sustained squeezing above about {sd['soft']:.1f} N per finger damages it; above about "
                f"{sd['hard']:.1f} N it breaks at once. Mass and surface friction unknown.")
    else:
        note = (f"fragile: it breaks if a finger squeezes harder than its break force, which for objects of this kind "
                f"lies between {sd['range'][0]:g} and {sd['range'][1]:g} N; its exact break force, mass and surface "
                "friction are unknown.")
    return [dict(name="cube", kind="object", pos=pos.round(4).tolist(), yaw_deg=round(yaw, 1), size_m=0.04, note=note),
            dict(name="target_zone", kind="zone", pos=[float(TARGET_XY[0]), float(TARGET_XY[1]), top], half_size_m=ZONE_HALF),
            dict(name="table", kind="surface", top_z=round(top, 3)),
            dict(name="gripper", kind="tool", grip_force_N=ts.get("grip_setpoint_N"),
                 note=f"grip force setpoint per finger, adjustable {GRIP_MIN_N:g}-{GRIP_MAX_N:g} N with set_grip_force")]


def _truth(sim) -> Dict[str, Any]:
    ts = sim.task_state
    return {k: ts[k] for k in ("damage", "crushed", "drops", "max_slip_mm", "peak_pad_N", "lifted", "pulse_active")}


INSTRUCTION = ("Pick up the cube, carry it to target_zone and set it down gently inside the zone, then release it and move "
               "the gripper up. The cube is fragile (limits in the scene) and its mass and surface friction are unknown. "
               "While you carry it the cube may be bumped by external disturbances, which can make it slip in the "
               "fingers. You can set the grip force with set_grip_force. Call done when finished.")


def _spec(cond: str) -> fh_tasks.TaskSpec:
    name = task_name(cond)
    return fh_tasks.TaskSpec(
        name=name, env_name="Lift", instruction=INSTRUCTION,
        force_role="slip shows in fingertip shear and in the wrist load; friction and mass are hidden; squeezing is limited",
        objects=[dict(label="cube", kind="body", name=CUBE_BODY)],
        reset_hook=_reset, success=_success, describe_scene=_scene, truth_fn=_truth, step_hook=_step,
        extra=dict(condition=cond))


def task_name(cond: str) -> str:
    return "slip_transport" if cond == "train" else ("slip_" + cond if cond.startswith("ul") else f"slip_transport_{cond}")


SLIP_TASKS = {s.name: s for s in (_spec(c) for c in CONDITIONS)}
fh_tasks.TASKS.update(SLIP_TASKS)          # registration: get_task / _make_sim now know these names
