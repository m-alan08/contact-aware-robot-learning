"""Physical and visual distribution shifts for UniVTAC (E4), applied at launch by wrapping UniVTAC classes, so the
unmodified environment stays exactly what it is (UniVTAC's files are not edited).

What UniVTAC exposes (code at the pinned commit; docs/tactile_wam/CLOSED_LOOP_AUDIT.md):
  friction  object contacts are IPC (libuipc): cfg.uipc_sim.contact.default_friction_ratio, set per task before
            BaseTask.__init__ (pull_out_key 2.0, insert_HDMI 2.5, ...). PhysX contacts (robot, plate) use
            cfg.sim.physics_material.{static,dynamic}_friction. Both are scaled by the same factor, AFTER the task's own
            setting (multiplicative, so each task keeps its relative value).
  mass      objects are affine bodies whose mass comes from `density` in ActorManager.add_from_usd_file. Only the
            manipulated object of each task (MANIPULATED) is scaled; fixtures (density 1e5) are left alone.
  gel       the GelSight pad is a Stable Neo-Hookean solid (youngs_modulus 0.1 in create_tactile_cfg). Scaling it is a
            SENSOR compliance shift: it changes how much the gel deforms, hence the tactile image. Object compliance is
            not supported (objects are affine bodies).
  light     cfg.light.spawn.intensity (dome light) scales scene illumination (a visual shift).
  texture   cfg.random_texture (UniVTAC's own random-texture switch; a visual shift).
Visual occlusion is client-side (interventions "occlude" on a camera), labelled as rendering-level, not physical.

Levels are fixed here BEFORE any run and do not depend on model performance (PAPER_PLAN.md, E4). They span ordinary
physical variation for the object class, not a search for where a model fails:
  friction x0.5 / x2 (dry plastic-on-plastic to rubberised contact, relative to each task's own value);
  mass x0.3 / x3 (hollow vs solid parts of the same geometry);
  gel modulus x0.5 / x2 (the range between common silicone elastomers used for gel pads);
  light x0.3 (dim scene); random_texture on.
"""
from __future__ import annotations

import functools
import json
import sys
from typing import Any, Dict

LEVELS: Dict[str, Dict[str, Any]] = {
    "nominal": {},                                                   # no patch at all: the unmodified environment
    "identity": dict(friction=1.0, mass=1.0, gel=1.0, light=1.0),    # every wrapper installed, every factor 1 (control)
    "friction_low": dict(friction=0.5), "friction_high": dict(friction=2.0),
    "mass_low": dict(mass=0.3), "mass_high": dict(mass=3.0),
    "gel_soft": dict(gel=0.5), "gel_stiff": dict(gel=2.0),
    "light_dim": dict(light=0.3), "texture_random": dict(texture=True),
}
MANIPULATED = {"insert_hole": ["prism"], "insert_tube": ["prism"], "insert_HDMI": ["prism"], "pull_out_key": ["key"],
               "lift_bottle": ["bottle"], "lift_can": ["can_d"], "put_bottle_in_shelf": ["bottle"], "grasp_classify": []}
PINNED = {"main": "0dafa10262e22f486f160a55d6f11aeab12d8e7b", "isaac51": "d541e5568227ca3b66104d294f63c80acad7c52c"}


def _manipulated(task: str, name: str) -> bool:
    return any(name == p or (p.endswith("_d") and name.startswith(p)) for p in MANIPULATED.get(task, []))


def install(level: str, task: str, base_task_cls, actor_manager_cls, modules=None) -> Dict[str, Any]:
    """Wrap BaseTask.__init__, ActorManager.add_from_usd_file and every module-level create_tactile_cfg. Returns the
    provenance record that is filled in as values are applied. 'nominal' installs nothing."""
    shift = LEVELS[level]
    prov: Dict[str, Any] = dict(level=level, task=task, factors=dict(shift), applied={})
    if level == "nominal":
        return prov
    f, m, g, L = shift.get("friction", 1.0), shift.get("mass", 1.0), shift.get("gel", 1.0), shift.get("light", 1.0)

    orig_init = base_task_cls.__init__

    @functools.wraps(orig_init)
    def init(self, cfg, *a, **kw):
        c = cfg.uipc_sim.contact
        before = dict(uipc_friction=getattr(c, "default_friction_ratio", None),
                      physx_static=cfg.sim.physics_material.static_friction, physx_dynamic=cfg.sim.physics_material.dynamic_friction,
                      light=cfg.light.spawn.intensity, random_texture=cfg.random_texture)
        if getattr(c, "default_friction_ratio", None) is not None:
            c.default_friction_ratio = c.default_friction_ratio * f
        cfg.sim.physics_material.static_friction *= f
        cfg.sim.physics_material.dynamic_friction *= f
        cfg.light.spawn.intensity *= L
        if "texture" in shift:
            cfg.random_texture = bool(shift["texture"])
        prov["applied"]["cfg"] = dict(before=before, after=dict(
            uipc_friction=getattr(c, "default_friction_ratio", None), physx_static=cfg.sim.physics_material.static_friction,
            physx_dynamic=cfg.sim.physics_material.dynamic_friction, light=cfg.light.spawn.intensity, random_texture=cfg.random_texture))
        orig_init(self, cfg, *a, **kw)
        if hasattr(self, "metadata"):
            self.metadata["shift"] = json.loads(json.dumps(prov, default=str))
    base_task_cls.__init__ = init

    orig_add = actor_manager_cls.add_from_usd_file

    @functools.wraps(orig_add)
    def add(self, name, asset_path, pose, constitution_cfg=None, density=1e3):
        if _manipulated(task, name):
            prov["applied"].setdefault("mass", []).append(dict(name=name, density_before=density, density_after=density * m))
            density = density * m
        return orig_add(self, name, asset_path, pose, constitution_cfg=constitution_cfg, density=density)
    actor_manager_cls.add_from_usd_file = add

    for mod in list((modules or sys.modules).values()):
        fn = getattr(mod, "create_tactile_cfg", None)
        if fn is None or getattr(fn, "_shift_wrapped", False):
            continue

        @functools.wraps(fn)
        def tac(*a, _fn=fn, **kw):
            out = _fn(*a, **kw)
            cc = out.gelpad_cfg.constitution_cfg
            prov["applied"].setdefault("gel", []).append(dict(before=cc.youngs_modulus, after=cc.youngs_modulus * g))
            cc.youngs_modulus = cc.youngs_modulus * g
            return out
        tac._shift_wrapped = True
        setattr(mod, "create_tactile_cfg", tac)
    return prov
