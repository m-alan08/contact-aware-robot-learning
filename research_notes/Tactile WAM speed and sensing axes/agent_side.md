# Agent-side (LLM-harness) interventions for cheaper contact-rich learning and better use of touch

Reading key. Read depth: **[abs]** means arXiv abstract only, fetched through the arXiv API on 2026-11-28 (title and ID verified). **[full]** means full text read through WebFetch, which a small model summarises, so check exact table cells before quoting them. **[repo]** means code or configs read locally (ForceHarness at commit 733407c, or this repo). **[sec]** means a secondary source or search snippet, not verified against the primary source. Loop type: **CL** means closed loop (the agent acts and the result is measured), **OL** means open loop or offline (classification, QA, or analysis of logs). Lines marked "Estimate (ours)" are my numbers, not reported ones. All "Inferences" are mine.

ForceHarness paper ID verified: **arXiv 2611.21099**, "ForceHarness: Turning Force into Action and Physics for Frozen Frontier Models", v1 2026-11-16 ([arXiv](https://arxiv.org/abs/2611.21099)). The repo README cites the same ID ([README @733407c](https://github.com/showlab/ForceHarness/blob/733407c/README.md)).

---

## Ranked catalogue: agent-side axes not yet varied in our setup

### Takeaway
The best-supported axes we have not varied are listed in rank order. (1) A **sound, harness-side insertion verdict** that the agent must act on, because the evidence is strong that external verification works and self-critique fails, and it targets our observed failure (claimed success while the depth line said "not in"). (2) A **persistent contact model** with a hole estimate and its uncertainty. (3) A built-in **"feel around before inserting" localisation routine** with an information-gain stopping rule. (4) **Warm-starting** from earlier sessions' memory with zero practice. (5) An **append-only, structured memory update** in place of the wholesale note rewrite. Four of the tests can first be run offline on logged ContactReports at zero agent cost. A zero-practice control should come before all of them: neither ForceHarness nor our runs have measured whether 5 practice attempts help at all.

### Cited Findings
What our setup has already varied, and what ForceHarness lacks:
- Our arms are A0 (notes memory written in a post-attempt review), A1 (A0 plus define_routine/run_routine), B1 (A0 plus one surface-reference line per primitive result) and A1s (A1 with success_if judged after the last step). Every executed primitive counts toward the same max_tool_calls budget. [repo] ([session.py](../../scripts/forceharness/session.py), lines 4-11)
- `write_notes` *replaces* the session notes wholesale: "Replace your session notes. They are shown to you at the start of…" [repo] ([session.py](../../scripts/forceharness/session.py), line 35)
- Exploratory primitives already exist in ForceHarness. They are `probe` (a tap that returns `contact_found`, `contact_distance_m` and `contact_pos`), `search` (spiral hop or force-guided slide), `move_until_contact`, `slide`, `push`, `insert`, `turn` and `rotate_z`. Every primitive returns a ContactReport with termination, events, wrench rows, peak and mean force, derived signals and physics quantities. [repo] ([library.py @733407c](https://github.com/showlab/ForceHarness/blob/733407c/forceharness/primitives/library.py), lines 1392-1408; [report.py](https://github.com/showlab/ForceHarness/blob/733407c/forceharness/primitives/report.py), lines 28-53)
- ContactReport has a `truth` field that "holds simulator ground truth for evaluation only; no force form ever renders it". Any new verifier or MCP server must keep it out of the agent's view. [repo] ([report.py](https://github.com/showlab/ForceHarness/blob/733407c/forceharness/primitives/report.py), lines 29-31)
- Results so far. Routines did not cut practice cost or raise held-out success beyond the gap between identical arms (A-003, A-006). The surface line did not cut false success claims (B-001, A-005). Stack, wipe and weight sort are at ceiling (A-007, A-009). Test-time token savings were inconclusive (A-008). GLM-5.3 attempts cost about 3 cents each, and door-latch attempts 10-17 cents. [repo] ([REPORT.md](../../REPORT.md), sections 2 and "Rounds 2-5")
- The workspace notes record that no reference framework (RAX, ENPIRE, ASPIRE) has "routines whose applicability, success, failure and timeout are typed conditions over contact events that the harness checks while running them". [repo] ([WORKSPACE.md](../../WORKSPACE.md), lines 58-65)

### Inferences
Ranking criteria: (a) headroom exists only on peg_in_hole_hard (and partly door_latch); (b) strength of the evidence; (c) cost of the cheapest test (offline first); (d) risk of a confound. Costs are Estimate (ours), at GLM-5.3's ~3 cents per peg attempt ([REPORT.md](../../REPORT.md)).

| Rank | Axis | In ForceHarness? | Best evidence (loop) | Tried with force/touch? | Cheapest test | Main risk |
|---|---|---|---|---|---|---|
| 0 (gate) | Practice budget: 0 vs 5 practice attempts | Absent: zero-shot single episodes only | ExpeL, CLIN and Reflexion improve over trials (CL, text/web); FORCA keeps refining over 8-20 real rollouts (CL, force) | FORCA (force records between rollouts) | Run the existing held-out seeds with 0 practice (empty notes), paired with the existing A0 results. About 30-60 attempts, about $1-3 | None. A null result here makes memory-format comparisons moot |
| 1 | Sound harness-side insertion verdict that gates `done` | Partial: `insert` terminations such as seated or jammed exist, but nothing checks the claim | Sound external verifier gains vs self-critique collapse (2402.08115); Inner Monologue success detection (CL); Code-as-Monitor +28.7% success, -31.8% time (CL); AHA +21.4% (CL) | Not as a gate. FORCA and Contact Harness interpret force for contact state | Offline: count logged false claims that a depth-based gate would have blocked ($0). Online: peg, paired seeds, A0 vs A0+gate | Leakage of `truth`; more retries mean more calls; a wrong threshold gets gamed |
| 2 | Persistent contact model: accumulated contact points, surface height, hole posterior with σ | Absent | Active touch localisation (Javdani 1208.6067, Tactile-Filter 2303.06034, MidasTouch 2210.14210; CL, non-LLM); Statler state tracking beats Code-as-Policies (CL, no force); Mem0 >90% token saving vs full context (OL) | Not with an LLM agent. FORCA updates a surface-height estimate inside a rollout | Offline replay: feed logged ContactReports to the estimator and measure the call at which it would have localised the hole ($0, CPU seconds). Then online paired A/B | The estimator does the reasoning, so this tests the harness, not agent learning; a wrong hole model gives confident wrong estimates |
| 3 | Built-in "feel around" routine: `localize_hole` = probes chosen by information gain, plus a stopping rule | Absent. `search` has no estimate and no stopping on confidence | Fishel and Loeb: Bayesian exploration 95.4% with a median of 5 movements, vs 84.1% with a median of 8 for random selection (CL, real); POMDP force search gives shorter search time (CL, sim) | Yes for non-LLM controllers. Not found for LLM agents | Scripted agent first (`--agent scripted`, no LLM, $0): localize+insert vs `search`. Then LLM with vs without the tool | The model may not call it (GLM rarely used routines); it overlaps rank 2 |
| 4 | Warm start: initialise a session from another session's final notes/routines, 0 practice | Absent (no memory) | FORCA: 13 iterations from scratch vs a mean of 2 revisions on a new condition with the retained program (CL, real, force); CLIN zero-shot transfer +4 / +13 (CL); ASPIRE unseen tasks 31% vs 4% (CL) | FORCA | Swap the final memories of existing A-003/A-006 sessions onto other sessions' held-out seeds. Held-out attempts only | Donor quality adds variance; memory tuned to one error regime can mislead |
| 5 | Memory update operator: append-only bullets with IDs (ACE style) or a fixed contact-log schema, vs wholesale rewrite | Absent | ACE: rewriting causes "context collapse" and "brevity bias"; incremental updates give +10.6% on agents (CL); ReasoningBank: strategies from successes and failures beat raw trajectories (CL) | Not found | Offline audit ($0): measure how many numeric contact facts written after attempt k survive to attempt k+2 in existing logs. Online only if loss is high | Longer notes cost more tokens per turn |
| 6 | Harness-written failure summary after each practice attempt (REFLECT style), built from ContactReports | Absent. The review shows only the pass/fail check | REFLECT (CL correction; no numbers in abstract); AHA +21.4% (CL); RoboFAC +29.1% relative (CL); snap-assembly force-profile error states plus extra probing (CL, non-LLM) | Force: snap assembly (non-LLM). LLM: vision and audio only | Offline: check summary labels against `truth` on logged failures ($0). Then a practice-only A/B | The summary can leak the solution (designer bias) |
| 7 | Expert textual skill or expert demonstrations in context (a ceiling for what memory could reach) | Partial: the prompts carry force guidance; no demonstrations | Contact Harness: a single prompt skill gives a 90.7% full-insertion rate (CL, real); Tactile-ETA: two demos plus tactile keyframes take success from 15.75% to 24.00% in sim and 0% to 60% on the real robot (CL) | Yes (both) | Peg, 0 practice, paired seeds: expert skill vs post-practice A0. Demos from the ForceHarness expert on dev seeds 9000-9019 | Not agent learning; prompt tokens |
| 8 | Event-conditioned routines (loops or branches on contact events, checked by the harness) vs linear routines | Absent. Our success_if was misused | ForceHarness Code-as-Policies: one-shot program with force 27/35 vs turn-by-turn 32/35, and peg 0/5 vs 2/5 (CL); ASI verified programmatic skills +23.5% / +11.3% and 10.7-15.3% fewer steps (CL, web) | ForceHarness CaP (force) | Online only (needs physics) | Low prior: two models already showed no routine effect |
| 9 | Force form × tokens in multi-attempt sessions | Form was ablated for success only, on single episodes | ForceHarness Table 6 (CL) | Yes | Offline ($0): re-render logged ContactReports in each `--fmt` and count tokens | Event words alone lost success for small models (0.54 vs 0.70) |
| 10 | Practice curriculum over hole error (e.g. 15, 20, 25 mm) | Absent | Voyager automatic curriculum (CL); CurricuLLM and CLIMB (RL or planning) | Not found | One arm, paired held-out seeds | Easy practice teaches a wrong prior |
| 11 | Reasoning effort or thinking budget | Fixed per model | HAL: higher reasoning effort *reduced* accuracy in most runs (CL) | Not found | Paired seeds, 2 levels | Model-specific |

Implementation sketches, all inside our wrapper ([session.py](../../scripts/forceharness/session.py), [evidence.py](../../scripts/forceharness/evidence.py), [routines.py](../../scripts/forceharness/routines.py)) and not in ForceHarness core. Offline tests can reuse [replay_b1.py](../../scripts/forceharness/replay_b1.py) and [traces.py](../../scripts/forceharness/traces.py), whose names suggest they already replay logged results (not checked):
- **Rank 1 (verdict).** Add `check_seated()`, or make `done` return a harness verdict computed only from rendered quantities: peg tip z relative to the highest surface touched (B1's evidence.py already computes this), the `insert` termination, and lateral displacement. In practice only, require the agent to reply to a "not seated" verdict before `done` is accepted. Never read `ContactReport.truth`.
- **Rank 2 (contact model).** Append every contact position (`probe.contact_pos`, `move_until_contact` end_pos at contact, `search` events, `insert` jam positions) to a per-attempt store. Hold a 2-D grid or particle posterior over the hole's xy within ±30 mm: contact at surface height at (x, y) lowers the probability that the hole is within a radius r of (x, y), and a drop below the surface raises it. Expose `contact_map()` → {n_points, surface_z ± σ, hole_xy ± σ, suggested next probe}, and add one line of it to each result. Note: the hole moves per seed (the error is resampled), so the *map* is per attempt. What persists across attempts is the prior over the error and the procedure.
- **Rank 3 (localize).** `localize_hole(max_probes, sigma_target)` loops `probe()` at the xy that maximises expected entropy reduction under rank 2's posterior (greedy, which Javdani et al. justify through adaptive submodularity) and stops once σ < clearance.
- **Rank 4 (warm start).** Set `Session.notes` and routines from a donor session before the held-out phase. Skip practice.
- **Rank 5 (memory operator).** Replace `write_notes(text)` with `add_note(text)`, `edit_note(id, text)` and `drop_note(id)`, plus optional helpful/harmful counters, or with a fixed schema: measured facts (surface z, hole-offset statistics, jam forces) plus procedures.

---

## Which agent-side interventions have shown gains on manipulation or contact tasks?

### Takeaway
Gains with force or touch for *frozen* LLM/VLM agents come from 2025-2026 harness papers: ForceHarness, Contact Harness, FORCA, Tactile-ETA and VLA-Touch. Each one changes the *interface* (primitives, force translation, textual skills, keyframed demonstrations). None varies learning across attempts as we do. The skill-library, memory and reflection evidence comes almost entirely from text, web, Minecraft or vision-only robot settings. External or sound verification and failure feedback have the most consistent closed-loop gains. Intrinsic self-correction does not.

### Cited Findings
**Force/touch with frozen or lightly adapted models**
- ForceHarness raises GPT-6 Astra's zero-shot real-robot success from 3.3% to 90.0%, and adds 17.5 points on ForceBench and 34.3 points on HiddenPhys (CL). [abs] ([2611.21099](https://arxiv.org/abs/2611.21099))
- Contact Harness uses "reusable, optimized skills" to guide a VLM agent in judging contact state from force, touch and vision, with compliant execution. It reports a 90.7% full-insertion rate across 15 connector types with a single prompt skill, 100% on four other real tasks, and 96.7% on six sim tasks vs at most 68.3% for fine-tuned VLAs (CL). [abs] ([2611.29377](https://arxiv.org/abs/2611.29377)) The agent is a terminal coding agent. The experiments used the Codex CLI with GPT-6 Astra at high reasoning effort. [repo] ([Contact-Harness README](https://github.com/NTUMARS/Contact-Harness))
- FORCA is a coding agent (Claude Fable 5) that writes Python for contact probing (for example `guarded_touch(axis="-z", f_c=3.0)`) and force-responsive motion, and revises it from force records between real rollouts. Versus a vision-only variant of the same agent: drawer success 40% → 100%, door handle 10% → 100%, and contact loss in vase wiping 42.6% → 0.7% (10 trials each, CL, real). Iterations per task were 8-20, at 4-10 min of agent reasoning per iteration. There is no ablation that removes the force logs or the revision loop. [full] ([2610.31841](https://arxiv.org/abs/2610.31841))
- Tactile-ETA adds bilateral tactile observations to in-context expert demonstrations. It keeps the start and end of each movement plus two neighbouring points when the tactile image changes sharply. Success rises from 15.75% to 24.00% across four sim tasks, and from 0% to 60% on real tasks. Results "depend on the sensory content and representation of demonstrations" (CL). [abs] ([2610.27613](https://arxiv.org/abs/2610.27613))
- VLA-Touch uses a pretrained tactile-language model for semantic feedback in high-level planning, plus a diffusion refiner, without fine-tuning the base VLA. It reports better planning efficiency and execution precision; the abstract gives no numbers (CL, real). [abs] ([2507.17294](https://arxiv.org/abs/2507.17294))
- Octopi (GelSight tactile videos plus an LVLM) uses intermediate physical-property predictions to improve tactile reasoning tasks (OL, dataset). [abs] ([2405.02794](https://arxiv.org/abs/2405.02794)) The TVL dataset has 44K vision-touch pairs, 10% labelled by humans (OL). [abs] ([2402.13232](https://arxiv.org/abs/2402.13232))
- Tactile-VLA reports that "the VLM's prior knowledge already contains semantic understanding of physical interaction" and that a few demonstrations activate zero-shot generalisation in contact-rich tasks (CL). [abs] ([2507.09160](https://arxiv.org/abs/2507.09160)) TLA (a trained tactile-language-action model, fingertip peg-in-hole) exceeds 85% on unseen clearances and peg shapes (CL). [abs] ([2503.08548](https://arxiv.org/abs/2503.08548))
- MultiPLY is an embodied LLM, instruction-tuned on 500k interactions, that emits action tokens to gather visual, audio, tactile and thermal observations (CL, sim). [abs] ([2401.08577](https://arxiv.org/abs/2401.08577))
- ELLMER (Nature Machine Intelligence 2025) uses GPT-4 with retrieval over a curated knowledge base of examples, plus force and vision feedback, for coffee making and plate decorating. [sec] ([Crossref record](https://api.crossref.org/works/10.1038%2FS42256-025-01005-X); [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12088599/))

**Skill libraries and code-as-policy**
- Voyager uses an automatic curriculum, a code skill library and iterative prompting with self-verification. It gets 3.3x more unique items and reaches tech-tree milestones up to 15.3x faster, and it reuses the library in a new world (CL, Minecraft). [abs] ([2305.16291](https://arxiv.org/abs/2305.16291))
- Code as Policies [abs] ([2209.07753](https://arxiv.org/abs/2209.07753)), ProgPrompt [abs] ([2209.11302](https://arxiv.org/abs/2209.11302)) and SayCan [abs] ([2204.01691](https://arxiv.org/abs/2204.01691)) show program or affordance grounding without force. RoboCodeX reports state-of-the-art results in sim and on real robots, with no numbers in the abstract. [abs] ([2402.16117](https://arxiv.org/abs/2402.16117))
- Agent Skill Induction (programmatic skills verified during induction) gives +23.5% and +11.3% success and 10.7-15.3% fewer steps on WebArena (CL, web). [abs] ([2504.06821](https://arxiv.org/abs/2504.06821)) Agent Workflow Memory gives +24.6% and +51.1% relative success on Mind2Web and WebArena with fewer steps (CL, web). [abs] ([2409.07429](https://arxiv.org/abs/2409.07429))
- ASPIRE (code-as-policy plus a skill library plus evolutionary search) improves on prior methods by up to 77% on perturbed manipulation, and reaches 31% vs 4% on unseen long-horizon tasks; with Claude Opus 5.5 it hits 99% on LIBERO-Pro (CL, sim). [abs] ([2607.00272](https://arxiv.org/abs/2607.00272)) RAX (coding-agent online exploration compiled into programs) improves on baselines by +37.4% in sim and composes "verified skills from prior exploration sessions" (CL). [abs] ([2610.22496](https://arxiv.org/abs/2610.22496)) ENPIRE is a coding-agent harness with automatic reset and verification that reaches 99% on dexterous real tasks (CL). [abs] ([2606.19980](https://arxiv.org/abs/2606.19980))
- In ForceHarness's own Code-as-Policies baseline (Astra, 5 seeds per task), one-shot programs score 8/35 without force and 27/35 with it; turn-by-turn calls score 32/35, the same as the expert. On peg, one-shot with force is 0/5, turn-by-turn is 2/5 and the expert is 4/5 (CL). [full] ([2611.21099](https://arxiv.org/html/2611.21099))

**Reflection, verification and failure explanation**
- Reflexion stores verbal reflections in episodic memory and reaches 91% pass@1 on HumanEval vs 80% (CL, coding). [abs] ([2303.11366](https://arxiv.org/abs/2303.11366))
- Self-critique causes "significant performance collapse" and a sound external verifier gives "significant performance gains"; "merely re-prompting with a sound verifier maintains most of the benefits" (GPT-4 on Game of 24, graph colouring, STRIPS). [abs] ([2402.08115](https://arxiv.org/abs/2402.08115)) LLMs struggle to self-correct without external feedback and sometimes get worse. [abs] ([2310.01798](https://arxiv.org/abs/2310.01798))
- Inner Monologue: closed-loop language feedback (success detection, scene description) "significantly improves" instruction completion on real tabletop and kitchen tasks (CL). [abs] ([2207.05608](https://arxiv.org/abs/2207.05608))
- REFLECT: LLM failure explanation from a hierarchical summary of multisensory robot experience guides correction planning (RoboFail dataset). [abs] ([2306.15724](https://arxiv.org/abs/2306.15724))
- AHA (failure-reasoning VLM): +10.3% over GPT-4o in-context learning at detection (OL). As feedback inside three LLM/VLM frameworks it raises task success by 21.4% on average (CL). [abs] ([2410.00371](https://arxiv.org/abs/2410.00371))
- RoboFAC: 34.1% higher failure-analysis accuracy than GPT-4o (OL), and a 29.1% relative improvement over four real tasks as an external supervisor (CL). [abs] ([2505.12224](https://arxiv.org/abs/2505.12224))
- Code-as-Monitor (VLM-generated constraint-checking code) gives 28.7% higher success and 31.8% less execution time under severe disturbances (CL). [abs] ([2412.04455](https://arxiv.org/abs/2412.04455)) DoReMi reports higher success and shorter completion with VLM constraint monitoring (CL). [abs] ([2307.00329](https://arxiv.org/abs/2307.00329))
- Pigey (an orchestrator that verifies outcomes and recovers) takes LIBERO-PRO from 12.8% to 53.3% (CL). [abs] ([2607.21725](https://arxiv.org/abs/2607.21725)) AIC MLLM corrects low-level contact poses from earlier failed interactions on articulated objects (CL). [abs] ([2406.11548](https://arxiv.org/abs/2406.11548))
- Snap assembly (non-LLM): fPCA on 6-D force/torque profiles predicts error states before they occur, and "additional probing" is triggered when the estimate is uncertain (CL). [abs] ([2103.13532](https://arxiv.org/abs/2103.13532))

**Probing, active exploration and stopping**
- Interactive planning with LLMs: the LLM gathers missing information with the robot and infers the hidden state (CL). [abs] ([2312.06876](https://arxiv.org/abs/2312.06876))
- KnowNo (conformal prediction for when to ask for help) [abs] ([2307.01928](https://arxiv.org/abs/2307.01928)) and Explore-until-Confident (calibrated stopping avoids stopping too early or exploring too long) [abs] ([2403.15941](https://arxiv.org/abs/2403.15941)).

**Curricula**
- Voyager's automatic curriculum (above). CurricuLLM generates subtask curricula for RL [abs] ([2409.18382](https://arxiv.org/abs/2409.18382)). CLIMB builds planning-domain models continually over a curriculum [abs] ([2410.13756](https://arxiv.org/abs/2410.13756)). Eureka's evolutionary reward code beats experts on 83% of 29 tasks, but it is RL, not in-context [abs] ([2310.12931](https://arxiv.org/abs/2310.12931)).

**Memory formats**
- See the "Structured contact memory" section (ExpeL, CLIN, AutoManual, Dynamic Cheatsheet, ACE, ReasoningBank, Statler, Mem0).

### Inferences
- Every force or touch gain listed above is a single-episode or per-task interface gain. None separates "the agent learns across attempts" from "the interface is better". Our A/B setup (practice → held-out) is unusual, and the literature gives no prior that agent-written memory beats a good interface on contact tasks.
- The B1 result (the agent claimed success while the line said "not in") matches 2402.08115: information the agent may ignore helps less than a sound check that the harness enforces. This is the strongest literature-backed redesign of B1.
- ForceHarness's CaP table suggests coarse open-loop programs (our routines) lose on peg specifically: 0/5 one-shot vs 2/5 turn-by-turn. That fits our routine nulls.

### Gaps
- Voyager's ablation numbers (no skill library, no self-verification) and REFLECT's and VLA-Touch's numbers were not read; I read abstracts only.
- No paper found tests learning across attempts (memory or skills) for an LLM agent *with force*, apart from FORCA's revisions, which have no ablation.
- "Tactile-LLM" as a specific paper was not found. The closest are Octopi, TVL, VLA-Touch's tactile-language model and visuo-tactile zero-shot recognition ([2409.09276](https://arxiv.org/abs/2409.09276), OL) [abs].

---

## What did the ForceHarness paper vary, and which axes did it leave untouched?

### Takeaway
ForceHarness varied the *interface*: force vs no force, the form in which force is rendered, the models (eight OpenAI models plus Claude Fable 5.2), one-shot program vs turn-by-turn calls, and distribution shift. It ran every episode zero-shot and independently. It never varied memory across episodes, number of practice attempts, verification tools, exploratory routines, contact models, reasoning effort within a model, episode budgets or prompt guidance. Its ablations ran in simulation only.

### Cited Findings
- **Form of force** (HiddenPhys, Table 6). Success for GPT-6.1 Sol (70 episodes per row) / five smaller models (125 per row): no force 0.63 / 0.18; event words 0.77 / 0.54; plot 0.90 / 0.56; raw numbers 0.87 / 0.63; derived signals 0.87 / 0.69; quantities L1 0.91 / 0.64; L2 (default, with ±σ) 0.90 / 0.70. Smaller-model decision accuracy is better for L2 than raw (McNemar p = 0.023) and than plots (p = 0.005). Event words cut Lock-handle damage for smaller models from 22/25 to 3/25. [full] ([2611.21099](https://arxiv.org/html/2611.21099))
- **Translation levels L1-L4** were an extra run on weight_sort and com_sort with five GPT-5.x models (8 episodes per cell, seeds 5000-5007), "not reported in the paper". [repo] ([translation_levels.yaml](https://github.com/showlab/ForceHarness/blob/733407c/configs/hiddenphys/translation_levels.yaml))
- **Models.** Main table: Astra 87 → 135/140 and Fable 5.2 96 → 135/140 with zero damage, vs expert 136/140. Sol "nearly matches Astra at about a fifth of the cost". With ForceHarness, Astra costs 45% less per episode, and Fable without force takes about 6x as many calls. GPT-5.4, 5.2 and 5.1 reach 19-21 of 35. [full] ([2611.21099](https://arxiv.org/html/2611.21099)) For the cheap models, "peg_in_hole_hard and door_latch are left out because these models are at the floor there with or without force". [repo] ([force_form_cheap.yaml](https://github.com/showlab/ForceHarness/blob/733407c/configs/hiddenphys/force_form_cheap.yaml))
- **Protocol held fixed.** 40 turns / 80 tool calls / 300 s per episode; no images for frozen models on HiddenPhys; `proprio: minimal`; fixed reasoning effort per model (Astra and Sol low, Fable high, GPT-5.x off). [repo] ([force_form_sol.yaml](https://github.com/showlab/ForceHarness/blob/733407c/configs/hiddenphys/force_form_sol.yaml), [forceharness_other_models.yaml](https://github.com/showlab/ForceHarness/blob/733407c/configs/hiddenphys/forceharness_other_models.yaml)); [full]
- **Granularity (partial).** Code-as-Policies one-shot program vs turn-by-turn (table in the previous section). [repo] ([code_as_policies.yaml](https://github.com/showlab/ForceHarness/blob/733407c/configs/hiddenphys/code_as_policies.yaml)); [full]
- **Distribution shift** (4 tasks, out of 80): Astra+FH 75 → 69, Fable+FH 75 → 71, expert 77 → 68. [full] Peg hole-position error: `peg_in_hole_hard` has `min_scene_noise_pos=0.015`, and a variant with `"ood_of": "peg_in_hole_hard"` uses 0.025. [repo] ([tasks.py](https://github.com/showlab/ForceHarness/blob/733407c/forceharness/hiddenphys/tasks.py), lines 781 and 805)
- **No memory, practice, skill library, reflection or verification tool** appears in the text read. Within an episode the model sees its own call history. [full] Stated limitations: "Model queries add seconds between primitives and preclude reactive coordination", "a fixed menu limits new motion laws", and "our ablations run only in simulation". [full] ([2611.21099](https://arxiv.org/html/2611.21099))
- The real-robot runs used Codex CLI at medium reasoning effort, 10 episodes per task per condition. [full]

### Inferences
- Untouched axes, and therefore open to us: memory format and update operator, number of practice attempts, warm start, verification tools, exploratory routines and contact models, failure summaries, curricula, reasoning effort, episode budget, and token cost per force form (only success was ablated).
- The cheap-model floor on peg and door_latch is a warning for cheap or local agent runners: the one task where we still have headroom is where small models fail.

### Gaps
- The per-task main-table numbers for peg_in_hole_hard (Astra/Fable with ForceHarness) and the absolute tokens and dollars per episode were not in the text read (Figure D1 and Figure D3 are charts).

---

## How do others reduce agent-evaluation variance so a real effect can be detected?

### Takeaway
Pair every arm on the same seeds (common random numbers) and analyse per-seed differences (McNemar or paired bootstrap) with standard errors clustered by session. Add a continuous outcome next to binary success, and stop sequentially. At our noise level, an unpaired 20-point held-out effect needs about 100 independent attempts per arm. With session clustering that becomes about 30-35 five-attempt sessions per arm. A seed-paired design needs about 60-80 pairs. Estimates (ours).

### Cited Findings
- "Adding Error Bars to Evals" gives formulas for measuring differences between two models and for planning an evaluation, treating questions as drawn from a super-population. [abs] ([2411.00640](https://arxiv.org/abs/2411.00640)) Recalled from the full text, not re-read here: clustered SEs, paired-difference analysis, resampling to reduce variance, and power analysis.
- τ-bench introduces pass^k (reliability over k trials). [abs] ([2406.12045](https://arxiv.org/abs/2406.12045)) HAL ran 21,730 rollouts (~$40k) and found higher reasoning effort reduced accuracy in most runs. [abs] ([2510.11977](https://arxiv.org/abs/2510.11977)) "AI Agents That Matter" argues for cost-controlled comparisons and proper holdout sets. [abs] ([2407.01502](https://arxiv.org/abs/2407.01502))
- The Agentic Benchmark Checklist finds task-setup and reward flaws that misestimate performance by up to 100% relative. [abs] ([2507.02825](https://arxiv.org/abs/2507.02825))
- Robot-evaluation best practice: report conditions, use several metrics beyond success rate, run statistical analysis, and describe failures qualitatively. [abs] ([2409.09491](https://arxiv.org/abs/2409.09491)) A sequential policy-comparison test (STEP) cuts trials by up to 32% while keeping statistical correctness. [abs] ([2503.10966](https://arxiv.org/abs/2503.10966))
- Metrics with higher signal-to-noise (for example continuous over discrete) make small-scale decisions more reliable. [abs] ([2508.13144](https://arxiv.org/abs/2508.13144); [2406.10229](https://arxiv.org/abs/2406.10229))
- ForceHarness itself pairs by seed: on ForceBench held-out seeds, 22 seeds succeed only with force and 6 only without (McNemar p = 0.004). Its development seeds overstated success (87.5% dev vs 82.5% held-out, same code). [repo] ([README](https://github.com/showlab/ForceHarness/blob/733407c/README.md))
- Our data: two identical notes arms scored 15/30 vs 7/30 held-out (A-006; 6 sessions × 5 held-out attempts). The per-session d values for A1s - notes were 0.5, -2, 1, 1, -1, -0.5. [repo] ([REPORT.md](../../REPORT.md))

### Inferences
Estimate (ours). Methods: Fisher exact test, Newcombe hybrid-score CI, two-proportion z-test sample size, Connor (1987) McNemar sample size, design effect 1 + (m - 1)·ICC with m = 5 held-out attempts per session:
- 15/30 vs 7/30: Fisher two-sided p = 0.060; difference 0.27, Newcombe 95% CI [0.02, 0.47]. Under a pure binomial at the pooled p = 0.37, the SD of the count difference is 3.7, so the observed 8 is z = 2.1. A gap this size between identical arms happens a few percent of the time by binomial chance alone. Shared within-session memory (clustering) makes it more likely.

| Design (α = 0.05, power 0.8) | Effect | Needed |
|---|---|---|
| Unpaired, independent attempts | 0.37 → 0.57 | 97 per arm |
| Unpaired | 0.37 → 0.52 | 172 per arm |
| Unpaired | 0.37 → 0.47 | 382 per arm |
| Unpaired, 5 held-out per session, ICC 0.1 / 0.2 / 0.3 | 0.37 → 0.57 | 28 / 35 / 43 sessions per arm |
| Seed-paired McNemar, discordance 0.25 / 0.05 | +0.20 | 57 pairs |
| Seed-paired, 0.30 / 0.10 | +0.20 | 77 pairs |
| Seed-paired, 0.15 / 0.05 | +0.10 | 155 pairs |

- Design rules for the next agent study:
  1. Same seeds in every arm, with randomised run order.
  2. Many short sessions rather than few long ones, because the session is the unit of independence once memory is shared.
  3. A continuous outcome next to success: final depth below the surface, distance from hole centre at first insert, calls to success.
  4. Report pass^k and cost next to success.
  5. Pre-register a sequential stopping rule.
  6. Run one cheap replicate per seed to estimate within-seed (sampling) variance before sizing the study.

### Gaps
- Within-seed variance (the same seed and arm, rerun) has not been measured for GLM or Kimi, so the ICC values above are assumptions.
- Agent-benchmark papers rarely report session-clustered designs. I found no source for learning-across-attempts designs specifically.

---

## Low-cost agent runners (Claude Code headless with MCP; local open-weight models)

### Takeaway
Coding agents already serve as embodied agents in contact-rich work: Contact Harness and ForceHarness's real-robot runs used the Codex CLI, FORCA used Claude Fable 5, and ASPIRE used Claude Opus 5.5. The claim in [REPORT.md](../../REPORT.md) section 6 that `claude -p` on a subscription has "no per-token cost" is probably out of date. A secondary report says that since June 15 (2026), programmatic use, including `claude -p`, draws from a separate credit equal to the subscription fee, then API rates. `--bare` mode does not use the subscription login at all. Local open-weight models handle short structured tool use but are weak on long-horizon work, and ForceHarness's cheap models sit at the floor on peg and door_latch.

### Cited Findings
- Claude Code headless: `claude -p`; `--output-format json` gives `total_cost_usd` (a "client-side estimate"); `--mcp-config`, `--allowedTools`, `--append-system-prompt` / `--system-prompt`, `--json-schema`, `--max-budget-usd`, `--resume`. Without `--bare`, a `-p` run loads the project's `.mcp.json`, hooks and CLAUDE.md. `--bare` skips them, and "bare mode doesn't use your subscription login" (it needs `ANTHROPIC_API_KEY`). No temperature or seed flag appears on that page. [docs] ([Claude Code headless](https://code.claude.com/docs/en/headless))
- Billing: "Starting June 15, programmatic usage gets its own dedicated budget". The credit equals the subscription fee (example: $20 for Pro), and overage bills at API rates. Headless `claude -p`, the Agent SDK and third-party tools all count as programmatic. [sec] ([The Register, 2026-05-14](https://www.theregister.com/ai-ml/2026/05/14/anthropic-tosses-agents-into-the-api-billing-pool/5240748), citing an Anthropic ClaudeDevs post on X) A Claude support page on weekly limits does not cover `claude -p`. [sec] ([support article](https://support.claude.com/en/articles/15910845))
- Coding agents as embodied agents: Contact Harness (Codex CLI, terminal commands, real Franka and the Contact-4 MuJoCo benchmark) [repo] ([README](https://github.com/NTUMARS/Contact-Harness)); ForceHarness real robot via Codex CLI [full]; FORCA (Claude Fable 5, 4-10 min of reasoning per iteration) [full] ([2610.31841](https://arxiv.org/abs/2610.31841)); ASPIRE with Claude Opus 5.5 [abs] ([2607.00272](https://arxiv.org/abs/2607.00272)); community MCP servers for MuJoCo, Webots and ROS used from Claude Code [sec] ([glama.ai listing](https://glama.ai/mcp/servers/a5supz3yyd); [ROS/MuJoCo write-up](https://pavankumart18.github.io/ai-ros/robotics-ai-datastory.html)).
- Open-weight models: AgentFloor (16 open models from 0.27B to 32B vs GPT-5, 16,542 runs) finds the strongest open model matches GPT-5 in aggregate on short structured tool use, with a frontier advantage on long-horizon planning. [abs] ([2605.00334](https://arxiv.org/abs/2605.00334)) EmbodiedBench: MLLMs "struggle with low-level manipulation"; the best, GPT-4o, averages 28.9%. [abs] ([2502.09560](https://arxiv.org/abs/2502.09560)) Blog-level reports rank Qwen highest among local tool-calling models. [sec] ([Docker blog](https://www.docker.com/blog/local-llm-tool-calling-a-practical-evaluation/))

### Inferences

| Runner | For | Against |
|---|---|---|
| Direct API, current wrapper | Exact tokens, comparable to the GLM/Kimi arms and to the ForceHarness configs; temperature control | Per-token cost (~$80 so far) |
| `claude -p` with the sim as an MCP server | Strong model; prompt caching; JSON cost field | Billed as programmatic (credit = plan fee, then API rates) [sec]; harness system prompt and tool definitions add tokens; built-in Bash/Read must be disabled, or the agent can read sim code or `truth`; non-bare runs inherit our CLAUDE.md, hooks and skills, which contaminates the agent; no seed or temperature control on the headless page; results not comparable to GLM/Kimi |
| Local open-weight model | No per-token cost; deterministic decoding possible | Likely floor on peg (ForceHarness cheap-model note); needs a GPU (run on Futurama, not the Mac); weak on long horizons |

- If `claude -p` is used: run `--bare` (API key) or an isolated HOME/cwd, pass `--allowedTools` set to the MCP primitives only, use `--max-budget-usd`, and log `total_cost_usd` per attempt. Treat the cost figure as an estimate.

### Gaps
- No primary Anthropic page confirming the programmatic-credit policy was found, and per-plan credits other than Pro's were not found.
- No published token overhead per turn for the Claude Code harness.
- No study compares the same embodied task across a coding-agent runner and a direct-API loop.

---

## Feel-around infrastructure: haptic exploratory procedures and active touch (added scope 1)

### Takeaway
Humans pick an exploratory procedure (EP) per property. Robots that choose the next touch by information gain need fewer contacts than random or fixed patterns: in one real-robot study the median was 5 vs 8 movements, with higher accuracy. ForceHarness already implements most EP *motions* as primitives. It lacks (i) the *selection* of the next probe from a belief and (ii) a *stopping* rule. The cheapest test is a scripted localisation routine with no LLM.

### Cited Findings
- Lederman and Klatzky (1987), "Hand movements: A window into haptic object recognition", Cognitive Psychology 19:342-368. Metadata verified only. [sec] ([Crossref](https://api.crossref.org/works/10.1016/0010-0285(87)90008-9)) Fishel and Loeb cite it for "six general types of exploratory movements". [full] ([Frontiers](https://www.frontiersin.org/articles/10.3389/fnbot.2012.00004/full))
- Bayesian exploration (BioTac, 117 textures) reaches 95.4% with a median of 5 movements. Random selection reaches ~84.1% with a median of 8, and uninformed cycling ~49.9% (capped at 10) (CL, real). [full] ([Fishel & Loeb 2012](https://www.frontiersin.org/articles/10.3389/fnbot.2012.00004/full))
- Touch-based localisation: reduction in Shannon entropy is submodular, so greedy information gathering is near-optimal (adaptive submodularity online), shown in sim and on a robot. [abs] ([1208.6067](https://arxiv.org/abs/1208.6067)) Tactile-Filter chooses the next touch for "maximum uncertainty reduction to minimize the number of interactions" with a particle filter for peg-hole mating. [abs] ([2303.06034](https://arxiv.org/abs/2303.06034))
- MidasTouch: a particle filter over sliding touch "can quickly localize" by traversing salient geometry. [abs] ([2210.14210](https://arxiv.org/abs/2210.14210)) NeuralFeels (visuo-tactile SLAM): 4.7 mm average pose drift, and up to 94% better tracking than vision alone under occlusion. [abs] ([2312.13469](https://arxiv.org/abs/2312.13469))
- Peg insertion: active extrinsic contact sensing gives higher success with fewer insertion attempts [abs] ([2110.03555](https://arxiv.org/abs/2110.03555)). POMDP-guided force search gives higher success with shorter search time and path than blind search, using proprioception only [abs] ([2404.03943](https://arxiv.org/abs/2404.03943)). Contact SLAM uses an active tactile exploration policy [abs] ([2512.10481](https://arxiv.org/abs/2512.10481)); the search snippet reports 80% and 84% vs spiral search succeeding once [sec]. A Rao-Blackwellised particle filter cuts the particle count "by orders of magnitude" for 6-DOF peg-in-hole localisation [sec] ([MERL TR2010-028](https://merl.com/publications/docs/TR2010-028.pdf)).
- GPIS active exploration selects touches by posterior variance (Yi et al. IROS 2016) [sec] ([PDF](https://www.ias.tu-darmstadt.de/uploads/Publications/Other/iros2016yi.pdf)). Sliding paths instead of single touches (Driess et al. 2017) [sec] ([PDF](https://argmin.lis.tu-berlin.de/papers/17-driess-IROS.pdf)). Proactive exploration targets "the least number of contacts" [abs] ([2505.11975](https://arxiv.org/abs/2505.11975)).
- LLM agents: FORCA probes (guarded touch) to update a surface-height estimate within a rollout [full]. I found no LLM-agent paper that selects EPs or probes by information gain.

### Inferences
- EP → ForceHarness primitive. The EP list is recalled from the 1987 paper, not re-read. Pressure → `push`/`probe` (stiffness); unsupported holding → `lift` (payload; weight_sort); lateral motion → `slide` (friction; wipe); contour following → `search` slide mode (rim following); part-motion test → `turn`/`pull` (door_latch); enclosure → `grasp`. So the motions exist. What is missing is the belief, the next-probe choice and the stopping rule (ranks 2-3).
- Absent in ForceHarness: an accumulated contact store, a hole estimate with σ, and a built-in exploratory routine with a stopping rule. Present: primitives that return contact positions.
- Cheapest test. (1) Offline ($0): from logged peg transcripts, compute when a posterior over the hole xy would have reached σ below clearance, and compare with the call at which the agent actually inserted. This gives the possible saving in calls. (2) Scripted ($0, CPU): `localize_hole` + `insert` on 20 seeds at 25 mm vs ForceHarness `search`, giving success, sim time and calls. (3) Only then, LLM with vs without the tool on paired seeds.

### Gaps
- None of the robot active-touch papers I read reports a percentage saving in touches or time in its abstract, except Fishel and Loeb (movement counts). Exact savings for Tactile-Filter, Javdani et al. and the POMDP search need the full texts.

---

## Structured contact memory versus free text for LLM agents (added scope 2)

### Takeaway
Structured or curated memory beats raw transcripts or wholesale summaries in text and web agents. Reported effects: CLIN +23 points over Reflexion; ACE +10.6%; Mem0 >90% token saving vs full context. State-tracking LLMs (Statler) and scene-graph memory (SayPlan) help robot planning. No study tests structured *contact* memory (probe points, surface heights, hole estimates) for an LLM agent. Our `write_notes` is exactly the wholesale rewrite that ACE says erodes detail.

### Cited Findings
- Statler keeps an explicit world-state estimate and "significantly outperforms" Code-as-Policies on robot planning (CL, no force). [abs] ([2306.17840](https://arxiv.org/abs/2306.17840)) SayPlan searches a collapsed 3D scene graph for task-relevant subgraphs and replans from scene-graph feedback (CL). [abs] ([2307.06135](https://arxiv.org/abs/2307.06135))
- CLIN: persistent memory of causal abstractions, updated each trial, beats Reflexion by 23 points on ScienceWorld. Zero-shot transfer adds +4 (13 on new tasks), and continued updates add +17 (+7) (CL). [abs] ([2310.10134](https://arxiv.org/abs/2310.10134))
- ExpeL extracts insights from experience, and performance improves "consistently" as experience accumulates. [abs] ([2308.10144](https://arxiv.org/abs/2308.10144)) AutoManual compiles rules into a manual and reaches 97.4% (GPT-4-turbo) and 86.2% (GPT-3.5) on ALFWorld. [abs] ([2405.16247](https://arxiv.org/abs/2405.16247))
- ACE: iterative rewriting suffers "brevity bias" and "context collapse"; structured incremental updates give +10.6% on agents and +8.6% on finance at lower adaptation cost. [abs] ([2510.04618](https://arxiv.org/abs/2510.04618)) Dynamic Cheatsheet keeps "concise, transferable snippets rather than entire transcript"; GPT-4o on Game of 24 goes from 10% to 99%. [abs] ([2504.07952](https://arxiv.org/abs/2504.07952)) ReasoningBank (strategies from successes and failures) beats raw-trajectory and success-only memories. [abs] ([2509.25140](https://arxiv.org/abs/2509.25140))
- Tokens: Mem0 saves "more than 90% token cost" with 91% lower p95 latency vs full context, on conversational QA (OL). [abs] ([2504.19413](https://arxiv.org/abs/2504.19413)) A-MEM uses Zettelkasten-style linked notes (no numbers in the abstract). [abs] ([2502.12110](https://arxiv.org/abs/2502.12110))

### Inferences
- Absent in ForceHarness (no memory) and in our wrapper (free text, replaced wholesale).
- A *contact* memory has two parts. The per-attempt geometric state (points, surface z, hole posterior) is better held by the harness as a tool (rank 2). The cross-attempt semantic memory (the error-distribution prior, which procedure worked, force thresholds) is what notes should hold, in a schema with delta updates (rank 5).
- Cheapest test (offline, $0): audit existing A0/A1s logs for fact survival across rewrites, and for whether notes ever record numeric contact facts. Then compare tokens per turn for a schema rendering vs current notes. Online A/B only if the audit shows loss.

### Gaps
- No token-saving figure exists for structured vs free-text memory in an *embodied* agent. Mem0's figure is for dialogue QA.

---

## Compact sensor summarization for LLMs (added scope 3)

### Takeaway
Within ForceHarness, physical quantities with uncertainty (L2) beat raw numbers, plots and event words in success for small models (0.70 vs 0.63, 0.56 and 0.54). Event words alone were the worst force form, though they cut damage. Tactile-ETA's keyframe compression (start, end and change points) shows that the *selection* of sensor content changes success. No study reports tokens per form, so the token side is open, and it can be measured offline for free.

### Cited Findings
- ForceHarness Table 6 numbers, as in the ForceHarness section above. [full] ([2611.21099](https://arxiv.org/html/2611.21099)) The abstract says smaller models "make significantly better decisions when given physical quantities rather than raw force values". [abs]
- Tactile-ETA keeps the tactile frames at the start and end of each movement plus two neighbours when the change is large; performance "depends on the sensory content and representation". [abs] ([2610.27613](https://arxiv.org/abs/2610.27613))
- Code-as-Monitor abstracts constraint entities into "compact geometric elements" to make monitoring more accurate and efficient. [abs] ([2412.04455](https://arxiv.org/abs/2412.04455)) The visuo-tactile zero-shot work translates tactile data into text descriptions (OL). [abs] ([2409.09276](https://arxiv.org/abs/2409.09276))
- Our B1 surface line (a one-line summary) was mentioned in 9 of 30 attempts and did not reduce false claims. [repo] ([REPORT.md](../../REPORT.md))

### Inferences
- ForceHarness has every form already (`--fmt raw|events|plot|signals|phys1..phys4`). What is absent is a *token* measurement and a multi-attempt evaluation.
- Cheapest test (offline, $0): re-render every logged ContactReport in each form, count tokens with each model's tokenizer, and report tokens per attempt by form. Combine that with ForceHarness's success table to choose a form before any online run.
- A summary helps only if the agent acts on it. B1 argues for enforcement (rank 1) over more compact text.

### Gaps
- No learned (model-based) force summariser for LLM agents was found. Absolute tokens per form are not reported anywhere I read.

---

## Warm-starting a new session from prior sessions' maps or skills (added scope 4)

### Takeaway
Reusing retained programs or memory cuts adaptation cost sharply where it has been measured. FORCA needed 13 iterations from scratch vs a mean of 2 revisions on a new condition. CLIN, AWM, ASI, Voyager and ASPIRE show positive transfer. No contact-task study with an LLM agent compares warm start against cold start under matched seeds. We can test it with existing final memories and held-out attempts only.

### Cited Findings
- FORCA cube-to-target: 13 iterations from scratch vs a mean of 2 revisions for new object or surface conditions with the retained program (CL, real, force). [full] ([2610.31841](https://arxiv.org/abs/2610.31841))
- CLIN transfer gives +4 zero-shot (+13 on new tasks) and a further +17 (+7) with updates. [abs] ([2310.10134](https://arxiv.org/abs/2310.10134)) AWM online gives +8.9 to +14.0 as the train-test gap widens. [abs] ([2409.07429](https://arxiv.org/abs/2409.07429)) ASI reuses skills across websites and updates the ones that no longer fit. [abs] ([2504.06821](https://arxiv.org/abs/2504.06821)) Voyager reuses its library in a new world. [abs] ([2305.16291](https://arxiv.org/abs/2305.16291))
- ASPIRE's skill library gives 31% vs 4% on unseen long-horizon tasks, and sim-discovered skills reduce real-world programming effort. [abs] ([2607.00272](https://arxiv.org/abs/2607.00272)) RAX keeps improving "by composing verified skills from prior exploration sessions". [abs] ([2610.22496](https://arxiv.org/abs/2610.22496)) Our brief notes RAX's air-fryer example (a 72-minute agent session vs an 18-second compiled program) as motivation only. [repo] ([RESEARCH_BRIEF.md](../../RESEARCH_BRIEF.md), lines 59-61)

### Inferences
- Absent in ForceHarness. In our setup every session starts cold.
- Cheapest test: take the final notes and routines of each existing A-003 (GLM) and A-006 (Kimi) session and run them on *other* sessions' held-out seeds with 0 practice. Compare with (a) those sessions' own post-practice results and (b) the rank-0 zero-practice arm, all paired by seed. Cost is held-out attempts only, about 30 per donor set (~$1 at GLM rates; Estimate (ours)). Use several donors per recipient so donor quality is averaged, not confounded.
- What should be warm-started on peg is the *prior and procedure*, not the map, because the hole moves per seed.

### Gaps
- None of the studies separates "the warm-start content is correct" from "any content primes exploration". A shuffled or irrelevant-donor control would be needed.
