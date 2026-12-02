# ConceptGraph-PSN

## Skill and prompt evolution starting point

This worktree defaults to the three-skill starting point for single episodes
and manifest-based batches. The historical commands below use the tuned policy.
Add `--tuned-policy` when running those commands with `run_sim_smoke.py` or
`run_pilot_eval.py` in this worktree.

```sh
.venv-sim/bin/python scripts/run_sim_smoke.py --show-prompts
.venv-sim/bin/python scripts/run_sim_smoke.py --task-file /path/to/tasks.json \
  --task-id 90 --server-port 35000 --output experiments/seed/episode_90.json
.venv-sim/bin/python scripts/run_pilot_eval.py --manifest /path/to/manifest.json \
  --task-file /path/to/tasks.json --server-port 35000 --output-dir experiments/seed_batch
```

Live runs use a running AerialDojo scene server. Each task supplies a public
description and reference image. The manifest contains a `task_ids` list.
Both entry points default to 100 simulator actions and 100 planner decisions.
Model requests and responses are archived per attempt under `model_trace/`
with the exact encoded images stored by hash. Episode JSON records the parsed
skill outcomes, executed actions and offline scores.

One project contains the navigation policy, the UAV-ON ConceptGraph modules
used by that policy, and the PSN OpenAI-compatible client. The project no
longer imports Python source from sibling `UAV_ON` or `psn_uav_research`
directories.

## Layout

- `src/cgpsn/`: map memory, skill library, planner, agent, motion, and task IO.
- `src/conceptgraphs_uav/`: the five UAV-ON modules used by the runner.
- `src/psn_uav/`: PSN model transport and prompt definitions.
- `src/groundingdino/` contains the vendored detector source.
- `scripts/`: simulation, evaluation, planning, and result-audit entry points.
- `tests/` contains the project tests.

The AerialDojo/ProjectAirSim simulator, Unreal scenes, detector and CLIP model
weights, task datasets, and Hugging Face tokenizer cache remain external
runtime assets. This keeps the project small and avoids copying large licensed
or machine-specific assets. Configure them with `CGPSN_AERIALDOJO_SOURCE`,
`CGPSN_SCENE_CONFIG`, `CGPSN_GROUNDINGDINO_CHECKPOINT`, and
`CGPSN_TASK_FILE`, or pass the relevant command-line paths. Use an interpreter
that has the simulator dependencies installed.

For detector-based runs, place the GroundingDINO checkpoint at
`assets/groundingdino_swint_ogc.pth` or set `CGPSN_GROUNDINGDINO_CHECKPOINT`.
Use a simulator environment with the detector dependencies and BERT tokenizer.
GroundingDINO uses PyTorch attention when its compiled extension is unavailable.

The simulator server determines which map package is loaded. Configure its
`root_path` for the map package used by your evaluation. Selecting a task file
alone does not change the server's map directory.

The repository includes the fixed-ten manifest and a pilot task ID list.
Historical experiment artifacts referenced below live in the evaluation workspace.
Use a matching task dataset and pass its path when running a pilot.

## Citation

Use the citation metadata in [CITATION.cff](CITATION.cff) and reference the
[versioned release](https://github.com/sakura02muci/conceptgraph-psn/releases/tag/v0.1.0)
when citing this code snapshot.

## Configure the model

`configs/model.example.json` is a credential-free template. The local
`configs/model.local.json` is ignored by Git and has owner-only permissions.
Alternatively set `PSN_UAV_LLM_BASE_URL`, `PSN_UAV_LLM_MODEL`, and optionally
`PSN_UAV_LLM_API_KEY`.

HTTP requests identify this project with `User-Agent: conceptgraph-psn/0.1`.
Override it with `user_agent` in the model JSON, or with
`PSN_UAV_LLM_USER_AGENT` when loading configuration from environment variables.
The selected user agent is included in request diagnostics; API keys are not.

The simulator waits for a valid LLM decision instead of substituting a rule
planner after an API or JSON validation failure. Retries do not execute motion
or consume action steps. Defaults omit client token caps, request timeouts,
temperature, forced JSON mode, and reasoning overrides; `null` in the model
config preserves these defaults. Provider context/output limits still apply.
Retry diagnostics record HTTP errors, validation failures, finish reasons and
token usage without logging credentials. Transport errors use the configured
HTTP retry budget once; the planner retries invalid decisions up to eight
times. HTTP 401/402/403/404 stop immediately. Interrupted episodes are saved
under `_interrupted/`, outside completed-episode metrics.

## Run

Make one map-based decision:

```bash
cd /path/to/conceptgraph_psn
python scripts/plan_from_graph.py --graph /path/to/scene_graph.json \
  --pose 0 0 5 --task "find a bus stop"
```

Run one AerialDojo episode using the configured simulator and model:

```bash
python scripts/run_sim_smoke.py --task-file /path/to/Task.json \
  --task-id EPISODE_ID --server-port 35000 --gpu-id 0 \
  --max-actions 100 --output experiments/smoke.json
```

Run the fixed-task pilot with explicit assets:

```bash
python scripts/run_pilot_eval.py --task-file /path/to/Task.json \
  --manifest benchmarks/pilot_task_ids.json \
  --model-config configs/model.local.json --action-budget 100
```

The simulator sends the current RGB image and aligned metric-depth image(s) to
the LLM at each high-level planning decision. The model selects one predefined
skill such as `confirm_target` or `explore_region`; each skill exposes its
ordered `action_sequence`, which the local executor runs with observation,
depth, connectivity, and collision checks. The model does not issue primitive
actions directly. The global ConceptGraph is available through the
`inspect_global_graph` tool request and is omitted from ordinary online
requests. Motion reward remains available as state feedback for planning and
skill auditing.

The opt-in `--experimental-skill-control` variant retains a fixed observed goal and yields after 32
actions on one goal, or three consecutive escape-only skill outcomes without
goal progress. Nearby renamed frontiers inherit the same temporary cooldown;
safe detours that make genuine progress remain available. A visually matched
target that has not completed the task is revisited from a distinct connected
observed-free viewpoint rather than repeatedly confirmed in place. Both the
planned route and final action gate preserve its uncertainty standoff as well
as the normal depth/sweep checks. If no such view is observable, the target is
deferred, not approached through unknown space. Experimental confirmation
executes both declared heading observations. These are fixed hand-authored
skills, not automatically learned options. See
`experiments/skill_control_20261114/REPORT.md` for the bounded v7 comparison;
visual matches and tool-call success must not be counted as task success.
The first three v7 trials remained 0/3 successful and finished farther from the
goals than v6. Therefore v7 is **not enabled by default**; preserve the original
v6 control policy unless explicitly running this experimental comparison.

Local navigation uses NED body directions (`left` is yaw - 90 degrees,
`right` is yaw + 90 degrees) for both action selection and collision sweeps.
Route inflation retains at least the execution sweep radius, checks the first
segment from the actual vehicle pose, and prevents diagonal corner cutting.
Lookahead points must pass a direct capsule check so the executor preserves
route bends. Fresh corroborated depth surfaces remain occupied even when
older free-ray counts are larger.

When forward depth is blocked, multiview execution tries a bounded, depth- and
sweep-checked lateral detour before an angular recovery. Angular recovery is
limited to one actual turn per skill invocation and retains the normal skill
clearance margin. Weak target candidates may supply reachable exploration
regions (`approach_<node_id>`) to gather evidence; this does not lower target
confirmation requirements. A successful escape is recorded separately from
goal progress and does not reset existing failure evidence.

Horizontal safety now projects metric DepthPerspective returns into a cylinder
around the vehicle root, correcting the camera's 0.55 m forward and 0.08 m down
offsets. The vertical half-height (including margin) defaults to 0.45 m and is
configurable with `--horizontal-body-half-height` on both runners. This is a
controller envelope assumption, not a measured Unreal collision hull. The gate
uses the nearest measured hazard in that envelope, requires at least 50% valid
coverage of its projected corridor, and rejects saturated-only observations.
The map integrates only free ray prefixes within the flight-height slice and
resets that slice after an altitude change exceeding 0.20 m. Ground and ceiling
outside the envelope no longer become artificial horizontal walls. Normal
horizontal reserves and the full-body sweep remain enabled.

Reaching an intermediate route point records partial progress until the
requested region/target is reached. Progressing segments do not consume region
visits or the target navigation failure budget. A bounded directory of local
target/region options accompanies RGB-D requests so the model can interpret
IDs without requesting the global graph; `initial_scan` becomes unavailable
after bootstrap.

Target approaches retain a separate semantic standoff of at least localization
uncertainty plus body radius plus 0.25 m. Local free-route lookahead points may
not bypass this distance. This reduces overconfident advances near uncertain
objects; simulator success remains the independent task outcome.
When vertical repositioning is disabled, candidates more than 2.5 m above or
below the current pose remain horizontal approach leads and cannot be selected
for confirmation that would immediately fail its vertical-gap guard.

Navigation keeps a fixed observed anchor for each target/region, including
across route lookahead changes. A 0.15 m improvement in best approach distance
refreshes the progress window; 12 actions without improvement, or repeated
returns to the same location, end the commitment. Target and `approach_` aliases
share a cooldown: retry requires at least 12 other actions and a 1.5 m position
change. Confirmation budgets apply to individual candidates. Signed progress
and a 0.01 cost for every action prevent out-and-back reward accumulation.
These are controller defaults to validate on held-out tasks, not measured
optimal thresholds.

Fresh detector crops accompany their exact graph IDs in planner requests.
After arrival and redetection, a separate visual check compares task appearance,
attributes and relations. Only `matches` counts as local semantic confirmation;
`mismatch` rejects the candidate, while `uncertain` consumes the bounded
confirmation attempt without asserting a match. Simulator task success remains
independent. Extra verification requests add latency and model usage.

Collisions save pre-action RGB-D, pose, occupied-grid evidence and collision
details under `_collision/`. Replay saved traces without an LLM:

```bash
.venv-sim/bin/python scripts/replay_navigation.py experiments/your_run/episode_45.json \
  --output-dir experiments/replay45
# Add --simulate --server-port 35004 --gpu-id 0 for simulator action replay.
```

Inspect a saved contact against all horizontal depth images and saved occupancy:

```bash
.venv-sim/bin/python scripts/analyze_collision_snapshot.py \
  experiments/your_run/_collision/episode_5 --output experiments/contact_analysis.json
```

This diagnostic reports ray-versus-axial distance, valid multi-scale depth
neighborhoods, the current horizontal-camera blind region, and saved occupied
endpoints near the contact. It assumes the configured 90-degree FOV and camera
offsets; it does not measure UE collision hulls or reconstruct missing history.
For outward-facing cameras mounted 0.55 m from the root, the horizontal disk
within 0.55 m of the root is outside all three forward half-spaces. Valid distant
depth cannot certify this near field. Changing sampling density or shrinking the
vehicle alone does not resolve this coverage gap. The runtime-pose calibration
and isolated contact experiments are documented in
`experiments/depth_collision_calibration_20261113/REPORT.md`.

Horizontal motion now uses a three-state grid-sweep assessment: `blocked` for
known obstacle intersections, `unknown` for incomplete observed-free coverage,
and `clear` only for covered flight-slice cells. Unknown is not permission to
move. The final action gate also covers lateral recovery moves. Incomplete
near-field coverage requests up to eight 45-degree startup observations, counted
against the action budget; it does not override unknown results after scanning.
Rotations remain available for bounded re-observation. This is a 2-D grid evidence check, not a
continuous 3-D safety certificate or a cure for invisible collision surfaces.
New collision snapshots retain free-cell evidence as well as occupied cells.

For the two verified N_Island_0 static instances, an isolated geometry experiment
sets `CTF_UseComplexAsSimple` and recreates selected mesh instances with unchanged
transforms. It creates and validates the replacement **before** removing the
uniquely tagged original, keeping the modified mesh asset alive. It never removes
an actor by an ambiguous short name, does not save cooked assets, and is not
enabled by default in production evaluation. Re-run only on the probe's owned
server, with a fresh output directory and ports 35054/37860/37861 available:

```bash
.venv-sim/bin/python experiments/collision_repair_20261113/probe.py \
  --output experiments/my_collision_geometry_variant --patch --solid-controls
.venv-sim/bin/python experiments/collision_repair_20261113/probe.py \
  --output experiments/my_observability_variant --patch --guard --scan-views 8 --route68-control
```

The first command intentionally executes contact controls without navigation
gating. These experiments alter scene collision geometry and must be reported
separately from unchanged-scene benchmarks. See
`experiments/collision_repair_20261113/REPORT.md` for measured effects and remaining
limitations; these probes do not establish full-task navigation success.

The earlier replacement probes above are physics diagnostics only: spawned
actors lose per-instance material overrides, including the blue canopy colors.
Their full-navigation runs are appearance-confounded and must not be used to
judge semantic recognition or task-success improvements.

The follow-up in `experiments/collision_followup_20261114/REPORT.md` instead
refreshes nine pinned original components (seven stalls, the temple and a
statue base). It sets complex-as-simple collision, then toggles each exact
component's mobility to rebuild its physics state without replacing its actor.
Before/after property dumps must verify unchanged mesh, transform, static
mobility and every material override slot; unique tags and loaded poses/scales
are also checked after reset. Missing evidence fails closed. This is an isolated
runtime workaround, not a saved repair of the packaged assets. It also
evaluates a separate sensor variant with centered horizontal cameras 0.40 m below
the root to avoid the original horizontal blind disk and chassis self-occlusion.
This changes sensing and is not an unchanged-scene benchmark or a full 3-D safety
certificate; production camera mounts and packaged assets remain unchanged.
The vertical offset also leaves a near blind cone at root height: complete 2-D
grid coverage does not establish observation of the entire vehicle volume.

Observations may explicitly declare four body-frame translations in
`camera_offsets_body`, in Front/Left/Right/Down order with the existing fixed
camera axes and 90-degree FOV. Graph projection, local fusion, horizontal depth
gating, and snapshot analysis use the same finite calibration. Without this
field, the original mounts remain the default. The isolated runner verifies the
loaded camera positions before using a nondefault rig. Route search also checks
the actual root-to-first-edge sweep while choosing an exit, rather than rejecting
an entire connected route after choosing an unsafe first edge.

```bash
.venv-sim/bin/python experiments/collision_followup_20261114/run.py \
  --output experiments/fresh_geometry_replay --probe --original-rig --probe-views 0 \
  --refresh-components --include-statue-base --tasks 5
.venv-sim/bin/python experiments/collision_followup_20261114/run.py \
  --output experiments/fresh_lowered_camera_navigation --camera-down-m .4 \
  --refresh-components --include-statue-base --tasks 24 5 68
```

These commands require a fresh output directory and owned ports
35084/37920/37921. `CGPSN_FOLLOWUP_GPU`, `CGPSN_FOLLOWUP_PORT`, and
`CGPSN_FOLLOWUP_ENDPOINT` select independent resources. Fixed-action probes
bypass navigation gating deliberately; consult their gate evidence separately
from mechanical collision results and full-task success.
The follow-up runner rejects missing `--refresh-components`, including for
probes, and rejects the unsafe legacy `--reload-physics` strategy before launch.

The simulator replay is diagnostic and follows recorded actions; it bypasses
the navigation policy. The offline replay only checks when a fixed-goal
progress guard triggers; it does not predict replanned task success.

`run_pilot_eval.py --model-outage-retries 2` allows at most two fresh episode
attempts after a model connection error or HTTP 5xx interruption. Each interrupted
attempt keeps its own log and failure entry. Completed navigation failures and
collisions are never retried by this option. Thus the final completed-episode
metrics exclude interrupted attempts; use `errors.jsonl` when assessing service
reliability and costs.

`run_llm_visual.py` is a direct-VLM diagnostic baseline; it does not use the
ConceptGraph policy. `audit_pilot.py` and `diagnose_bottlenecks.py` inspect
saved results without starting a simulator.

## Verify

The opt-in success-first v9 (`--success-first-skills`) evaluates navigation
success first, with a cohort collision limit of 40% (at most four out of the
original ten tasks), not a zero-collision requirement. It retains the physical
body envelope and rejects measured obstacles, but treats unknown/coarsely
occupied map cells as advisory when fresh directional body-depth supports the
next short action. Finite saturated/no-return depth is an explicitly risk-tagged
finite-horizon hypothesis, not a measured free-space certificate; partially valid
coverage caps probing at 0.25m.
Horizontal root clearance uses a 0.75m reserve; vertical clearance uses 0.60m
with at most 0.50m per move. A real added UpCamera plus the existing DownCamera
supports both altitude directions, and Down-camera detections update target
geometry. Progress and goal arrival are measured in 3D. Visitation novelty,
24-action goal commitments, and fresh depth-reactive frontier hypotheses reduce
rotation loops and avoid finishing merely because conservative A* has no path.
No evaluator goal coordinates enter control, and the environment success radius
remains 3m. Compare v6/v9 with `--candidate v9`; the runner gives both versions
the same added UpCamera and keeps all ten tasks per version. These changes are
simulation-only experimental behavior, not a claim of real-drone safety.

The completed 2026-11-15 local paired fixed-ten run produced 1/10 successes
for v6 and 4/10 for v9 (tasks 45, 166, 207, and 5); both had 0/10 collisions.
Rotation share fell from 63.7% to 14.9%, and newly visited 1.25m 3D pose cells
per executed action increased from 0.114 to 0.385. These are development-case
results, not held-out generalization or proof that greater movement always
helps: tasks 24 and 12 explored in the wrong direction, and task 120 retained
an incorrect altitude anchor. See
`experiments/success_first_20261115/REPORT.md` and
`experiments/success_first_20261115/CASE_ANALYSIS.md` for the full twenty
episodes, trajectories, policy differences, and cleanup/hash audits. The
candidate remains explicitly opt-in so the legacy policy can be reproduced.

The opt-in evidence-aware v10 (`--evidence-aware-skills`, together with
`--success-first-skills` and `--up-camera`) adds five-view semantic input,
independent batched CLIP crop embeddings, bounded recent/context image evidence,
spatial association guards, diverse target shortlists and 3D alias cooldowns.
It preserves v9 motion gating and does not use evaluator target coordinates or
target query images. `scripts/run_fixed10_comparison.py --candidate v10` pairs
v9 with v10 on the same repaired scene and calibrated camera rig.

The 2026-11-15 v9/v10 run is delivered as **19/20 completed episodes**, at the
user's request after scene-access failures prevented the final v10 task 68.
The nine complete pairs have the same five successful tasks and no collisions.
On those common tasks, executed actions decreased from 524 to 491 (6.3%), while
recorded input tokens increased from 1,051,261 to 1,922,787 (82.9%). Task 142
accounts for the net action reduction (76 to 43 actions). These are single-run
development cases; the missing episode is not a navigation failure and the
candidate's complete fixed-ten success rate is unavailable. This is a separate
run from the earlier v6/v9 comparison, so baseline outcomes need not match.
v10 remains experimental and is not promoted to the default. A stale-neighbor
redetection defect still prevents some arrivals from reaching visual verification.
See [the delivery report](experiments/evidence_navigation_20261115/DELIVERY.md)
for all task outcomes, costs, implementation details and next repair priorities.

The opt-in v8 candidate (`--execution-aware-skills`) follows connected route
segments with depth- and full-body-sweep-checked forward/lateral actions, uses
a tight arrival tolerance only for intermediate free observation poses, and
defers a fixed goal after two zero-action unfinished calls. It does not enable
v7's distinct-confirmation-view or 32-action budget changes. An independent
`--grounded-descent-moves` option (default 0, at most 8) can descend toward a
stable observed target using the actual Down-camera projected body footprint,
95% measured coverage, the normal 1.75m vertical reserve and 0.25m steps.
It is separate from disabled vertical confirmation probes; it never authorizes
an ascent without an upward depth camera. Unknown depth still rejects motion.
For v6/v8 matched fixed-ten evaluation, use `--candidate v8` below; the runner
enables eight grounded descent steps only in the candidate and reports that
behavioral difference. New process attempts use fresh ports to avoid stale
scene-service reuse. Keep at most one slot per GPU for reliable scene startup.

The 2026-11-15 fixed-ten comparison completed all ten tasks per version:
v6 and v8 each succeeded on 1/10, with 0 and 1 collision episodes respectively.
Although v8 reduced zero-action loops, it did not improve task success and is
not promoted to the default. Its new path exposed an additional bridge convex
collision/depth mismatch; the isolated bridge repair is not included in those
scores. See `experiments/skill_execution_20261115/REPORT.md` for trajectories,
controlled collision replays, protocol checks, and interpretation limits.

Navigation simulation evaluation uses the original fixed 10-task cohort in
`benchmarks/nisland0_skill_rgbd_fixed10_manifest.json` (24, 45, 68, 120, 3, 166,
207, 142, 5, 12), with 100 actions per task. Explicit subsets and short smokes
are local diagnostics, never substitutes for this full cohort. For a matched
v6/v7 comparison on the material-preserving repaired scene and calibrated rig:

```bash
.venv-sim/bin/python scripts/run_fixed10_comparison.py --output experiments/fresh_fixed10_comparison
```

This runs 10 episodes per variant, keeps infrastructure retry attempts, and
does not retry completed navigation failures or collisions. The scene/rig
variant differs from the original unmodified benchmark; do not mix those scores.

```bash
python -m pytest
python scripts/plan_from_graph.py --help
python scripts/run_sim_smoke.py --help
```

The 10-task pilot is a small, imbalanced diagnostic slice, not a powered
benchmark. Read `RESEARCH_PLAN.md` for the research questions and interpretation
limits.
