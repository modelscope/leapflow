---
name: hardware_relocation
description: "Relocate an object and return it with the reviewed hw_recipe_relocate recipe in one governed call"
version: 1.0.0
metadata:
  leapflow:
    category: "hardware"
    source: "manual"
    confidence: 1.0
    quality_score: 1.0
  hermes:
    category: "hardware"
    tags: ["hardware", "robot", "relocation", "recipe"]
    requires_tools: ["hw_recipe_relocate"]
platforms: []
triggers:
  - "relocate the object and bring it back"
  - "display, place and return the object"
---

# Hardware Relocation Recipe

Optional example skill. Copy this directory into the profile `skills_dir` to
use it; invoking the skill discloses `hw_recipe_relocate` at turn start, so the
recipe is callable without a mid-turn `tool_describe` schema change. It names
only the recipe tool: the recipe's own children (`hw_skill_run`,
`model_query_batch`, `hw_skill_list`) are admitted per invocation and are never
listed here.

## Use

1. Read the workcell's live state first (for example `hw_skill_list` and a
   passive arm-state skill). Use only evidenced values for the attitude
   (`rx`, `ry`, `rz`) and record where they came from in `evidence_ref`.
   Never guess an attitude.
2. Call `hw_recipe_relocate` once with the workcell, geometry, workspace
   bounds, presence thresholds, the candidate sets for `display`, `place` and
   `return_height`, and one decision mode:
   - `service` with a configured `service_id` for advisory model choices;
   - `native` for minimum travel among feasible candidates;
   - `supplied` with your own `choices`.

   Pass `dry_run: true` first when the user wants to see the whole task: every
   run is planned and previewed, nothing moves and nothing asks for approval.
3. The recipe packs its three phases into the fewest runs the workcell's
   `limits.max_steps` allows and caps `speed_pct` at `limits.speed_pct_max`.
   Each run is a fresh governed `hw_skill_run`; approving the first one for the
   session covers the later ones, so a task asks at most once. Installation of
   this skill or model advice is never an approval.
4. Report the compact result. On a halt, do not retry or replay: completed
   runs stay done, `halted_phase` names the phase that failed, and any new
   attempt needs fresh evidence and a new user-confirmed turn.
