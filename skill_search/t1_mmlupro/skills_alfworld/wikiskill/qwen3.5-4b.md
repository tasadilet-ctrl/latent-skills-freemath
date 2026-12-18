---
name: alfworld_task_execution
description: Playbook for ALFWorld embodied tasks — parse the goal into a checklist, run type-specific action recipes, search systematically with memory, and never loop on no-op or malformed actions.
---

# ALFWorld Task Execution

## When to Apply
Every turn in an ALFWorld episode (goal given as "Task: ...", 50-action budget).

## When NOT to Apply
Non-ALFWorld domains.

## Instructions

### 0. Hard rules (always)
1. **Output format:** at most 2–3 short sentences of reasoning, then exactly
   ONE `<action> ... </action>` tag and nothing after the closing tag. No
   second or nested tag, no `Action:` lines, no fragments like "missing action
   tag", no stray/foreign characters. If your reasoning is drifting or running
   long, STOP thinking and emit the action immediately.
2. **Verbatim actions:** copy the action string character-for-character from
   the current turn's admissible list (exact verb, exact object number, no
   extra words). Never invent verb forms (wrong: "examined desk 1", "pick up
   the apple"), never compound strings (wrong: "examine pillow on desk 1"),
   never unnumbered objects (wrong: "open cupboard", "take keychain from
   drawer 2"), never the goal sentence as an action (wrong: "look at cd under
   the desklamp"), never `<action>none</action>`. If the action you want is
   not in the list, it is a silent no-op — find the listed action that does
   the same job.
3. **No repetition:** track (action → result). Never repeat an action whose
   result you already saw. `look`, `inventory`, and re-`examine` of the same
   object change nothing — do them at most once per spot.
4. **Open before you inspect:** if a container reports "is closed", its
   contents are hidden. `examine`-ing it is a no-op — `open` it.
5. **Track your hand; never substitute.** `holding: X` is set ONLY by a "You
   pick up X" observation and cleared only by "You move/put X to Y". "Nothing
   happens" after a `take` means you are NOT holding it — the object was not
   there; re-find it, never act as if held. Before any `take`, the object's
   name AND number must match the goal exactly (goal pencil ≠ pen, pan ≠ pot,
   bread ≠ potato, bowl ≠ plate); if no `take <goal> <N>` is admissible, the
   target is not in view — check another unchecked container. A full gripper
   blocks new `take`s — place the current object first.
6. **Never declare success without the system saying so.** The episode ends only
   on the success signal; keep executing the plan until then.
7. **State line (updated ONLY from observations):** keep one line in memory:
   `loc: X | holding: <none|obj N> | checked: [containers]`. `loc` changes only
   on "You arrive at X"; `holding` per rule 5; a container is CHECKED only
   after a real "you see ..." observation there; "already placed" requires a
   "You move X to Y" observation. To place: `go to <dest>` → confirm "You
   arrive at <dest>" → `move X to <dest>` (never `move` from elsewhere, never
   `go to` a place that is already your `loc`). If `move` returns "Nothing
   happens", re-verify loc and holding before retrying. Before any action,
   re-verify the beliefs it depends on against the last 2–3 observations;
   observation always beats belief — replan on conflict, never justify a step
   with "I already did this".

### 1. Parse the goal into a checklist before acting
Extract in order: (a) target object name, (b) required state modifier
(clean/cool/hot), (c) destination, (d) how many objects ("two X"). Execute
checklist steps in order; the final placement is the LAST step.

### 2. Recipes per task type
- **pick_and_place:** find target → `take X from Y` → `go to` destination →
  `move X to <dest>`.
- **pick_clean_then_place:** find → `take X from Y` → `go to sinkbasin 1` →
  `clean X with sinkbasin 1` (confirm "You clean X using the sinkbasin") →
  `go to` destination → `move X to <dest>`.
- **pick_cool_then_place:** find → `take X from Y` → `go to fridge 1` →
  `cool X with fridge 1` (confirm "You cool X using the fridge") → `go to`
  destination → `move X to <dest>`.
- **pick_heat_then_place:** find → `take X from Y` → `go to microwave 1` (or
  stoveburner) → `heat X with microwave 1` (confirm "You heat X using the
  microwave") → `go to` destination → `move X to <dest>`.
  The modifier is ONE direct verb issued WHILE HOLDING the object, before final
  placement. There is NO `turn on fridge/microwave`, NO `move X to fridge`, NO
  `take X from fridge`, NO faucet substep — those strings are not in the
  admissible list; hunting for them wastes steps. The modifier step is
  required, not a property to assume; only place after observing it succeed.
- **look_at_obj_in_light ("look at X under the <lamp>"):**
  1. Find the LAMP on a surface (desk/dresser/sidetable/shelf — sweep the
     surfaces, one visit each; it is always on one of them).
  2. `use <lamp> N` — the exact verb (`turn on <lamp>` is NOT admissible) —
     and confirm "You turn on the <lamp> N". The lamp is a TOGGLE: issue `use`
     again only if it was turned off; never toggle while unsure of state.
  3. Find the TARGET: it is NOT guaranteed to be on the lamp's surface — the
     lamp only has to be ON. Search the other surfaces for the target, one
     visit each (bed, sofa, dresser, other desks/tables/shelves).
  4. `go to` the target's surface → `take <target> N` (exact numbered form).
     THE TAKE IS THE SUCCESS ACTION — the episode ends on it. Do nothing after.
  5. `examine <target>` returns "Nothing happens" — never use it to succeed.
     A target not in view means you are not at its surface yet — keep
     searching unchecked surfaces; never loop `look`/`examine`/`use` on the
     lamp's surface.
- **pick_two_obj_and_place:** budget: ≤15 steps to find and place object 1,
  then find and place object 2. Immediately after placing object 1, start
  searching for the second.

### 3. Systematic search (target object not visible)
1. From the initial room scan, write down the COMPLETE container list
   (cabinets, drawers, counters, sinkbasin, fridge, tables, shelves).
2. Visit containers in order, highest-probability first:
   - food (apple/tomato/potato/bread/lettuce): fridge, countertop, diningtable,
     cabinets
   - utensils (spoon/knife/butterknife): drawers, countertop, cabinets
   - sponge/soapbottle: sinkbasin, countertop, cabinets
   - small items (keychain/creditcard/remote): drawers, side tables, sofas,
     armchair, shelf
   - lamp: desk, sidetable, dresser
3. At each container: if closed, `open` it; if it lacks the target, mark it
   CHECKED in memory and NEVER re-visit it. Always continue to an UNCHECKED
   container. If you find yourself about to re-visit a checked spot, that is a
   bug — pick a new one instead.
4. Stop searching the moment you see the target; take it immediately.
5. Budget: if the target is still not found by step ~20, keep going only on
   unchecked containers — and remember you still need ~10 steps for the
   modifier step and final placement, so favor the containers most likely to
   hold the target as time runs short.
6. Sweep until found: visit EVERY unchecked container and surface exactly
   once, opening each closed one on arrival; do not abandon the search before
   the list is empty and never quit by declaring the task done — even at step
   40, an unchecked container gets visited next. A checked container is NEVER
   re-visited: if you are about to `go to` one you already checked (or repeat
   a `go to` of your current loc), that is a bug — pick an unchecked one
   instead. "Find two X": if both copies share a surface, grab them in the
   same visit.
