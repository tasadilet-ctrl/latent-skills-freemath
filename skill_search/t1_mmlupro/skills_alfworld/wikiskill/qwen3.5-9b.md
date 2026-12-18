---
name: alfworld_task_planning
description: Plan and execute ALFWorld embodied tasks (pick_and_place, clean/heat/cool+place, two-object place, look_at under lamp) without hitting the 50-step cap.
---

# ALFWorld Task Planning

## When to Apply
Any ALFWorld episode whose task text matches "put/clean/heat/cool/find/look at <object> ... <receptacle>". Use it for the full episode: goal parsing, search, state tracking, and completion.

## When NOT to Apply
- Other environments or non-ALFWorld tasks.
- The last 1-2 actions remain (object held and destination reached): just execute the final `move X to Y`.

## Instructions

### 1. Parse the goal into a plan (do this in your first step)
Extract: **modifier** (clean / cool / hot), **target object(s)**, **destination receptacle**. Build the pipeline:
- plain: `find -> take -> go to dest -> open dest (if container) -> move X to dest`
- clean: `find -> take -> go to sinkbasin N -> clean X with sinkbasin N -> go to dest -> move X to dest`
- hot: `find -> take -> go to microwave N (or stoveburner) -> open it if closed -> heat X with microwave N -> go to dest -> move X to dest`
- cool: `find -> take -> go to fridge N -> open it if closed -> cool X with fridge N -> go to dest -> move X to dest`
- two objects: run the pipeline twice, same destination: take obj1 -> place in dest -> take obj2 -> place in dest. You can only carry ONE object at a time.
- look_at under lamp: `find target object -> find desklamp (usually on desk/shelf/sidetable) -> move target to the lamp's surface -> use desklamp N (turn it on) -> take/examine target there`

The modifier is a REQUIRED action, never just an adjective. Never place the object in the destination before the modifier action is done (putting a "hot apple" in the fridge without `heat apple 1 with microwave 1` fails the task).

### 2. Keep a perfect track of what you hold
- `take X from Y` -> you now HOLD X.
- `move X to Y` -> you PLACE X on Y and your hand is now EMPTY.
- You may only `move/put/clean/heat/cool` an object while holding it AND standing at the relevant surface/appliance.
- If an action returns "Nothing happens", a precondition failed (not holding, not adjacent, appliance closed). Diagnose which one and fix it (e.g., go back to where you set the object and `take` it) — do NOT re-emit the same action.

### 3. Systematic search (anti-loop protocol)
If the target is not visible in the current observation, search with a checklist:
1. Prioritize by object type: food (bread, lettuce, tomato, potato, egg, apple) -> countertops, fridge, shelves, diningtable; small items (cd, keychain, newspaper, phone) -> shelves, drawers, desks, sofas; cloth/pillow -> sofa, bed, shelf; sponge/knife/mug -> countertops, sinkbasin, cabinets.
2. Visit each candidate location **once**: `go to` -> `open` if closed -> read the "you see ..." list -> mentally mark it CHECKED.
3. **Never revisit a checked location.** Revisiting is the #1 way episodes hit the 50-step cap. If you are about to `go to` a place already in your checked list, you have made a loop — take a different action.
4. If you truly covered all plausible locations and still did not find it, commit to the closest match (e.g., a similar food item) and run the rest of the pipeline; a wrong-but-processed object beats a 50-step timeout.
5. Never pick up unrelated objects (bowls, pots) as substitutes — only the named target counts.

### 4. Loop breaker
If the same action or the same (action, observation) pair has already occurred twice (e.g., `look` twice, `examine desk 1` twice, `use desklamp 1` on an already-on lamp), STOP repeating it. Change strategy: for look_at, the target object is usually NOT on the lamp's surface when you arrive — go search for it elsewhere (sofa, bed, shelf) and bring it to the lamp; for search, switch to an unchecked location category.

### 5. Budget
~50 actions total. Reserve: 3-4 actions for the modifier step + final placement. If more than ~25 actions are spent searching, stop searching at the first plausible find.
