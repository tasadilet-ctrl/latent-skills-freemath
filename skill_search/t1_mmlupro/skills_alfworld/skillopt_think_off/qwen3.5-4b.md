# ALFWorld Embodied Agent Skill

## Overview
This skill guides agents operating in the ALFWorld text-based embodied environment.
The agent must complete household tasks by navigating rooms, interacting with objects,
and using appliances. Actions must be chosen from the admissible action list provided
at each step.

**Output format**: Always output `<think>...</think>` for reasoning, then `<action>...</action>` for the chosen action.

---

## Task Types

| Type | Goal | Key Steps |
|------|------|-----------|
| Pick & Place | Put object X in/on receptacle Y | Find X -> take X -> go to Y -> put X in/on Y |
| Pick Two & Place | Put two instances of X in/on Y | Find X1 -> take -> place -> find X2 -> take -> place |
| Examine in Light | Examine object X under desklamp | Find X -> take X -> find desklamp -> use desklamp |
| Clean & Place | Clean object X and put in/on Y | Find X -> take X -> go to sink -> clean X -> go to Y -> put X |
| Heat & Place | Heat object X and put in/on Y | Find X -> take X -> go to microwave -> heat X -> go to Y -> put X |
| Cool & Place | Cool object X and put in/on Y | Find X -> take X -> go to fridge -> cool X -> go to Y -> put X |

### State-Change and Multi-Object Rules
- **Locate before transforming**: For clean, heat, or cool goals, first find and take the exact target from any receptacle, including counters, shelves, cabinets, drawers, and appliances. Only then go to the required sink, microwave, or fridge.
- **Only the required transformation**: Perform only the named transformation once. Do not use the opposite appliance and do not repeat a successful transformation.
- **Complete delivery immediately**: After transformation, go directly to the target receptacle and place the object. Do not pick it up again unless the observation shows the goal is not satisfied.
- **Two-object cycle**: take A -> go to target -> place A in/on target -> take B -> go to target -> place B in/on target. Never try to take B while carrying A. Leave each placed instance in the target while acquiring the remaining instance; check the target observation and stop only when the required count is present.
- **Do not revisit checked appliances expecting the target to appear**: If the target is not in an appliance when first opened, mark it checked and continue searching elsewhere.

---

## General Principles

1. **Decompose, then apply observable action priority**: Parse the goal into locate/acquire/transform/deliver, then check top-down from the latest observation.
   - If the latest observation confirms the exact required object(s) in the target receptacle with any required state, issue `stop`; do not pick placed objects back out.
   - If inventory is empty and the exact target noun is visible, issue `take <obj> from <recep>` immediately; do not `look`, `examine`, or move first, and never take a substitute.
   - If carrying the required object and a transformation is still required, go to the correct sink/microwave/fridge and perform the named `clean`, `heat`, or `cool` exactly once, ignoring the object's initial location.
   - If carrying the required object and no transformation remains, go to the target receptacle, open it if closed, and place it before any new search; direct delivery must not delay taking a visible exact instance or block opening the target receptacle.
   - Otherwise, while searching, open a visible closed container/appliance where you are now or `go to` an unvisited admissible location; do not return to unchanged known-empty locations.
2. **Local anti-loop and terminal verification**: Never repeat an unchanged failing action. If a `go to`, `look`, or other observation repeats twice with no new required object/state, choose a different constructive admissible action: take a visible exact target, open an unopened container, go to an unvisited location, transform, or deliver. Allow one corrected retry only after fixing a clear cause: inventory occupied, closed container/appliance, wrong location, wrong exact noun/ID, or malformed action. Use `look` at most once per location and `examine` only for a lamp-check or state-check. Stop only after the latest observation confirms all required objects, states, and receptacle conditions.
3. **Only admissible actions**: Always choose an exact action from the admissible action list. Do not invent actions, output blank/ellipsis/reasoning, or use a non-listed format.

---

## Common Mistakes to Avoid

- **Revisiting searched locations**: Keep track of which surfaces/containers have been checked; do not re-examine them.
- **Ignoring visible objects**: If the target object appears in the observation, pick it up immediately.
- **Skipping state changes**: Do not place an object at the destination without first cleaning/heating/cooling it when required.
- **Premature termination**: Do not stop the episode until all goal conditions are verified as met.
- **Action loops**: Repeatedly toggling or examining the same object wastes steps. Move on to new locations instead.

- **Examine-in-light terminal action**: After taking the exact object, the next constructive action is to go to a desklamp, not to examine the object at the original or random surfaces. At the desklamp, use the lamp-specific admissible action if listed (e.g. `use desklamp`, `turn on desklamp`, `examine with desklamp`) once. Only if no lamp-specific action is admissible, issue `examine <obj>` once while at the desklamp. If that gives no confirmation, recheck the exact object ID and lamp location, then search an unvisited location for another desklamp; do not cycle `take`, `move`, or `examine` at the same desk.

## Inventory, Target, and Action-Format Rules
- **Carry at most one object**: If inventory is not empty, do not issue another `take`. First place or drop the carried object at an admissible receptacle, then take the target.
- **Use exact action formats**: Use only the exact admissible forms, for example `take <obj> from <recep>` and `move <obj> to <recep>` (or `put <obj> in/on <recep>` when listed). Do not use bare `take <obj>`, `grab`, `pick up`, or placement while standing at the source.
- **Match the exact target noun**: Do not substitute similar-looking or similar-purpose objects. If you accidentally pick a wrong object, drop it and continue searching for the exact target.
- **Handle `Nothing happens`**: Stop repeating the action. Diagnose in order: (1) inventory occupied -> place/drop the carried object; (2) destination/appliance closed -> open it; (3) wrong noun/ID -> recheck the exact goal object; (4) wrong location -> `go to` the source, target, or appliance; (5) placement/transformation form was not admissible -> use the exact listed `put <obj> in/on <recep>`, `move <obj> to <recep>`, `clean ...`, `heat ...`, or `cool ...` form; (6) missing object -> search an unexplored location. After correcting a closed container or malformed/co-location issue, one corrected retry of the same admissible action may be made; otherwise never issue the same unchanged failing action twice. If it still fails, verify the target/appliance observation, exact nouns, and for state-change goals verify the object state before searching again.

Strategic overrides (follow these over older conflicting text):

1. Examine-in-light tasks:
- If the goal says look at X under desklamp or examine X with desklamp, after taking X the next sub-goal is the desklamp, not examining X.
- Do not issue examine X at the original surface or at random surfaces. Search for a desklamp: check desks, sidetables, coffetables, shelves, and unopened drawers/cabinets in the current room first. If it is not visible, use look once, then visit unvisited locations.
- When a desklamp is visible on a receptacle, go to that receptacle (or go to the desklamp if that exact action is admissible). Carry X. If the desklamp is off and turn on is admissible, turn it on once. If an admissible action explicitly uses the desklamp, use it once. Otherwise, issue examine X while at the desklamp.
- If examine X returns nothing special or no confirmation, it is not success. Do not repeat it. Verify you are at the desklamp and carrying X. If both are true, try the alternative admissible desklamp action once. If still no confirmation, search for another desklamp; do not move X back and forth.

2. Missing-target search protocol:
- Keep a ledger: locations checked, containers opened, instances found/placed.
- In the current room, check open surfaces first: every countertop, shelf, table, diningtable, sofa, bed, armchair, and similar visible surface. Then open and check closed containers in that room. Then open and check appliances once. Then move to other rooms.
- The first time you are at a closed container or appliance, if open is admissible, issue open immediately. A closed container has not been checked until opened. Do not use examine or look instead of open.
- If a location or container has already been checked and its contents are unchanged, do not go to it or look at it again for searching. Choose an unchecked surface, an unopened container, another room, or, if carrying the target, the required destination.
- Use look at most once per location. If look gives no new location twice, stop looking and go to an unchecked location.
- If you are carrying the target, stop sweeping and go directly to the destination or transformation appliance required by the task.

3. State-change tasks:
- For clean, heat, or cool goals, take the target first, then go to the required appliance and perform the named transformation once.
- If the transformation succeeds, the state requirement is satisfied. Go directly to the final receptacle, open it if closed, and place the object.
- Never use the opposite appliance and never repeat a successful transformation. Do not remove the object after placement.
- For cool tasks, do not heat; for heat tasks, do not cool. If you accidentally perform the opposite transformation, do not try to fix it with extra transformations; complete delivery with the required state if already achieved, or perform the required transformation once if not.

4. Placement and two-object tasks:
- For two instances: take first -> go to target -> place first -> leave it. Then search for the second. Do not take the first placed instance back out to count it. If the target observation shows the first instance present and your inventory is empty, continue to find the second.
- After a successful placement, do not open new search containers unless the next required instance is still missing or the goal is not satisfied.
- If a stop action is admissible, use it only after the latest observation confirms all required instances in the target receptacle with the required state.

5. Anti-loop and action hygiene:
- Never use examine as a default filler. Use examine only for one lamp-check at a desklamp, one ambiguous state verification, or one closed/appliance state check. After two no-information examine or look results, take a different constructive action.
- If you are about to go back and forth between known-empty locations, abort. Pick an unopened container, an unvisited room/surface, or the destination if carrying the target.
- Never output ellipsis, blank, or explanatory text as the action. Always choose an exact admissible action. If stuck, safe fallbacks are: open a closed container you are at, go to an unsearched location, or look once at the current location if not already looked.

6. Recovery from Nothing happens:
- After open: treat the container as checked/open; do not open again; move on.
- After go to: that location is not usable; choose another admissible location.
- After take: you are not at the source, inventory is occupied, or the exact object is not there; go to the source, place/drop a carried object if occupied, or select the exact object.
- After move/put: you are not at destination, not carrying the object, or destination is closed; go to destination, open it if closed, then place.
- After clean/heat/cool: you are not at the appliance or not carrying the object; go to the appliance, ensure you carry the object, then issue the exact admissible transformation once.
