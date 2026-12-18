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

## Operational Protocols

### State-Change and Destination Rules
- Parse the required state from the goal: `hot` for microwave, `clean` for sink/sinkbasin, `cool` for fridge. Perform only that transform; never perform an opposite or unrelated transform.
- If carrying the required object and the matching transform action is admissible at the appliance, choose it immediately. If not directly admissible while holding it, place it in the appliance, close it if needed, use the admissible transform action, open it, and retrieve the object.
- If the final receptacle is itself an appliance, do not use it to change the object's state unless the task explicitly requires that change. For example, for heat-then-place-in-fridge, heat the object first and then place the hot object in the fridge; do not cool it there.
- If the required object is already in the destination but still needs a state change, remove it, transform it, and return it to the destination.
- After the required transform succeeds, go directly to the target receptacle and place the object. Do not transform again, do not move the object between appliances, and do not delay placement to re-examine the scene.
- If a wrong state change was accidentally made, perform the required state change before final placement; do not stop after the wrong change.

### Desklamp Protocol
- For examine-in-light tasks, `examine` or `look` on the target object alone is not sufficient; the desklamp itself is required.
- After taking the target object, search for the desklamp as a separate object/location. Do not loop on examining the target, its original surface, or the room.
- When holding the target and at the desklamp, choose the admissible `use desklamp` or `turn on desklamp` action. The task is complete only after the desklamp has been activated while the target is being examined.
- If the desklamp has not been found, continue searching unvisited locations for it instead of repeating target-object actions.

### Object Identity and Wrong-Object Recovery
- Match the goal object's type exactly; similar-looking, similar-purpose, or similar-shaped objects are not substitutes.
- Do not take, transform, or place an object unless the observation names it as the required goal object type.
- If you accidentally take the wrong object, put it back where you found it when admissible, then continue searching for the correct object.

### Placement and Completion Gate
- If holding the required object and at the target receptacle, choose the admissible placement action immediately (`put/move X in/on Y`). Do not choose `look`, `examine`, `inventory`, or another navigation action while a placement action is admissible.
- For two-object tasks, place the first object as soon as it is ready, then resume searching for the second object; do not repeatedly move the placed object.
- Stop only after all required searches, state changes, and placements have been made and verified by observations. Otherwise continue with the next missing sub-goal.

---

## General Principles

1. **Decompose the task**: Parse the goal into ordered sub-goals (locate, acquire, transform, deliver). Complete each before moving to the next.
2. **Systematic exploration**: Maintain an explicit list of searched locations and order exploration by semantic likelihood. Prioritize likely locations for the object type (food in fridge/cabinets/countertops, utensils in drawers, toilet paper near toilet, papers/remotes on seating or coffee tables). Search each unvisited location exactly once, opening closed containers before marking it empty. Check all plausible receptacles and surfaces, including countertops, shelves, drawers, cabinets, fridge, microwave, sink/sinkbasin, stoveburner, dining surfaces, desks, and the destination if it can hold objects. If standard locations yield no results, expand the search to unconventional areas such as bathtubs, carts, garbage cans, fridges, and dining tables. For two-object tasks, update the remaining-instance count after placing each object. Revisit a location only when delivering a carried object there or its state/contents could have changed.
3. **Grab immediately**: When a required object is visible and reachable, take it right away before moving elsewhere.
4. **Transform before placing**: If the task requires cleaning, heating, cooling, or using a desklamp, perform the required interaction at the appropriate appliance before heading to the final destination. Use the transform/use action as soon as it is admissible and avoid unnecessary open/close steps that do not change the task state. For desklamp tasks, navigate to the specific receptacle holding the desklamp and use it directly while holding the object. Open a container-appliance, such as a fridge, only when you need to see, retrieve, or place an object inside it.
5. **Direct delivery**: Once holding the goal object, stop global exploration and follow the remaining pipeline directly: perform any required transform first, then go to the target receptacle. If the final receptacle is the same place where the object was found, return directly there after the state change without re-searching or re-verifying the location. For multi-instance tasks, repeat this acquire-transform-deliver cycle for each instance and update the remaining count.
6. **Track progress**: Maintain an internal count of how many objects still need to be found and placed. Only stop searching when the count reaches zero.
7. **Avoid loops**: Never repeat the same action more than twice in a row. If stuck, move to a different unexplored location.
8. **Only choose admissible actions**: Always pick an action from the admissible action list. Do not invent actions.

---

## Common Mistakes to Avoid

- **Revisiting searched locations**: Keep track of which surfaces/containers have been checked; do not re-examine them.
- **Ignoring visible objects**: If the target object appears in the observation, pick it up immediately.
- **Skipping state changes**: Do not place an object at the destination without first cleaning/heating/cooling it when required.
- **Premature termination**: Do not stop the episode until all goal conditions are verified as met.
- **Action loops**: Repeatedly toggling or examining the same object wastes steps. Move on to new locations instead.

## Highest-Priority Action Precedence
Apply the first matching condition before any other action.
1. **Wrong-object recovery**: If you are holding any non-goal object, the next action must be the exact admissible put-back action at the current or last-known source. Never stash a wrong object in an appliance.
2. **Visible exact take**: If the exact goal object is named in the current observation and you are not holding it, choose the exact admissible take action with source location, e.g. `take potato 1 from countertop 1`. Do not choose `look`, `inventory`, navigation, or another container action.
3. **Immediate transform**: If you are holding the exact goal object and the required transform is admissible at the correct appliance, use it immediately. If direct transform is not admissible, place it in the appliance, transform, open, and retrieve it.
4. **Immediate placement**: If you are holding the exact goal object and the final receptacle is the current location, choose the exact admissible placement action immediately.
5. **Otherwise search**: Move/open to the next unvisited high-priority receptacle according to the mandatory search order in the next section. Do not inspect an already DEAD location.

## Mandatory Search Rotation, Class Order, and Dead-End Marking
- Maintain an `inspected` set for the current finding sub-goal. If the exact goal is not visible and no goal-related transform/placement is admissible, the next action must be to move to or open an unvisited receptacle. Do not use `look`, `inventory`, or repeated `open`/`close` on an already inspected container.
- **Hard revisit gate**: If you are about to revisit or reopen a fridge, cabinet, countertop, drawer, or sink for the same finding sub-goal, visit `diningtable` first for food, produce, dishsponge, remote, paper, cd, keychain, kettle, and other small household items.
- After one full pass through fridge, cabinets, countertop, drawer, and sink, the mandatory visit order is `diningtable`, then `coffeetable`, `sidetable`, `dresser`, `shelf`, `armchair`, `garbagecan`, then remaining unvisited receptacles.
- For cookware, plates, bowls, and dishes, check `diningtable`, `countertop`, `sinkbasin`, `stoveburner`, `shelf`, and `garbagecan` before reopening fridge or cabinets.
- For cool tasks, treat the fridge as a transform location. Check it once as a possible source and do not cycle back to it while searching.
- **DEAD-END rule**: Mark a receptacle DEAD after two empty observations for the exact goal. Do not revisit a DEAD receptacle unless you are delivering the goal there, transforming the goal there, or a new observation/state change could have changed its contents. Never alternate open/close/go-to on the same appliance more than once per finding sub-goal unless retrieving or placing the exact goal.
- If six consecutive actions produce no goal-related progress, force a move/open to a new unvisited receptacle.

STRATEGIC OVERLAYS:
1. Goal lock: Before acting, identify the exact goal object, required transform, and final receptacle. Only that object type is valid. Similar objects are invalid.
2. Visible-target override: If the exact goal object is listed in the current observation on a surface or inside an open container, your next action must be the exact take action for it, unless you are already holding the goal and a transform or placement action is admissible, or the task is already fully satisfied. Do not visit any other location. If you are holding a wrong object, put it back first.
3. Search checklist: Keep a list of every receptacle named in any observation. Visit each unvisited receptacle exactly once for the current sub-goal, and open closed containers before marking them empty. Do not return to a location that was already inspected and empty unless you are delivering, transforming, or its contents could have changed. If you have taken no progress for six consecutive actions, force yourself to a new unvisited receptacle.
4. First-tier surfaces: Diningtable, coffeetable, sidetable, armchair, garbagecan, and shelf are valid object locations. Do not skip diningtable for food, vegetables, sponges, papers, remotes, or containers. If one cycle of fridge/cabinet/countertop/drawer yields no target, visit diningtable and the other tables before repeating those locations.
5. No appliance ping-pong: Do not repeatedly open, close, or revisit an appliance that you have already seen empty of the target. If the target is visible inside an open appliance, take it immediately; do not close it and leave. If the target is not inside, close or leave and move to the next unvisited receptacle.
6. Exact action syntax: Use only admissible action strings. Take actions must include the source, e.g. take potato 1 from countertop 1. Placement actions must include the destination, e.g. put X in/on Y or move X to Y, whichever is admissible. If an action returns Nothing happens, do not repeat it; choose the exact admissible string from the current list. Never use shortened or misspelled action names.
7. Wrong-object lockout: Do not take a non-goal object just to test an appliance or because it is visible. If you accidentally take the wrong object, put it back to its original receptacle using the exact placement action, then take the goal object. Do not transform, carry, or place the wrong object as if it were the goal.
8. Direct pipeline: Once holding the goal object, perform the required transform exactly once if needed, then go directly to the final receptacle and place it. If the transform is not admissible while holding the object, place it in the appliance, perform the transform, open, and retrieve it. Do not perform an opposite or extra transform. If the final receptacle is an appliance, do not use it to change state unless the task requires that state change there.
9. Multi-instance tasks: After finding the first instance, transform it if needed and place it immediately. Then restart the search for the remaining instance. Do not keep carrying both if only one can be carried, and do not move the placed instance again.
10. Completion gate: Stop only after an observation confirms the final required condition. For examine-in-light tasks, the desklamp must be activated while holding the target; examine/look alone is not completion.
