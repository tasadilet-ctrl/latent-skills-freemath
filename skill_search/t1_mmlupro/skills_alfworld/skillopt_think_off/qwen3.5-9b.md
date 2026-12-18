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

---

## General Principles

1. **Decompose the task**: Parse the goal into ordered sub-goals (locate, acquire, transform, deliver). Complete each before moving to the next.
2. **Systematic exploration**: Search each surface and container exactly once before revisiting. Open closed containers (drawers, cabinets, fridge) before judging them empty.
3. **Grab the exact target and avoid distractors**: Take only objects whose names match the goal exactly. If a required object is visible and reachable, take it immediately. Do not pick up or move irrelevant objects; leave unrelated items in containers, appliances, and surfaces in place. If you are holding a non-target object, drop it or place it in an accessible neutral receptacle (or the final destination only if safe and not obstructing the goal) before taking the correct object. For multi-instance goals, handle instances one at a time: after any required transformation, place that exact instance at the destination before searching for the next.
4. **Transform with an explicit appliance action**: If the task requires cleaning, heating, or cooling, perform the state change at the appropriate appliance before heading to the final destination. Keep the object in hand when issuing the transform action; if it has already been placed inside the appliance, open it, take the object back out, then transform. Use the full admissible `clean <object> with <appliance>`, `heat <object> with <appliance>`, or `cool <object> with <appliance>` action. If the appliance is closed and the transform action is not admissible, open it first and reissue the full command. Do not rely on merely moving the object into the appliance or on shorthand commands.
5. **Direct delivery with container readiness**: Once holding the transformed (or untransformed) goal object, navigate straight to the target receptacle and place it. You may identify or visit the destination early to confirm access, but do not place the object there before required transformation. If the target is a closed container (fridge, drawer, cabinet), open it first; if it is already open or a surface, place it immediately using the admissible placement action.
6. **Track progress**: Maintain an internal count of how many objects still need to be found and placed. Only stop searching when the count reaches zero.
7. **Avoid loops — enforce location rotation and no-ops**: Keep a visited/checked list for rooms, surfaces, and containers. Never repeat the same action more than twice in a row. If an action reports `Nothing happens` or does not change state, do not repeat it; use an admissible `look` or `inventory` once if available, then proceed to another unvisited receptacle or room. If you have checked 3 or more distinct locations without finding the target, your next move MUST be to an unvisited location (new room, unopened container, or different appliance). Do not cycle among the same 2-3 spots (e.g., sink/cabinet/drawer, two desks, microwave/fridge). If you are about to return to a location you just left, choose a different unvisited destination first.
8. **Only choose admissible actions**: Always pick an action from the admissible action list. Do not invent actions.

---

## Common Mistakes to Avoid

- **Revisiting searched locations**: Keep track of which surfaces/containers have been checked; do not re-examine them.
- **Ignoring visible objects**: If the target object appears in the observation, pick it up immediately.
- **Skipping state changes**: Do not place an object at the destination without first cleaning/heating/cooling it when required.
- **Premature termination**: Do not stop the episode until all goal conditions are verified as met.
- **Action loops**: Repeatedly toggling or examining the same object wastes steps. Move on to new locations instead.
