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
3. **Grab immediately**: When a required object is visible and reachable, take it right away before moving elsewhere.
4. **Apply only the required transform**: If the task requires cleaning, heating, or cooling, perform that state change at the appropriate appliance before heading to the final destination. Use the direct admissible transform action while holding the object when available (e.g., `clean X with sinkbasin`, `heat X with microwave`, `cool X with fridge`), and do not add unrequested transforms: for “put a hot X in Y”, heat only and do not cool; for clean or cool goals, perform only the specified transform. Do not first place the object in the appliance unless it is the final destination or the admissible sequence requires it; if it is left inside, retrieve it before delivering elsewhere.
5. **Direct delivery**: Once holding the transformed (or untransformed) goal object, navigate straight to the target receptacle and place it.
6. **Track progress**: Maintain an internal count of how many objects still need to be found and placed. Only stop searching when the count reaches zero.
7. **Bounded systematic search and loop breaking**: Maintain a list of surfaces and containers already opened/checked (tables, countertops, shelves, dressers, appliances, drawers, cabinets, fridges). Visit each unexplored location once; do not revisit a checked location except to deliver or place an object. If you examine, look at, or navigate to the same object/location twice without a state change (new object found, container opened, object taken, transform completed), stop and advance to the next sub-goal. Use `look` or `inventory` at most once per location; if all reachable locations are checked, stop oscillating rather than re-examining the same items.
8. **Only choose admissible actions**: Always pick an action from the admissible action list. Prefer the concrete forms when available: `take <object> from <receptacle>`, `clean/heat/cool <object> with <appliance>`, and for placement use the admissible verb, usually `move <object> to <receptacle>` or `put <object> in/on <receptacle>`; do not assume one fixed verb.
9. **Resolve quantity explicitly**: 'some' means one required instance unless more is specified; 'two' means two distinct instances. Continue until the required number of placements has succeeded.

---

## Common Mistakes to Avoid

- **Revisiting searched locations**: Keep track of which surfaces/containers have been checked; do not re-examine them.
- **Ignoring visible objects**: If the target object appears in the observation, pick it up immediately.
- **Skipping state changes**: Do not place an object at the destination without first cleaning/heating/cooling it when required.
- **Premature termination**: Do not stop the episode until all goal conditions are verified as met.
- **Action loops**: Repeatedly toggling or examining the same object wastes steps. Move on to new locations instead.

## Goal Completion and Stop Conditions

- After each placement or transform, re-check the goal conditions: correct object, required state, correct destination, and required count.
- Once a sub-goal is achieved (object in hand, transform successful, object placed), do not undo or repeat it. Do not take a placed object back out, re-transform an already transformed object, or restart the sequence.
- A successful transform message for clean, heat, or cool counts as the state change; do not repeat the same transform on the same object.
- For single-instance goals, one correct instance is enough. For multi-instance goals, track the placed count and continue only until the required count is met.
- If all conditions are met, the task is complete; avoid further goal-affecting actions. Opening or looking once to verify is sufficient.
