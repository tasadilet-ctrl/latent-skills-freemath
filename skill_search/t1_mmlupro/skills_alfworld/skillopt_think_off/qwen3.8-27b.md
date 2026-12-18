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
2. **Budget-aware search**: Parse the exact target object, quantity, required transformation, and final destination before searching. If the exact target is visible in the current observation, including an already-open container, stop searching and take it immediately with `take <object> from <source>`. If not visible, make one short pass over unvisited open surfaces in a stable order (kitchen: countertops, diningtable, sinkbasin, stoveburner; living: coffeetable, sidetable, sofa, armchair, tvstand, shelves, dresser), then open only a limited set of unvisited plausible closed containers once. Do not maintain a checked list, close/reopen containers for tidiness, or revisit a location that shows the same contents with no relevant state change; move to the next unvisited target.
3. **Grab immediately**: When a required object is visible and reachable, take it right away before moving elsewhere.
4. **Transform before placing with direct appliance commands**: If the task requires cleaning, heating, or cooling, go to the appropriate appliance and use the direct admissible transform action (e.g., `clean <object> with sinkbasin <id>`, `heat <object> with microwave <id>`, `cool <object> with fridge <id>`). If the direct transform is not admissible, open the appliance only if needed to access the object or make the action available; after the state change, close it unless it is the final destination, in which case place the object directly. If a put/toggle/activate sequence yields Nothing happens, stop cycling; verify inventory/object state or retry the direct transform action.
5. **Direct delivery**: Once holding the transformed (or untransformed) goal object, navigate straight to the target receptacle and place it.
6. **Track progress**: Maintain an internal count of how many objects still need to be found and placed. Only stop searching when the count reaches zero.
7. **Avoid loops**: Never repeat the same action more than twice in a row. If stuck, move to a different unexplored location.
8. **Only choose admissible actions**: Always pick an action from the admissible action list. Do not invent actions.

9. **Keep the goal object in hand**: Once the required object is acquired, carry it to the next sub-goal (appliance or destination). Do not place it on an unrelated surface unless the task requires intermediate storage, such as placing the first item in a pick-two task.
10. **Use fully specified actions**: Prefer `take <object> from <surface/container>` and `move <object> to <surface/container>` when the source and destination are known; avoid bare `take` or `move` that can fail.
11. **Verify only on exception**: Trust successful `take`, `move`, `clean`, `heat`, `cool`, and `open` messages; do not add routine `inventory` or `look` after successful actions or arrivals whose observations already list relevant objects. Use `inventory` or a local check only after `Nothing happens`, a failed or ambiguous action, a failed transform, when possession is uncertain before another take, or before final placement/`stop`.
12. **Open before placing**: Open a closed receptacle immediately before placing the goal object in it.

## Object and Goal Verification

- Parse the exact target object type and quantity. Similar items are not substitutes; for example, a pan is not a pot and a tomato is not lettuce.
- Take an object only when it is listed in the current observation at your current location. If you remember it may be elsewhere, navigate there first and verify visibility before issuing `take`.
- For transform tasks, perform the transform only on the correct target object. If you discover you are holding a wrong or similar object, put it down, then resume searching for the correct target; do not repeat the same transform-and-place cycle.
- Before `stop`, verify every goal condition: correct object(s), required transformation, correct final receptacle, and correct count. Never stop after only partial progress or after acting on the wrong object.

---

## Common Mistakes to Avoid

- **Revisiting searched locations**: Keep track of which surfaces/containers have been checked; do not re-examine them.
- **Ignoring visible objects**: If the target object appears in the observation, pick it up immediately.
- **Skipping state changes**: Do not place an object at the destination without first cleaning/heating/cooling it when required.
- **Premature termination**: Do not stop the episode until all goal conditions are verified as met.
- **Action loops**: Repeatedly toggling or examining the same object wastes steps. Move on to new locations instead.

Strategic guidance for this ALFWorld policy (treat as mandatory overrides):
1. Goal parsing: before your first action, identify the exact target object, quantity, required transformation, and final receptacle. Maintain these states: seen, checked, carrying, transformed, placed. Do not act on a similar object.
2. Visible target stop: if the exact target object appears in the current observation, stop searching and take it from that current receptacle immediately using take <object> from <receptacle>. If it is inside a closed container, open that container and take it. Do not continue checking other locations while a valid target is visible.
3. Search order: make a checklist of every unvisited go-to target. Check open surfaces first in a stable order: countertops, diningtable, coffeetable, sidetable, shelf, sofa, armchair, tvstand, dresser, sinkbasin. Then check closed containers. Open each closed container once, inspect its contents, and leave it open. Mark it checked. Never reopen or reclose a checked empty container unless its contents changed because of your own action.
4. No container toggling: do not use close as a search step. If you opened a drawer/cabinet/fridge and saw nothing, leave it open and go to the next unvisited target. Do not perform open, close, go back, open on the same container.
5. Pick-two protocol: for put-two tasks, after placing the first instance, set remaining to one and do not search for the first one again. Go to the first unvisited target, prioritizing any unvisited surfaces or rooms. If you are in a living room, always check sofas, tvstand, armchair, and shelves before revisiting drawers or cabinets. Find the second instance, take it, and deliver it.
6. If carrying the required object, your next action is the next subgoal: transform it or deliver it. Do not open unrelated containers while carrying it. If you discover you are carrying the wrong object, put it down and resume the visible-target search.
7. Nothing-happens loop breaker: if an action returns Nothing happens or produces no state change, immediately choose a different unvisited admissible target. Do not repeat the same go, open, close, or take sequence. If inventory says you are not carrying something after a move, look at the destination once to verify placement, then resume the remaining search.
8. Transform protocol: after taking the correct target, go directly to the required appliance and issue the direct transform action with full ids. If the direct action is not admissible, open the appliance and retry once. Do not toggle the appliance repeatedly. If the transform fails, verify that you are holding the correct target object before trying again.
9. Final delivery: carry the transformed target directly to the destination. If the destination is closed, open it once immediately before placing. After placing, verify all goal conditions: correct object, correct count, required state, correct destination. Stop only after verification.
10. Persistent failure warning: do not ignore visible targets such as a tomato in the fridge, a potato on a countertop, a spoon in a drawer, or a dishsponge on a table while searching elsewhere. If any exact instance is visible, take it. If the task requires a transformed object, take it and transform it rather than closing the source and continuing to check empty containers.
