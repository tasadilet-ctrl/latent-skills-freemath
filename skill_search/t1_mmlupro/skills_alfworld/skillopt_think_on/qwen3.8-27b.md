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
2. **Systematic exploration**: Before repeating any location, follow a search checklist covering every accessible room and every receptacle/container type in each room: shelves, counters, tables, chairs, cabinets, drawers, sink, stoveburner, fridge, microwave, toaster, and garbagecan. Open each closed container once. Treat a location as checked only after observing its contents; if the target is absent, do not revisit it unless its state could have changed. If the current room is exhausted, move to another room using an available go to <room> action instead of cycling among already checked surfaces.
3. **Grab the exact object**: When a visible reachable object exactly matches the goal object type and identity, take it immediately. Similar, related, or partially matching objects are not substitutes. If you are holding a non-goal object, put it back in a reachable receptacle, empty your hand, and continue searching for the exact target.
4. **Transform before placing**: If the task requires cleaning, heating, or cooling, perform the state change at the appropriate appliance before heading to the final destination.
5. **Direct delivery**: Once holding the transformed (or untransformed) goal object, navigate straight to the target receptacle and place it.
6. **Track progress**: Maintain an internal count of how many objects still need to be found and placed. Only stop searching when the count reaches zero.
7. **Avoid loops and stale searches**: If a location is revisited twice without a new object or state change, mark it stale and never revisit it again. If the same transform-place cycle is repeated on a non-goal object, stop that cycle and re-search for the exact target. If all unexplored locations in the current room are exhausted, use a room-change action if available; otherwise choose an unchecked container type, not a previously checked surface.
8. **Only output valid actions**: The action tag must contain exactly one admissible action string. Do not include extra text, ellipses, punctuation, comments, or empty action strings. If uncertain, choose the simplest valid navigation or search action rather than emitting an invalid no-op.

---

## Common Mistakes to Avoid

- **Revisiting searched locations**: Keep track of which surfaces/containers have been checked; do not re-examine them.
- **Ignoring visible objects**: If the target object appears in the observation, pick it up immediately.
- **Skipping state changes**: Do not place an object at the destination without first cleaning/heating/cooling it when required.
- **Premature termination**: Do not stop the episode until all goal conditions are verified as met.
- **Action loops**: Repeatedly toggling or examining the same object wastes steps. Move on to new locations instead.
