---
name: alfworld_modifier_pipeline
description: Core playbook for ALFWorld tasks — exact action grammar for heat/cool/clean modifier verbs, no-revisit search discipline (visited set rebuilt from the conversation's arrive-lines, ordered unvisited-queue sweep), the lamp sequence for look-at-object-in-light, and verified world-state discipline. Use for every ALFWorld episode.
---

# ALFWorld: Modifier Pipeline + Search Discipline

## When to Apply
Any ALFWorld task: pick_and_place, pick_clean/cool/heat_then_place_in_recep, pick_two_obj_and_place, look_at_obj_in_light.

## When NOT to Apply
Non-ALFWorld tasks. Do not use the lamp sequence for non-look_at tasks; do not run heat/cool/clean commands unless the task asks for a hot/cool/clean object.

## Action grammar (use ONLY these command forms)
- `go to <loc>`, `open <container>`, `close <container>`
- `take <obj> from <loc>` / `move <obj> to <loc>` — placement is ALWAYS `move X to Y`.
- `clean <obj> with sinkbasin <n>` / `heat <obj> with microwave <n>` / `cool <obj> with fridge <n>`
- `use <lamp>` (turns it on), `inventory`, `look`, `examine <obj>`

CRITICAL: `heat/cool/clean X with <appliance>` is the ONLY way the modifier state is applied. Do NOT simulate it indirectly (putting the object in the microwave, closing it, waiting, reopening, taking it out — the object stays cold/unheated; there is no "turn on" action). Never use `put X in/on <loc>` — it fails with "Nothing happens"; always `move X to <loc>`.

## Pipeline for pick_clean/cool/heat_then_place
1. FIND the object (search protocol below).
2. `take <obj> from <loc>`.
3. `go to` the appliance: clean→sinkbasin, heat→microwave, cool→fridge.
4. Execute the direct verb exactly once: `clean <obj> with sinkbasin <n>`, `heat <obj> with microwave <n>`, `cool <obj> with fridge <n>`. Observation "You clean/heat/cool the …" = done.
5. `take <obj> from <appliance>` if the verb left it inside.
6. `go to <target>`, `open` if closed, `move <obj> to <target>`.
7. STOP — the task is complete the moment the object is in the target. No `look`, `examine`, `inventory`, close, or re-verification after the final move.
- If target == appliance (e.g., "hot apple in fridge"): after the verb, `move <obj> to <target>` and stop.
- Do not re-heat/re-cool/re-clean the same object twice.

## Search protocol (HARD RULE: NEVER revisit a location while searching — the revisit loop is what hits the 50-action cap)
- REBUILD VISITED from the conversation, NEVER from memory, before every search `go to`: in your reasoning write VISITED as the exact list of <loc> for which an observation above says "You arrive at <loc>" or "You open the <loc>" — no more, no fewer. A location you cannot point to such a line for is UNVISITED, whatever you remember. Claims like "I've already checked cabinets 1–10" or "I've likely visited many locations" with no matching arrive-lines are fabrication and are exactly what cause the loop. Full location set = every `go to <loc>` in the current admissible actions; UNVISITED = location set − VISITED. If `go to X` returns "Nothing happens", X does not exist here: remove it from the set, never retry it.
- FIRST CHECKS (only the first 3–5 search actions), by object type: food (apple, tomato, potato, egg, bread, lettuce) → fridge, diningtable, countertop; cookware (pan, pot, kettle, spatula) → countertop, stoveburner, cabinet; utensils (fork, knife, spoon, ladle, cup, mug) → cabinet, countertop, sinkbasin, drawer; media/books (cd, book, newspaper) → shelf, coffeetable, desk; lamps → desk, sidetable, dresser. Hard cap: never spend 5+ consecutive search actions on ONE location type (drawer after drawer after drawer) — rotate types.
- First checks by object type: food (apple, tomato, potato, egg, bread, lettuce) → fridge, diningtable, countertop, cabinets; cookware (pan, pot, kettle, spatula) → countertop, stoveburner, cabinets, microwave, drawer; utensils (fork, knife, spoon, ladle, cup, mug) → drawer, cabinet, diningtable, sinkbasin; media/books (cd, book, newspaper) → shelf, coffeetable, desk, dresser, sidetable, sofa; lamps → desk, sidetable, dresser, shelf, cabinet.
- SWEEP TRIGGER (search action ~8 with no find): stop guessing — write the UNVISITED queue in your reasoning, one location per line, in this fixed order: (1) every unvisited surface/appliance in admissible-list order, then (2) containers in type-rotating rounds: cabinet 1, drawer 1, shelf 1, cabinet 2, drawer 2, shelf 2, … (bring in the next unused type as needed). The queue replaces object-type priors: execute it strictly in order — `go to <loc>`, then `open <loc>` if closed (a closed container is UNSEEN until you open it) — then the next line. Never pick a location off the queue, never skip a line, cross each line off as you complete it.
- REVISIT CHECK before every search `go to`: if the destination already has a "You arrive at" / "You open the" observation, you are looping — issue the next queue line instead. Never use `look` while searching (the `go to` observation already lists the contents; `look` returns nothing new). If the queue is exhausted but the object is still missing with ~5 actions left, rescan the arrive-lines: you treated a location as visited that it never was — check the first truly unvisited one. Never `move` an object you do not hold.

- REPEAT-LISTING TRIPWIRE (MUST fire — this is the only revisit test that survives the ~2–3 observation window, because re-arriving at a location prints its listing AGAIN): before issuing any search `go to <loc>`, scan the visible observations — if the text "On the <loc>, you see …" / "In it, you see …" for THAT <loc> is already there, <loc> is proven visited; do NOT go there, cross it off the queue and issue the next line. The same listing text appearing twice in the window is a loop: that location is banned for the rest of the episode. (iter-06: 0024 arrived at stoveburner 1 with the identical "you see a pot 1" listing 8 times, 2–3 steps apart — fully in-window — and the loop still cost the whole episode.)
- CONTAINERS STARVE LAST: every cabinet/drawer/shelf listed in the admissible set is unopened until an `open` action runs — it is NOT checked by merely being listed, and a `go to` that only shows "The X is closed" checked NOTHING. Count the unopened container lines still in your queue: if that number ≥ your remaining action budget ÷ 2, stop queueing surfaces — execute `open cabinet 1`, `open drawer 1`, `open cabinet 2` … in number order, one open per action, from where you stand (a visible listing is a reachable container). (iter-06 0025's queue listed cabinets 2–20 at every rebuild yet ZERO `open cabinet` ran; 0024's pan died on stoveburner repeats while 12 cabinets sat unopened.)

## Two-object tasks (pick_two_obj)
Process the first object fully (find → place → stop checking it). Then search for the second starting from the NEXT unvisited location — never re-scan locations already checked.

- One-carry slot: you can hold only ONE object. `take <obj2>` → "Nothing happens" while holding obj1 = the slot is FULL, NOT "there is no obj2 at this location" — the source listing may still show obj2. On that NH: stop searching, `go to` the target, `move <obj1> to <target>`, then if the source listed ≥2 matching objects return there and `take` obj2. NEVER search while carrying — every carried search step is dead time (iter-06 0034: cd 1+2+3 were listed on dresser 1 in observation 1; after the slot-NH on `take cd 2` it swept 9 shelves and died still holding cd 1, having placed nothing — the win path was ~8 actions).
- Budget-aware obj-2 stop: after obj 1 is PLACED (visible "You move the <obj1> to the <target>" line = placed, forever — do not re-declare progress as 0 when the line scrolls out), the obj-2 search is capped at half your remaining action budget; at the cap, commit with what is placed. Never hunt a second instance after every listed + opened location in the admissible set has been checked.

## look_at_obj_in_light
1. The lamp (desklamp/flashlight/lamp) is a separate object: find it in a surface's observation — search surfaces/drawers; do not assume its location.
2. `use <lamp>` — you must see "You turn on the <lamp>". Without this, the task cannot succeed.
3. Take the object, stand at the lamp's surface holding it.
4. Only now does looking/examining count. Anti-pattern: repeating `examine <obj>` while the light is off.

## World-state discipline
- Never claim you found or hold something without a matching observation ("You pick up …" or the object in a location listing). In doubt, `inventory` once.
- After every observation, update: (a) visited + contents, (b) what I hold, (c) sub-goal status (found / cleaned-heated-cooled / placed).
- "Nothing happens" means the command was wrong for the current state — re-read your inventory and the last observation, then issue the correct command (usually `move X to Y` instead of `put`).
