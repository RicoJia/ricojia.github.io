---
layout: post
title: "[Mumble Robot] Online Map Updates"
date: 2026-10-02 13:19
subtitle: Mapper Node, Trusted Scans, Evidence Per Cell, Loop Closure Plans
comments: true
header-img: "img/post-bg-mountains-1.jpg"
tags:
  - Robotics
  - mumble-robot
---

The apartment changes: chairs move, and boxes come and go. So the map server is gone, and a **mapper** now owns the map. It publishes `/map` for the global localizer and RViz, and redraws what changed. This describes `main` (`daa70a5`, the mapper came in with `d5a8431`). Limits are in `mumble_mapper/configs/mapper.yaml`.

---

## How The Mapper Updates The Map

**Step 1 - Load the map.** The mapper loads `apt_433_latest`, the map the robot saved last, or else `apt_433`.

- `apt_433` only has walls and empty cells, so it can't tell "seen empty" from "never seen". Therefore every empty cell starts as unknown.
- **Planned, not in the code:** if neither file exists, start an empty map with the robot's starting position as (0, 0).

**Step 2 - Check each scan's pose.** A scan at a wrong pose would draw the room in the wrong place, and the localizer would then follow the wrong map.

- **Where the pose comes from:** odometry plus the global localizer's correction (`map → odom`). The localizer already matches every scan to the map, so the mapper doesn't run its own scan match. It only checks the pose.
- **A scan is used only if all of these hold** (`scan_trust_check.cpp`):
    - **It matches the map well:** at least 85% of its points are within 10 cm of a wall. At the right pose about 90% are, and at a wrong one 50 to 80%.
    - **The pose hasn't jumped in the last 2 s:** a jump is a localizer correction of more than 10 cm or 5° beyond what odometry predicts. After a jump, or a poor match, the pose was wrong and may still be, so we wait 2 s.
    - **The robot turns slower than 30°/s:** in a fast turn, a small timing error moves the far points a lot.
- The very first scan is rejected: there's nothing to compare its pose with yet.
- At most one scan every 0.5 s gets used.
- **Planned, not in the code:**
    - Skip scans while the robot is tilted.
    - **New rooms:** past a doorway, most points land in unexplored space, so "85% near a wall" fails even at the right pose. A new map needs another test there, e.g. accept the starting position and draw the first scan when there's nothing to match yet.

**Step 3 - Update the cells by counting beams.** Where a beam ends, there's something. Where it passes through, there's nothing.

- Each scan adds 1 to the evidence of cells where beams end, and takes 1 from cells they pass through.
- A cell becomes occupied at 3, and free at 0 (if it was seen through).
- Points beyond 5 m aren't drawn, because a small heading error moves them by more than a cell. Their beams still mark the first 5 m as open floor, but never remove a wall.

How long a change takes depends on where the cell starts:

| Cell in the loaded map | Evidence at start | Changes to | After    |
| ---------------------- | ----------------- | ---------- | -------- |
| Free                   | −4                | occupied   | 7 scans  |
| Unknown                | 0                 | occupied   | 3 scans  |
| Unknown                | 0                 | free       | 1 scan   |
| Occupied               | 10                | free       | 10 scans |

At 2 scans a second, a new box on free floor shows up after 3.5 s, and a removed wall disappears after 5 s. A person walking by leaves no trace.

**Step 4 - Keep walls in place.** If a point is within 10 cm of a known wall, it strengthens that wall instead of drawing a second one beside it. Otherwise small pose errors would make walls thicker every pass.

**Step 5 - Publish and save.**

- Publish `/map` at most every 5 s, and only if something changed.
- Save `apt_433_latest` once the robot has stood still for 2 s, at most every 30 s, and when the node stops. The map we started from is kept as `apt_433_latest_backup`.

On the drives of Dec 21 and 22, the map learned from Dec 21 put 88% of the Dec 22 points within 10 cm of a wall, against 80% with `apt_433` (from `docs/mapping.md`).

---

## Architecture: Where Loop Closure Would Go

Today the mapper only updates a map that is already right. To build a new map, or fix one that isn't finished, it needs loop closure. The plan:

| Mapper (replaces the map server)                 | Global localizer                         |
| ------------------------------------------------ | ---------------------------------------- |
| Builds and updates the map                       | Fits each scan to `/map`                 |
| Matches new scans to old snapshots (loop closure) | Publishes the correction `map → odom`   |
| Pose graph optimization over the snapshots       |                                          |
| Redraws the map from the corrected snapshots     |                                          |

Loop closure could also help when updating a map, in case the map isn't finished.

---

## Risks

- **A wrong pose can damage the map.** That's why Step 2 exists. The checks haven't failed so far: with the localizer started 90° or 180° off on purpose, 12 times, no scan at a wrong pose changed the map.
- **Small errors add up without loop closure.** Updating only nudges a map that's already right. A new map, or a big change, will drift.

---

## Next

1. Update an existing map (done, Steps 1–5).
2. Create a new map.
3. Loop closure.
