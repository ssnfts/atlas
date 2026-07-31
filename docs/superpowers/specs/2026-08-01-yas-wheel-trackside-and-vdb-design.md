# Yas wheel, trackside, elevation, overview and VDB handoff design

**Status:** approved for implementation from the user's direct request on
2026-08-01.

## Outcome

Raise the Yas scene from bare circuit massing to a credible 2021 race-event
environment: era-correct generic open-wheel tyres/rims, safety furniture and
track-limit infrastructure, visible but physically restrained grade, a
full-lap top-down camera that can hold beneath end credits, and an explicit
VDB interface for Claude's Houdini smoke cache.

## Non-negotiable boundaries

- Generic 2021-style single-seaters only. No team livery, sponsor, tyre-maker
  markings, F1 marks, badge, or copyrighted vehicle model.
- Use only existing CC0 PBR sets or host-verified procedural V-Ray graphs.
  Google imagery, Street View and Google 3D data remain prohibited.
- Do not touch `Houdina/`, `.agents/`, or
  `docs/hyper-real-brief-plan.md`; Claude owns Houdini.
- No renders or viewport captures. Verification is geometry, host read-back,
  material rejection maps, camera transforms, saved scene checkpoints and
  tests.
- Never invent a `VRayVolumeGrid` property name. The VDB handoff creates an
  anchor and JSON contract only; Claude discovers the live V-Ray parameters
  before loading the sequence.
- Every live mutation checkpoints the `.max` scene using verified
  `MaxBridge.save_scene`.

## Research decisions

The 2021 FIA technical regulations make the existing 2022 18-inch-like wheel
proxy historically wrong for the requested 26 December 2021 scene. Article
12.4 specifies complete-wheel widths of 370--385 mm front and 455--470 mm rear,
a dry tyre maximum diameter of 670 mm, 348.0/429.3 mm tyre mounting widths, and
a 358 mm outer rim lip. The replacement generic specification uses 380 mm
front, 465 mm rear, 670 mm dry outside diameter and a 358 mm rim lip. It is a
dimensionally constrained generic wheel, not a copy of a manufacturer product.

Yas's 2021 configuration has 16 turns over 5.28 km. Current code deliberately
levels the circuit at 5.27 m because raw Copernicus GLO-30 samples ranged from
2.5 to 16.0 m along a built site and generated a false 38.9% grade. A published
reference lists a 10.7 m elevation range, so the all-flat result is not an
adequate presentation model. The revised profile is necessarily **inferred**:
it takes a heavily smoothed cyclic terrain trend, rescales only its relative
range to 10.7 m, records that source in metadata, and rejects any segment above
3.0% grade. It must not be described as a survey.

FIA circuit documentation identifies markings, kerbs/verges, tyre barriers,
safety barriers, debris fences, marshal/fire posts, start lights and signage
as distinct circuit infrastructure. The 2021 Yas event notes specifically
mention track-limit areas, fire-extinguisher boards, exit/egress panels,
recovery openings and grid light panels. This supports the following bounded
asset pass without fabricating team branding or an unverified crowd.

## What is already in the scene

| Existing | Preserve |
| --- | --- |
| 5.28 km OSM circuit, pit lane, red/white kerbs, edge lines and grid boxes | yes |
| six supported grandstand/stadium materials | yes |
| anti-tiling CC0 track asphalt and ordinary building materials | yes |
| 20 animated generic open-wheel body/tyre/rim sets and the crash flows | yes |
| 14 sequencer-facing cameras named `Shot_01`--`Shot_14` | yes |

## Add now: ordered asset list

| Priority | Asset | Construction and texture rule |
| --- | --- | --- |
| 1 | 2021 generic slick tyre | 670 mm smooth crowned slick, correct 380/465 mm complete widths, bead/sidewall rings and a subtle procedural rubber sheen; no maker lettering or grooves on a dry slick. |
| 2 | 2021 generic rim and brake assembly | 358 mm dark magnesium rim lip, single central fastener, recessed hub, simplified spoke/vent geometry and separate carbon brake-disc meshes. Dark, rough metal prevents the old sand-reflecting pale discs. |
| 3 | Energy-absorbing trackside protection | concrete barrier segments, stacked black tyre walls at selected high-risk corner exteriors, and debris-fence frames. Concrete uses the existing CC0 anti-tiling facade graph; rubber remains procedural/world-space. |
| 4 | Track-limit and marshal cues | retain existing kerbs/white lines/grid; add neutral braking/turn-marker boards, white/red extinguisher boards, orange recovery/egress panels and grid-start light assembly. No commercial logos or fictional team signs. |
| 5 | Pit protection | low pit-wall segments and matching fence along the grid/pit side, with a deliberately open gate zone at the documented grid access positions. |
| Deferred | people, event branding, licensed vehicles, exact billboard content and real sponsor signage | no commercial-safe or authoritative source is in scope. |

## Geometry and material architecture

### Wheels

`server/cars.py` gains a `F1_2021`-sized generic wheel spec and produces four
separate material objects per car: body, tyres, rims and brakes. The tyre and
rim meshes remain consolidated by material to preserve node count and animation
stability. The 2021 wheel geometry changes are verified by diameter, front/rear
width, rim lip diameter, positive closed volume for tyres, and equal four-wheel
layout. `demo_yas_animate.py` must key the new brake objects with their parent
cars so they never remain at the origin.

Tyre rubber is a multi-scale, world-space `Noise`/triplanar graph with a narrow
gloss response and no image tiling. Rims are a darker, rougher metal preset;
brakes receive a separate carbon/iron material. All V-Ray properties continue
through the rejection-reporting bridge.

### Trackside furniture

`server/trackside.py` owns pure placement and mesh creation. It receives a
closed `roadway.Path`, derives the outboard side from signed turn curvature, and
returns named meshes grouped by material. It must place no object closer than
the track half-width plus its defined safety setback. The bounded design uses
six data-declared zones (north hairpin, south marina, hotel sequence, crash
zone, grid/pit, final corner), rather than guessing a full certified safety plan
from public imagery.

`demo_yas_trackside.py` is the sole live updater: it deletes only the known
`atlas_yas_trackside_` prefix, builds the grouped meshes, applies materials,
checks host rejections and saves a named checkpoint. It does not rebuild OSM
buildings, cameras, cars, tyFlow objects or Claude's Houdini files.

### Elevation

`server/elevation.py` exposes a cyclic `ElevationProfile` with
`height_at_distance(distance_m)` and `slope_at_distance(distance_m)`. Its
`from_samples(...)` constructor robustly smooths DEM samples along arc length,
rescales the relative range to a declared reference range, validates cyclic
closure and caps maximum grade at 3.0%. Its metadata records
`source="inferred_smoothed_dem_scaled_to_reference_range"` and
`reference_relief_m=10.7`.

The scene update consumes one profile for track ribbon, pit surface, kerbs,
edge lines, grid, trackside furniture, car key Z positions and camera targets.
It leaves the broad terrain context flat rather than falsely claiming a
surveyed island surface; narrow run-off/trackside safety assets follow the
profile so nothing visibly floats at shot scale.

### Top-down overview / credits shot

`Shot_15` is intentionally outside the 14-cut broadcast edit because it shows
the entire lap simultaneously. Its camera is fit to the path bounding box at a
safe altitude, keyed from frame 0 through the existing lap end, and ascends into
a 10-second 240-frame end-credit hold. It does not alter the user's sequencer
order for `Shot_01`--`Shot_14`. The camera target remains the circuit centroid,
not the lead car, so all race motion stays visible.

### Houdini VDB contract

Max receives a named `Atlas_Crash_VDB_Anchor` at the shared crash position and
a JSON handoff at `out/vdb/yas_crash_smoke.handoff.json`.

```json
{
  "sequence": "out/vdb/yas_crash_smoke.$F4.vdb",
  "space": "local_to_Atlas_Crash_VDB_Anchor",
  "anchor": "Atlas_Crash_VDB_Anchor",
  "contact_frame": 1388,
  "fps": 24,
  "contact_xy_m": [476.920, 278.372],
  "z_rule": "site_z + elevation_profile.height_at_distance(3650.0)"
}
```

The actual document contains the computed numeric coordinates, profile-aware
Z, timeline range and filename-frame contract. Claude emits smoke in anchor-
local space. If the VDB is exported in world space instead, the JSON must be
changed to `space="world"` and the VolumeGrid must **not** also be offset.
This makes double transforms a loud contract violation rather than a plausible
smoke plume in the wrong location.

## Verification gates

- New pure geometry tests fail first, then prove 2021 wheel constraints,
  positive tyre volume, brake/rim object counts, safety-setback placement and
  elevation closure/grade limits.
- Live graph construction returns `rejected={}` for rubber, rim, brake and
  barrier materials.
- Live scene counts confirm all 20 cars have body/tyre/rim/brake assemblies,
  protected objects persist, and the required trackside groups exist.
- Every car/brake/tyre/rim has matching transforms at crash contact and settle
  frames; cameras stay above the profile at every key.
- `Shot_15` covers the path bounds at all keys and has the 240-frame credits
  hold after the lap.
- The VDB anchor position equals the crash contact position used by tyFlow and
  crash cameras; the handoff JSON contains no guessed VolumeGrid parameters.
- A final code review checks the diff, tests, live evidence, VDB contract and
  interaction risks before handing Max work to Claude.

## Sources consulted

- FIA 2021 Formula 1 Technical Regulations, Article 12.4 (wheel geometry).
- Yas Marina Circuit's 2021 track reveal (5.28 km, 16 turns, North Hairpin,
  Marsa Corner and Hotel sequence changes).
- FIA Circuit Drawing Standard and 2021 Yas event notes (safety furniture,
  markings, track limits, extinguishers and egress/recovery panels).
- Published elevation references are treated as a target range only, not a
  geodetic survey; the scene metadata must retain that limitation.
