# Yas wheel, trackside, elevation and VDB handoff implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> `superpowers:subagent-driven-development` (recommended) or
> `superpowers:executing-plans` to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Yas race scene materially richer and physically less flat,
with 2021-constrained generic wheels, trackside safety furniture, a full-lap
overview/credits camera, and a deterministic Max-to-Houdini VDB handoff.

**Architecture:** Pure geometry/profile/handoff modules are tested offline,
then a narrow live-Max updater replaces only named generated objects. The
updater rebuilds cars, grade-following track furniture and `Shot_15`, validates
the V-Ray material graph rejection maps and transforms, writes a VDB anchor plus
JSON contract, and saves each milestone.

**Tech Stack:** Python 3.13, pytest, 3ds Max 2027, V-Ray 7, Atlas socket bridge,
existing CC0 Poly Haven maps, OSM raceway centreline and Copernicus GLO-30 trend.

## Global Constraints

- Do not modify `Houdina/`, `.agents/`, or `docs/hyper-real-brief-plan.md`.
- Generic 2021-style wheels only: no F1/team/tyre-maker branding, logos,
  liveries, paid asset imports or Google imagery/data.
- Do not render or viewport-capture. Use tests, host read-back, material
  rejections, counts, transforms and checked scene saves.
- Do not pass raw GLO-30 samples directly to the track. Mark the 10.7 m
  reference-range profile as inferred and reject grade above 3.0%.
- Do not guess `VRayVolumeGrid` parameter names. The contract must contain only
  a locator, sequence semantics, frame rate and coordinate-space rules.
- Every live scene mutation calls `MaxBridge.save_scene` to an explicit path.
- The existing `Shot_01`--`Shot_14` edit remains untouched for manual
  sequencer work. `Shot_15` is a separate full-lap/credits camera.

---

## Task 1: Add 2021-constrained generic wheel geometry and materials

**Files:**
- Create: `tests/test_cars.py`
- Modify: `server/cars.py`
- Modify: `server/materials.py`
- Modify: `demo_yas_animate.py`

**Interfaces:**
- Produces `cars.F1_2021: CarSpec` with `tyre_diameter=0.670`,
  `tyre_width_front=0.380`, `tyre_width_rear=0.465`,
  `rim_diameter=0.358`.
- Changes `cars.wheel_meshes(name, spec, z, segments)` to return
  `(tyres: Mesh, rims: Mesh, brakes: Mesh)`.
- Adds `materials.PRESETS["brake_disc"]` for the fourth car mesh class.

- [ ] **Step 1: Write failing 2021 wheel tests**

  ```python
  def test_2021_wheel_spec_matches_fia_dimension_limits():
      spec = cars.F1_2021
      assert spec.tyre_diameter == pytest.approx(0.670)
      assert spec.tyre_width_front == pytest.approx(0.380)
      assert spec.tyre_width_rear == pytest.approx(0.465)
      assert spec.rim_diameter == pytest.approx(0.358)

  def test_wheel_meshes_have_separate_brakes_and_positive_tyre_volume():
      tyres, rims, brakes = cars.wheel_meshes("probe", cars.F1_2021)
      assert tyres.name == "probe_tyres"
      assert rims.name == "probe_rims"
      assert brakes.name == "probe_brakes"
      assert signed_volume(tyres.verts, tyres.faces) > 0
      assert len(brakes.verts) > 0
  ```

- [ ] **Step 2: Run the tests and observe the missing `F1_2021`/third-mesh failure**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_cars.py -q -p no:cacheprovider --basetemp out\pytest-wheels-red
  ```

- [ ] **Step 3: Implement the minimum valid geometry**

  ```python
  F1_2021 = CarSpec(
      tyre_diameter=0.670, tyre_width_front=0.380,
      tyre_width_rear=0.465, rim_diameter=0.358,
  )

  def wheel_meshes(...):
      # tyre profile, annular rim/hub, and separate ventilated brake discs
      return tyres, rims, brakes
  ```

  Build slick sidewall/bead detail without tread grooves or tyre-maker text;
  add a dark annular rim, centre fastener, simplified vent/spoke geometry and
  an independently materialled brake disc. Update every car-animation suffix
  to include `"_brakes"`, and assign `brake_disc` to those nodes.

- [ ] **Step 4: Run focused green verification**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_cars.py -q -p no:cacheprovider --basetemp out\pytest-wheels-green
  ```

## Task 2: Build a validated inferred cyclic elevation profile

**Files:**
- Create: `server/elevation.py`
- Create: `tests/test_elevation.py`
- Modify: `server/roadway.py`

**Interfaces:**
- Produces `ElevationProfile.from_samples(spine, raw_z, *, reference_relief_m,
  smoothing_m, max_grade)`.
- `ElevationProfile.height_at_distance(distance_m) -> float` and
  `slope_at_distance(distance_m) -> float` use cyclic arc length.
- `roadway.ribbon_mesh(..., elevation: ElevationProfile | None = None)` samples
  profile height for every cross-section instead of calling `ground`.

- [ ] **Step 1: Write failing profile tests**

  ```python
  def test_profile_is_cyclic_scales_to_reference_range_and_caps_grade():
      spine = [(0, 0), (500, 0), (1000, 0), (1000, 500), (0, 500)]
      profile = elevation.ElevationProfile.from_samples(
          spine, [0, 8, -7, 6, -4], reference_relief_m=10.7,
          smoothing_m=250, max_grade=0.03,
      )
      assert profile.height_at_distance(0) == pytest.approx(profile.height_at_distance(profile.length_m))
      assert max(profile.relative_heights_m) - min(profile.relative_heights_m) == pytest.approx(10.7)
      assert max(abs(profile.slope_at_distance(s)) for s in profile.distances_m) <= 0.03

  def test_ribbon_uses_one_profile_elevation_on_both_edges():
      mesh = roadway.ribbon_mesh(_path([(0, 0), (100, 0)]), width=12, elevation=profile)
      assert mesh.verts[0][2] == pytest.approx(mesh.verts[len(mesh.verts) // 2][2])
  ```

- [ ] **Step 2: Run the profile tests and observe the missing module/argument failure**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_elevation.py -q -p no:cacheprovider --basetemp out\pytest-elevation-red
  ```

- [ ] **Step 3: Implement a robust profile and explicit ribbon integration**

  ```python
  @dataclass(frozen=True)
  class ElevationProfile:
      spine: tuple[tuple[float, float], ...]
      distances_m: tuple[float, ...]
      relative_heights_m: tuple[float, ...]
      reference_relief_m: float
      source: str = "inferred_smoothed_dem_scaled_to_reference_range"
  ```

  Smooth in cyclic arc-length space; subtract the profile mean, scale the
  retained relative range to 10.7 m, iteratively smooth until the 3% grade cap
  holds, and raise if the source is degenerate. Add an `elevation` argument to
  `ribbon_mesh`; it is mutually exclusive with `ground`, so a caller cannot
  accidentally mix a flat terrain callback with profile height.

- [ ] **Step 4: Run focused profile and roadway tests**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_elevation.py tests\test_roadway.py -q -p no:cacheprovider --basetemp out\pytest-elevation-green
  ```

## Task 3: Generate bounded Yas safety furniture and anti-tile materials

**Files:**
- Create: `server/trackside.py`
- Create: `tests/test_trackside.py`
- Create: `demo_yas_trackside.py`
- Modify: `server/materials.py`
- Modify: `server/texturing.py`

**Interfaces:**
- Produces `trackside.safety_meshes(path, elevation, *, site_z) -> dict[str, Mesh]`.
- Required output keys: `concrete_barriers`, `tyre_barriers`, `debris_fences`,
  `pit_wall`, `marker_boards`, `start_lights`.
- `demo_yas_trackside.py` creates only `atlas_yas_trackside_*` nodes.

- [ ] **Step 1: Write failing placement and material tests**

  ```python
  def test_safety_meshes_keep_every_barrier_beyond_track_setback():
      groups = trackside.safety_meshes(_closed_path(), _flat_profile(), site_z=5.27)
      assert set(groups) == {
          "concrete_barriers", "tyre_barriers", "debris_fences",
          "pit_wall", "marker_boards", "start_lights",
      }
      assert min(trackside.track_clearance_m(groups["concrete_barriers"], _closed_path())) >= 8.0

  def test_rubber_graph_is_world_space_and_has_no_bitmap_inputs():
      graph = texturing.rubber_graph("tyre_rubber", materials.PRESETS["tyre"])
      assert all(node.cls != "VRayBitmap" for node in graph.nodes.values())
      assert any(node.cls == "VRayTriplanarTex" for node in graph.nodes.values())
  ```

- [ ] **Step 2: Run focused red tests**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_trackside.py tests\test_texturing.py -q -p no:cacheprovider --basetemp out\pytest-trackside-red
  ```

- [ ] **Step 3: Implement pure furniture and materials**

  Build only data-declared North Hairpin, South Marina, Hotel, crash, grid/pit
  and final-corner zones. Derive each outside normal from signed turn direction,
  then build grouped low concrete blocks, stacked black tyre walls, steel-frame
  debris fences, a low pit wall with gaps, neutral braking/turn boards,
  red/white fire boards, orange recovery panels and a generic grid light frame.
  Apply dual-source CC0 concrete to barrier meshes through
  `anti_tiling_scanned_graph`; use a new procedural triplanar rubber graph for
  tyres/tyre walls; retain a dark rough metal/brake preset for rim/brake meshes.

- [ ] **Step 4: Implement the narrow live updater and prove its boundaries**

  The script must fetch no unlicensed asset, delete only names beginning
  `atlas_yas_trackside_`, reject every non-empty host `rejected` map, ensure
  each required group exists once, and save `out/yas_race_trackside.max`.

- [ ] **Step 5: Run focused green verification**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_trackside.py tests\test_texturing.py -q -p no:cacheprovider --basetemp out\pytest-trackside-green
  ```

## Task 4: Apply elevation, wheel animation, overview camera and VDB contract

**Files:**
- Create: `server/vdb_handoff.py`
- Create: `tests/test_vdb_handoff.py`
- Modify: `demo_yas_animate.py`
- Modify: `server/raceanim.py`
- Modify: `demo_yas_trackside.py`

**Interfaces:**
- `raceanim.overview_camera(spine, site_z, *, margin=1.15) -> (position, target, fov)`.
- `vdb_handoff.build_handoff(spine, profile, *, site_z, fps=24, sequence=...) -> dict`.
- `vdb_handoff.write_handoff(path, handoff) -> Path`.

- [ ] **Step 1: Write failing overview and handoff tests**

  ```python
  def test_overview_camera_contains_the_full_path_and_stays_above_grade():
      position, target, fov = raceanim.overview_camera(_oval(), 5.27)
      assert position[2] > 5.27
      assert 45.0 <= fov <= 70.0
      assert raceanim.overview_contains(_oval(), position, target, fov)

  def test_vdb_handoff_uses_crash_anchor_without_volumegrid_parameters(tmp_path):
      handoff = vdb_handoff.build_handoff(_oval(), _flat_profile(), site_z=5.27)
      assert handoff["sequence"] == "out/vdb/yas_crash_smoke.$F4.vdb"
      assert handoff["space"] == "local_to_Atlas_Crash_VDB_Anchor"
      assert handoff["contact_frame"] > 0
      assert "VRayVolumeGrid" not in repr(handoff)
  ```

- [ ] **Step 2: Run red tests**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_raceanim.py tests\test_vdb_handoff.py -q -p no:cacheprovider --basetemp out\pytest-overview-vdb-red
  ```

- [ ] **Step 3: Implement the minimal overview and contract**

  Fit a top-down `Shot_15` to the circuit bounding box, write keys from frame
  0 to current lap end, then append 240 frames of ascending static-target hold.
  Do not add it to `SHOTS` or alter the 14-cut tiling invariant. Rebuild cars
  with the wheel/brake suffixes and profile Z keys; use profile slope only for
  pitch. Build a point anchor named `Atlas_Crash_VDB_Anchor` at the same
  profile-aware crash contact used by `raceanim.CRASH` and tyFlow, then write
  the local-space handoff JSON with contact frame, FPS and filename frame
  contract. Do not instantiate a VolumeGrid.

- [ ] **Step 4: Apply the scene in ordered checkpoints**

  1. build/profile-checkpoint `out/yas_race_elevation.max`;
  2. rebuild/key wheels and `Shot_15`, checkpoint `out/yas_race_wheels_overview.max`;
  3. create trackside assets/anchor/handoff, checkpoint
     `out/yas_race_vdb_ready.max`.

  At frames 1388, 1472 and 1588, read back body/tyre/rim/brake positions for
  `car_01` and require matching values. Verify all 15 camera target directions,
  the overview coverage predicate, the VDB anchor XY against crash contact, and
  existing tyFlow names.

- [ ] **Step 5: Run focused green tests**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests\test_cars.py tests\test_elevation.py tests\test_trackside.py tests\test_raceanim.py tests\test_vdb_handoff.py -q -p no:cacheprovider --basetemp out\pytest-yas-green
  ```

## Task 5: Code review and safe handoff to Claude

**Files:**
- Create: `docs/reviews/2026-08-01-yas-max-vdb-readiness.md`
- Modify: `docs/superpowers/specs/2026-08-01-yas-wheel-trackside-and-vdb-design.md`

- [ ] **Step 1: Re-run the full test suite**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp out\pytest-yas-full
  ```

- [ ] **Step 2: Review the final diff against the specification**

  Check wheel dimensions, closed geometry winding, no asset/license violations,
  profile metadata/grade/closure, named-only deletion, empty V-Ray rejection
  maps, Shot_15 isolation from the cut list, car-part transform alignment,
  checkpoint evidence, and absence of guessed VolumeGrid properties. Record
  findings as critical, important or minor with file/line evidence.

- [ ] **Step 3: Remediate review findings by severity**

  For a critical/important pure-Python finding, add one reproducing assertion to
  the named test module, run it red, make the smallest patch, then run its
  focused test. For a critical/important live-Max finding, fix the updater and
  run both its focused tests and:

  ```powershell
  .\.venv\Scripts\python.exe demo_yas_trackside.py
  ```

  Do not leave a critical/important finding open. Record a disputed finding
  only when a cited test or host read-back disproves it.

- [ ] **Step 4: Update this plan/spec with actual counts, paths and review result**

- [ ] **Step 5: Stage only owned source, tests and docs; commit and push after verification**
