# VDDGI 09 — directional field test (GP03)

Use a static, RT-covered area of free space. The box is sampled on a 9 × 5 × 9
grid, inclusive. GP03 temporarily replaces the probe source with one direct
sun bounce on diffuse white (0.75). Black misses exclude the sky. Switching
in or out clears probe history. The diagnostic reads the probe field directly,
before Final Gather, exposure and tone mapping.

Cordon entrance, clear weather, frozen at 18:00, linear renderer, contrast
profile, sun boost 3.3125, DDGI budget 1024, guiding 3, dark stability 1,
adaptive rays 0, virtual 2. Freeze the camera (j3n2 or gi08sun).

```text
r_gi_balance 1
r_gi_stages 0
r_gather_sh 0
r_gather_atest 0
r_ddgi_lights 0
r_gi_patch_min -171.125,-19.375,-138.375
r_gi_patch_max -169.125,-18.375,-136.375
r_gi_debug 6
r_gi_patch 3
```

Allow 8 seconds to settle. Run `r_gi_reference 1024`, wait for VK Ref saved,
then reset `r_gi_patch 0`, `r_gi_debug 0` and restore the profile.
Run `python _tools/vddgi_direction.py <capture.bin>` with numpy.

The little-endian header holds GP03, width, height and samples per stream
(u32), then the box corners (6 floats). The float32 payload axes are
Z,Y,X,face (+X,-X,+Y,-Y,+Z,-Z),stream,record,lane (9,5,9,6,8,5,4).
Records hold point/spacing, nearest lattice probe after relocation/validity,
four averaged linear luminances, then even and odd RT sums (probe, point,
reserved, count). Streams share field values and use separate RT seeds.

Compare the atlas only at stable resident probe positions (weighted by grid
occurrences). Fixed sampling removes both position offsets and normal wrap.
Receiver sampling uses normal, wrap and camera biases on a virtual surface.
No-view removes just the camera offset. All three include cascade transitions.
The direction proxy is the vector of opposite face differences. Exclude weak
reference vectors and zero predictions from angles and report coverage.
Energy is the six-response sum ratio, contrast is the ratio of summed vector
lengths normalized by response sums. Neither measures total scene flux.

## History

With dark stability and adaptive rays or guiding enabled, the previous
filtered relative ray error provides a lower bound for uncertainty when tile
luminance falls. Undo its base ray count normalization before use. This
addresses batches that miss a narrow emitter entirely. The current batch
alone reports zero variance in that case. A new, moved or dirty probe ignores
the prior. No additional ray or history texture is required.

A frame-to-frame change above 25% of the larger RGB sum for either sun or
sky suspends this extra term for three seconds of wall time. This is a
heuristic for the budgeted update cadence. Slow weather drift, moving local
emitters and direction-only changes need separate validation. The original
dark stability option remains disabled by default.

For the step response, set r_sun_boost 0 without clearing the atlas, begin
the next capture after 100 ms, then repeat. Compare interval averages with
the same camera just before the change. For a black control, toggle
r_gi_patch off and back to 3 while the sun remains off, warm up and recapture.

## GP04 — receiver-space first bounce

Use the GP03 lighting setup with the white first-bounce split, Gather SH
disabled, r_gather_scale 2 and the following substitutions:

```text
r_gi_debug 3
r_gi_patch_min -172.04,-20.08,-138.82
r_gi_patch_max -168.18,-19.92,-136.04
r_gi_patch 4
```

After settling at a fixed camera, capture with r_gi_reference 1024. Set
r_sun_boost 0, let the caches settle again, and repeat without moving.
Restore the original sun boost, patch and debug settings. Run
`python _tools/vddgi_surface.py on.bin off.bin` for Cordon entrance.
The front-wall halves use world X. They do not identify the light source.

GP04 uses GP02's layout. The receiver is a deterministic stratified depth
texel per Gather cell. The three Gather channels now hold interval means
of bilinear, depth-16 (production L0) and depth-64 luminance sampled from
resolved history. The fourth holds direct sun. Both RT sums refer to the
same receiver, respectively all first-bounce sunlight and its subset from
the selected floor box. Only compare the all-sun sum with the difference
of the two receiver captures. The difference is signed and includes
temporal noise and any nonlinear interactions with sky lighting.

The measurement is upstream of material composition and tone mapping. It
checks spatial distribution across real surfaces. It does not recover an
angular distribution at a single point, nor measure final screen brightness.

## GP04 — noise and detail comparison

Deploy the Gather SPIR-V and executable together. GatherPush.params.x holds
two 12-bit R2 phase coordinates packed as one exactly representable positive
integer or zero. The per-pixel blue noise and ray count remain separate.
Both cosine and area proposals use the two rotations. This also avoids loss
of sub-frame precision from multiplying a large float frame number.

To estimate reference variability, capture GP04 at 1024 spp, then compile a
second offline reference variant in the shader directory:

```text
glslc --target-env=vulkan1.3 -fshader-stage=compute -DGI_REFERENCE -DGI_RECEIVER_SEED=173 -O gather.comp.glsl -o alternate.spv
```

Use that binary temporarily as gather_reference.comp.spv in the test build.
Only the RT sequence changes. The selected depth texels stay fixed. Recapture
sun-on and sun-off for each configuration. Restore the standard reference
shader afterwards. Hold time, camera, materials and weather fixed.

```text
python _tools/vddgi_detail.py first.bin second.bin --pair base.bin baseOff.bin --pair candidate.bin candidateOff.bin
```

Use two separately seeded sun-on captures as first and second. Results
are restricted to the same matched receivers across all runs. RT split
compares the two noisy references. Pixel and block L1 compare each signed
sun-on minus sun-off field against the mean reference. Block L1 sums each
16 x 16 region before taking absolute differences, including partial edge
blocks. The split error cannot simply be subtracted from either L1 metric.

## Camera continuity and the sill route

Run `python _tools/vddgi_floor_motion.py --write-route <savedgames>` once.
Use the Cordon entrance save, the daylight settings above, r_gi_debug 0,
r_gi_patch 0, r_gather_sh 0 and r_gather_scale 2 at 2544 x 1352.
These GSQ1 runs measure total resolved Gather before exposure. GP04's
isolated white receiver comparison is a different measurement.

1. Start `demo_play gi09sill,160`, wait for stable lighting, capture
   `r_gi_sequence 1` and wait for VK Sequence saved.
2. Issue `demo_play gi09through,160` and `r_gi_sequence 1` together.
   The demo handover may briefly return to the player. Verify a detected
   position jump before using the capture as a cut test.
3. Capture another sequence during continuous travel without restarting
   the demo. Optionally repeat the handover and capture with sun boost 0.
4. Pass the resulting files to `python _tools/vddgi_floor_motion.py <files...>`.

Only the calibrated camera pose and grid are supported. The 336 world
points cover part of the floor. The tool interpolates four sequence taps,
rejecting off-screen or depth-inconsistent observations. Variation is the
mean temporal standard deviation across complete tracks divided by mean
luminance. It includes view-dependent sampling changes. For a cut over
10 metres the first valid frame must have zero temporal weight and the
resolved mean must match the current spatial estimate. Inspect the next
frame too, as Gather receives motion vectors one frame late.

## Reproducibility and cache warm-up

RTWorld binds WorldGPU's existing per-entry material index buffer at binding
7 in rt_gather. Its material table starts with the same dense slot order.
Only bindless groups set bit 3. Other groups retain their per-group material
and use a valid dummy descriptor when bindless rendering is disabled.
Deploy rt_gather.comp.spv together with the executable. Check the log for
"per-entry material slots" and "render-geometry tables". On the tested
Cordon build 464 bindless materials occupy 48 shared groups, alongside 21
regular groups. The RT material total including trees should match a launch
with r_world_bindless 0 set before loading.

Use the gi09sill route above with r_sky_sh_debug 1 before changing weather.
Restore the debug option after testing. Sequence mode logs the submitted
lighting inputs at the start and every 32 renderer frames. The optional
IBL mirror is the last completed projection. L0 is unavailable when mirror=0.
Use separate launches of the same save, preset and fixed time.

* entry.bin — r_gi_sequence 1 requested with demo_play gi09sill,160 and
  the change from frozen 11:00 to 18:00. The analysis starts at the first
  valid floor frame, after any demo handover.
* steady.bin — another capture four seconds after entry completes.
* cold.bin — briefly switch r_gi_debug to 8, then switch back to 0 and
  request a sequence immediately. The white-material transition clears
  DDGI, WRC and Gather history. This tests a reset in a resident level.
* warm.bin — capture again four seconds after cold completes.
* run.log — corresponding engine log including the VK GI Input lines.

Run `python _tools/vddgi_warmup.py A B C` on directories containing those
files. Compare the spatial and resolved Y means separately. The reported
settling time is the start of the first eight-frame block after the last
outlier, with at least two blocks required within 3% of the later average.
A result of zero means the first block already passed. It says nothing
about individual frames or full-level residency.

## GP05 - first bounce on scene materials

Use the GP04 setup with r_gi_debug 3 and r_gi_patch 5 in both captures.
GP05 leaves scene albedo active at the bounce. Use linear color and GI
balance mode 1. Check VK GI Input for the same sky, sun direction and
weather blend in both runs. Repeat the pair with an independent reference
seed as described above. Use GP04 separately for the white control.

```text
python _tools/vddgi_distribution.py --pair A/on.bin A/off.bin --pair B/on.bin B/off.bin --repeatability
```

The first table averages runs on common receivers. Surface cells are
20 cm squares in world coordinates with at least 24 samples each. Each
cell has equal weight. Shift is the in-plane distance between luminance
centroids. L1 is the sum of absolute cell errors divided by the summed
reference. The floor box share is an RT estimate only. The second table
uses run one as the denominator and separates the two Gather inputs from
their signed difference. A weak difference can have a large relative
error even if each input is stable. This does not measure total scene
brightness or isolate the cause of temporal drift.

## GP06 - single-capture WRC first-bounce sun

Use the GP05 setup with r_gi_debug 3, r_gi_patch 6, r_gi_stages 0 and
r_gather_sh 0. Keep sunlight on. On entering/leaving the split, WRC
clears the old diagnostic plane and Gather resets history. Lock the
camera before switching. Allow the cache to settle, then request
r_gi_reference 1024. Repeat with an independent receiver seed. Restore
r_gi_patch 0 and r_gi_debug 0 afterwards.

```text
python _tools/vddgi_distribution.py --solar A/hall.bin B/hall.bin --repeatability
```

The largest-error table identifies a 20 cm cell by its lower world
coordinates along the listed axes. Its share uses absolute errors
summed over that zone. Coordinates and zone masks use the first input
as their anchor, so keep the input order fixed when comparing kernels.

The file uses the GP05 layout with GP06 magic. A single file contains
both the RT estimate and the isolated Gather measurement. The plane
stores albedo times shadowed direct sun before sky, local lights and
recursive light are added. It shares cell radiance limiting and EMA
weights with full shading. Gather reads the plane with normal hit
weights, excluding leaf transmission and the extra window RMS term.
The resulting signal is resolved separately. Nonlinear filtering of
this component is not equivalent to subtracting two resolved scenes.

For a negative control, set r_sun_boost 0 and allow time for history
to decay. The RT sum should be zero. Report the absolute residual
instead of a relative error. Never mix this control into lit averages.
Compare early and settled intervals only on matching world points.
One capture averages multiple frames and cannot time individual updates.

## Comparing a contact peak across GP06 variants

Use the Cordon entrance save, j3n2 camera, 18:00 frozen clear weather,
sun boost 3.3125, scale 2 and the GP06 floor box. Record three 1024 spp
intervals per launch after warmup. Keep sky inputs and camera fixed.
The default target is the 20 cm floor square starting at world XZ
(-168.2, -137.4), selected from a prior GP06 baseline. Do not move it
to follow a different peak in each build.

```text
python _tools/vddgi_peak.py --group base A/full.bin A/steady.bin A/full2.bin --group test B/full.bin B/steady.bin B/full2.bin
```

Use --cell X Z for another grid-aligned lower corner. Samples is the
number of common receivers in that cell. Range is the min/max ratio
over individual captures, not a confidence interval. Each group is
averaged before computing surface L1. All groups use the first file's
geometry and one shared mean RT reference. Keep group sizes and seeds
balanced for the primary comparison. Verify VK GI Input separately.

To isolate filters at a stationary camera, compare the full resolve
(radius 2, temporal 0.92, ffreject 2) against temporal 0, then radius 0
as well, then ffreject 0 too. Radius zero alone still clips fireflies.
Restore the three settings after the test. These are separate sampling
intervals. They cannot measure an exact per-frame loss to history.
For the WRC control use separate launches with r_wrc_cell 0.125 or
0.0625 and r_wrc_lod 0.02. This changes the base spacing, not every
cell in the world. Always check both peak and whole-floor energy.

In balanced mode, Gather can use the existing half-size WRC key for a
level-zero hit within four base cells when the two normals are roughly
perpendicular. This does not stack with aperture refinement.

At a contact, geometry rejects one side of the Resolve kernel. The
surviving taps then sit off-centre and their mean is biased away from
the peak. Resolve fits a plane through the same weighted taps and takes
it at the centre, clamped to the taps' range. A symmetric kernel gives
exactly the mean. SH keeps the plain weighted mean. The earlier crease
narrowing reached the same accuracy by collapsing the kernel onto the
centre sample. On the gi09 door route that produced 13 frame steps
above 3% per run on the contact strip. The plane fit gives none, like
the build before e72001c. GP06 cell/RT is 81% over four launches,
against 80% for the narrowing and 70% without either. Single launches
range from 76% to 86%, so compare pooled groups only. GPU time and the
r_gi_sequence 2 delays are unchanged within run-to-run noise.

## Near-field sun on short Gather rays

After the plane fit, the remaining GP06 loss sits in a narrow sunlit
strip about 20 cm wide that runs along the end wall in Z. One WRC cell
averages direct sun over 12.5-25 cm, so a receiver a few centimetres
away sees the strip spread over the whole cell. Floor energy is still
conserved (98-100%), the peak is just smeared out. The receiver upsample
is not the cause: its three kernels agree at the contact. The Resolve
stages are not the cause either: with spatial, temporal and firefly
clip each turned off, cell/RT stays between 77% and 83%.

`r_gather_near_sun` (metres, default 0.5, 0 = off) handles this. A
Gather ray shorter than this distance subtracts the cell's own reflected
sun and adds the sun at its own hit point. It uses the cell's stored
albedo and one shadow ray, which is only cast when the hit faces the
sun. The cell keeps its sky and bounce terms. The cell's reflected sun
is stored in the per-cell plane that GP06 already uses (4 B per cell),
with the same clamp and EMA as the cell's total radiance. In normal
play that plane is now allocated whenever the option is on.

Measured over four launches (two of them with the seeded reference):

| | off | on |
|---|---:|---:|
| GP06 cell/RT | 74.2% (66-84%) | 90.1% (84-97%) |
| floor/RT | 98.0% | 101.4% |
| floor L1 | 15.9% | 9.2% |
| peak shift | 8.8 cm | 5.3 cm |
| contact 0-10 cm | 94% | 102% |
| door steps above 3% | 0 | 0 (three runs) |
| Gather/Trace | 1.93 ms | 1.99 ms |

The r_gi_sequence 2 delays: room on90 drops from 10 to 7 frames and
hall from 8 to 7, entry and every off95 are unchanged. After the sun
switch the scene settles to 90% in 12 frames instead of 19, because
short rays now see the new sun at once instead of waiting for the cell
EMA. Directional mode (`r_gather_sh 1`) runs the door route without
validation errors at the same added cost. SH was not compared visually.

## Door motion and GPU timings

Compare production GSQ1 runs with identical renderer inputs. Include
the matching gather_sequence shader for each build. Use the same frozen
Cordon scene, disable r_wrc_stats, r_profiler, r_gi_patch and r_gi_debug.
Set r_sky_sh_debug 1 before the weather change for input stamps.

* static.bin: mode 1 after six seconds at gi09sill.
* cut.bin: switch to gi09through and request a sequence together.
* move.bin and travel.bin: two further mode 1 captures on that route.
* run.log: after recording, keep moving for three seconds, then set
  r_profiler 2 for 27 seconds and finally r_profiler 0. No sequences or
  vk_perf marks during this interval. Use the client console for stamps.

Run `python _tools/vddgi_door.py old new new2 old2`. Each launch gets
its own folder. Use the same executable, settings and route. The first
profiler dump is partial and skipped. Weight GPU window averages by
frame count. Zone entries are last-frame samples, not window means.
Nested timings overlap. Never sum Gather with its Trace and Resolve.

The central floor tracks cover the whole passage. For the corner use
the visible strip of the GP06 peak cell between camera Z -139.40 and
-138.40. Require four depth-compatible taps and common points in all
runs. Report total resolved Gather before exposure. GSQ1 cannot
separate the solar component or reconstruct a full-resolution pixel.
Moving variation is the mean per-point standard deviation divided by
mean luminance. Step statistics use absolute changes in the region
mean over consecutive visible frames divided by that run's visible
mean. Never bridge a recording boundary or a gap in visibility.
