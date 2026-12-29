# RT preset

For now the game has one ray-traced preset. The player picks **RT** under
general quality and gets the whole VDDGI chain configured the way every GI
measurement was run. Lighter RT tiers come later.

`gamedata/config/rspec_vk_rt.ltx` is EXTREME unchanged, followed by an RT
block. Keep the upper part in step with `rspec_vk_extreme.ltx`.

The RT block holds the settings from the test protocol:

- `r_linear_color 1`. The sun and exposure below are calibrated for it.
  The value is latched per process, so the first pick shows the restart
  notice.
- `r_gi 3` with `r_gi_balance 1`.
- Surface relief in indirect light, `r_gather_sh 1`, since 15 Dec 2026
  ([VDDGI-relief.md](VDDGI-relief.md)). Checks before that ran without it.
- The probe field: virtual cascades, event-driven updates, adaptive density
  near walls and openings, guided rays, lamps in probe rays
  (`r_ddgi_lights 256`).
- The world cache from `vddgi_contrast`: 6.25 cm cells, 2M slots, sky
  through openings.
- No firefly clip in the Gather resolve (`r_gather_ffreject 0`).
- Gather rays start 1 cm nearer the camera (`r_gather_origin 0.01`).
- RTAO and SSIL.
- The light balance from VDDGI-balance.md: `r_sun_boost 3.3125`, `r_expo 2`,
  `r_vol_intensity 1`.
- Ray Reconstruction on DLAA.

These test-only controls are left out:

- fixed exposure (`r_expo_min/max 2`);
- stopped time and forced weather;
- debug views;
- lamps switched off to isolate the sun (`r_ddgi_lights 0`);
- `r_sky_sh_debug`.

Exposure stays automatic. Under a roof it may rise higher than stock
(`r_expo_indoor_max 3`), see "Dark interiors".

The quality setting keeps the RT cvars that cannot be saved (NoSave). On
each start user.ltx runs `_preset RT` and applies the file again.

The menu shows the restart notice after a preset change only when
`r_linear_color` actually changed.

### Leaving the preset

Until 15 Dec 2026 picking another preset after RT kept `r_linear_color 1`,
`r_sun_boost 3.3125`, `r_expo 2` and `r_vsm_soft_angle 0.265`, because no other
preset names them and all four are saved. Now every preset first restores the
stock value of every command named in `rspec_vk_rt.ltx` or
`rspec_vk_switch.ltx`, then loads its own file. Checked in the game: RT → High,
RT → Switch and RT → Extreme, and back to RT each time.

Values the player changed by hand among those commands are reset too when a
preset is picked. On start user.ltx still applies them after the preset.

## Check, 14 Dec 2026

The check followed the player's path on `entrance`, with no test settings:

1. A run on Extreme.
2. `_preset RT` and quit.
3. A second start.

On the second start user.ltx carried `_preset RT` and all the values above
were in force; the log read back the cvars to confirm. Exposure stayed
automatic (0.8–2.2).

Twelve viewpoints, at 18:00 and 11:00, at 2544x1352 with DLAA+RR:

- Mean frame brightness went from 11–33 to 18–64 (on 0–255). Nothing was
  clipped.
- GPU time rose from about 14.2 to 15.2 ms. The largest steps were Gather
  (2.24 against 1.66 ms) and the DDGI probes.

One RT frame caught grey dust and leaves blown by the in-game wind. The
next launch was clean.

## Other buildings and levels, 14 Dec 2026

Until now every GI measurement came from one house on `entrance`. This pass
checks the RT preset on four levels: the Cordon village, Bar, Agroprom and
Garbage.

### Method

- `_tools/vddgi_rooms.py` reads the level's collision mesh, keeps points under
  a flat ceiling with walls on most sides, and writes a camera demo for each.
  Many picks on Bar and Garbage still landed outdoors, under eaves or trees.
  Those were kept as outdoor samples.
- Each view used the RT preset with `r_ddgi_lights 0` (the reference has no
  lamps), clear weather, and time stopped at 11:00 and 18:00. Levels were
  reached with `jump_to_level` from `entrance`.
- One `r_gi_reference 1024` capture per view and time, two in the village.
  `_tools/vddgi_frame.py` gives frame energy (VDDGI/PT − 1) and errors over
  40×34 px tiles. Only lit tiles count, and only where the two PT halves agree
  within 10%.
- `static` drops tiles that are off by more than 35%. In these frames those
  tiles were movable props, see below.
- Repeat captures of the same view differ by about 1%.

### Rooms with openings

These are interiors lit by sun or sky through windows and doors. The table
shows energy without movable props, at 11:00 / 18:00.

| Level | Rooms | Range | Typical |
|---|---:|---|---|
| Cordon village (incl. j3n5) | 9 | −4.4…+0.3% | −1…−3% |
| Bar | 5 | −3.9…+0.9% | −1…−3% |
| Agroprom | 13 | −5.1…+3.7% | −2…+1% |
| Garbage | 5 | −5.2…+6.2% | −1…−4% |

Median tile errors in these rooms were 1–4%. Evening was within a few
percent of noon in the same room. Sun patches through windows at 18:00
(Agroprom halls, Garbage barrack) fit the reference too.

The +6% on Garbage is a dark tunnel and the −5% is a lamp-lit room. Both have
only part of the frame above the noise threshold.

### Where it does not match

1. **Sealed rooms and the Bar stairwell.** See "The Bar basement" below. The
   cellar light is lamp light, not a leak. The stairwell excess came from
   the world cache's 12.5 cm cells; see "The stairwell and the cache cell
   size" at the end.
2. **Movable props.** Doors, cabinet doors, pictures, mats and corpses come
   out darker by more than 35% per tile. Gather does not run for them; they
   take the probe fallback (see `probeFallbackCapped` in gather.comp.glsl).
   That is a design limit, not a regression.
3. **Under trees and inside bushes outdoors.** Frames full of leaves were
   7–25% darker than PT. The cause was the resolve's firefly clip, not light
   transport; see "Leaves and bushes" at the end. Without it the leafy
   views are within ±1% of PT.
4. **Very dark rooms.** In the Cordon cellar and dark Garbage rooms, 1024
   samples leave PT too noisy to call (−9…−14% with a scattered sign).

### What this closes

- **08 First bounce:** confirmed. Rooms on four levels, day and evening,
  match PT within a few percent.
- **04 Sun through openings:** confirmed at noon and in low evening sun on
  every level.
- **05 Sky visibility:** confirmed for rooms with openings. Sealed rooms are
  fine once lamps are excluded on both sides. The stairwell is closed by the
  6.25 cm cache cell, see the last section.
- **07 Detail near openings:** no tile in rooms with openings missed by more
  than 35% except movable props. No separate per-opening check was made.

Shots and captures: `D:\DDGI-Claude-1214\shots\rt-ref-*`, `rt-in-*`,
`rt-leak-*`, and contact sheets in `shots\cmp-rt\`.

## The Bar basement, 14 Dec 2026

### Sealed cellar: lamp light, not a leak

In bx01, bx03 and bx09 the PT reference is exactly 0 with lamps off, while
VDDGI gave 1–6·10⁻⁴. The pixel debugger (`r_gi_probe 1`) read 0 from the
probe field and the world cache cell, but a non-zero Gather result. The
excess did not change between 11:00 and 18:00, so it was not daylight.

The source is Gather's screen cache. A ray that lands on a surface visible in
the previous frame takes that pixel's lit colour, and the raster draws the
cellar lamps. `r_ddgi_lights 0` keeps lamps out of the probes but not out of
the screen.

`r_gather_scache` (new, NoSave, default 1) turns the cache off. With 0 the
cellar reads exactly 0, like the reference. Lit rooms (bx02, bx05) moved
within 1%. In play the lamps are on and bouncing their light is correct.
To compare a lamp-lit place against `r_gi_reference`, use
`r_gather_scache 0`.

### Stairwell: the world cache bounce counts long misses as sky

These numbers are for the stairs down from bx07 at 18:00, frame mean ×10⁻⁴,
VDDGI / PT, with `r_gather_scache 0`:

| Setting | bx07 | top | 4 m down | 6 m down | room bx05 |
|---|---|---|---|---|---|
| RT preset | 14.8 / 7.9 | 15.6 / 11.0 | 6.7 / 0.09 | 1.9 / 0.02 | 38.4 / 37.7 |
| `r_wrc_bounce 0` | 7.0 / 7.9 | 10.2 / 11.0 | 0.0 / 0.09 | 0.0 / 0.02 | 34.7 / 37.7 |
| `r_wrc_skyvis_len 8` | 40.6 / 7.9 | 44.9 / 11.0 | 20.2 / 0.09 | 28.3 / 0.02 | 112.4 / 37.8 |
| `r_wrc_skyvis_len 64` | 17.0 / 7.9 | 12.8 / 11.0 | 1.5 / 0.09 | 4.1 / 0.02 | 36.3 / 37.6 |

Switching these off barely moved the stairwell: windows, sky through
openings, `r_ambient_floor`, adaptive or virtual probes. `r_wrc 0` made
everything brighter (bx07 59).
Turning off the cache's own bounce removes the excess. Ray length changes it
sharply. A world cache ray that hits nothing within `r_wrc_skyvis_len`
(24 m) is counted as sky. Down a stairwell into long basement corridors that
is wrong, and the error grows with each bounce.

That section's numbers were taken before the ray-reach fix below.

## Rays that run out of reach, 14 Dec 2026

### What was wrong

Gather, the world cache bounce and the `r_gi_reference` path tracer all trace
daylight rays to 24 m (`r_gather_len`, `r_wrc_skyvis_len`) and count a ray that
hits nothing in that range as sky. Down a stairwell, along a rail tunnel or
out of a window at the house across the street, that ray would hit a wall a
few metres further on. Casting rays on the Bar collision mesh from a room
showed that a quarter of its 24 m misses land on a wall at 25–30 m.

The reference followed the same rule, so VDDGI and PT agreed while both were
too bright. A first escape test looked like it darkened rooms by 30% "against
an unchanged PT". In fact the reference never received the setting: its
descriptor set copied bindings 0–10, and the cache constants sit at 15.
`ReferenceStep` now copies 15 too.

### The fix

`r_gi_escape` (metres, RT preset 256, 0 = off) continues such a miss, and only
a ray that gets out is sky. In the world cache and in Gather a far hit takes
the ordinary hit path, cache and probes. The cache's pending-daylight sky
sample follows the same rule. `r_gi_escape_mask` picks the users: 1 = world
cache, 2 = Gather, 4 = reference. Balance mode only.

Shading a far hit with its own sun and sky rays read the same and cost twice
as much outdoors, and the probe field was even slower. The reference's bounce
count is now `REF_BOUNCES` (default 4); 12 bounces did not change the stairs.

### Result

VDDGI / PT, frame mean ×10⁻⁴, both with the fix, against both without it:

| View | Before fix | With fix |
|---|---|---|
| Agroprom tunnel ax04, 11:00 | 56.7 / 55.4 | 0.62 / 0.70 |
| Agroprom tunnel ax04, 18:00 | 63.5 / 62.1 | 0.67 / 0.83 |
| Garbage tunnel gx10, 11:00 | 39.5 / 42.7 | 2.1 / 2.4 |
| Bar room bx05, 18:00 | 40.2 / 39.4 | 27.8 / 26.8 |
| Bar room bx02, 18:00 | 19.6 / 19.5 | 14.8 / 14.6 |
| Bar stairs bx07, 18:00 | 14.9 / 8.4 | 12.2 / 7.1 |
| Bar stairs 4 m down | 6.7 / 0.09 | 2.2 / 0.07 |

The tunnels used to glow like a room with windows. They are now dark except
near the portal, as in PT. Rooms whose windows face other buildings lose
10–30% in both. Agreement per level stays where it was. Medians of |frame
energy error|, props excluded: village 1.7 → 2.2%, Bar 3.4 → 4.2%, Agroprom
2.0 → 2.3%, Garbage 4.0 → 4.6%.

The stairwell stays brighter than PT: bx07 +50…70%, and the bottom 30–40× a
reference of almost nothing. That light is about 1% of a dim room's. With
`r_wrc_bounce 0` it goes away, but the rooms then lose 8%. Stair readings vary
2–4× between runs, and a longer settle time did not change them. The next
section finds the cause.

### Cost

`bench.ps1` scenes with this build and `r_gi_balance 1`, Gather trace time:

| Scene | Off | Fix |
|---|---|---|
| street | 0.97 ms | 1.40 ms |
| hall | 1.81 ms | 1.83 ms |
| road | 1.09 ms | 1.42 ms |

The cost does not depend on the distance: 64, 128 and 256 m measured the
same. The world cache shade rose by 0.03–0.06 ms.

## The stairwell and the cache cell size, 14 Dec 2026

### Where the light comes from

Same stairs, 18:00, `r_gather_scache 0`, escape on. Values are VDDGI / PT,
frame mean ×10⁻⁴. `st6`, `st2` and `st4` go down from bx07 into the basement.

- **Not the sky.** The cache's diagnostic mode (`r_wrc_field_clamp -2`)
  shows a sky share of exactly 0 on `st2` and `st4`. The collision mesh
  agrees: no surface in the brightest cells sees the sun or the sky.
- **Not the probe lattice.** With `r_wrc_debug 2`, which leaves only the
  cache, `st2` still reads 2.5 against a PT of 0.07.
- **Not reflectance.** In balanced mode the cache and the reference both use
  albedo × 1.
- **Not a few bright pixels.** The top 1% of pixels holds 2–6% of the energy.
  The whole frame is lifted. The median pixel sits 30–60× above PT.
- **Not settling time.** A 4× larger shade queue (`r_wrc_shade_max 262144`)
  brought `st2` from 2.2–2.6 to 1.3–1.4, and a faster re-shade
  (`r_wrc_interval 4`) made it brighter, 5.1. Neither came near PT.

The light comes from bounces between cache cells. The stair steps are 24 cm
high and 48 cm deep, two to four 12.5 cm cells. A likely reading, not
proven: a cell is shaded at one point and read over its whole area, so near
the step corners light that belongs to one face is spread over a cell, and
each bounce carries it one cell further down. Halving the cell removes the
excess:

| View | 12.5 cm | 6.25 cm, two runs | PT |
|---|---|---|---|
| bx07 | 10.9–12.6 | 6.66 / 6.64 | 7.14 |
| st6 | 11.7–14.3 | 9.54 / 9.51 | 10.09 |
| st2 | 1.3–2.6 | 0.10 / 0.12 | 0.07 |
| st4 | 0.6–1.6 | 0.39 / 0.41 | 0.02 |

The two runs agree within 3%. With 12.5 cm cells the same view varied up to
9× between runs. `st4`, the bottom, is still 20× PT, but at 0.4 that is under
1.5% of a dim room. A single cell size everywhere (`r_wrc_lod 0`) made the
stairs 3–7× brighter, not darker. The fix is the finer base cell, not
uniform cells.

### Other levels

All views on four levels at 11:00 and 18:00, one run each, 6.25 cm against
12.5 cm. Views where PT is close to zero (the lamp-lit cellars) are left out.

| Level | Median frame error, signed | Mean shift per view |
|---|---|---|
| Village | −2.2% → −3.0% | −0.6% |
| Agroprom | −2.2% → −3.0% | −1.6% |
| Bar | −3.2% → −5.1% | −4.2%, mostly bx07 |
| Garbage | −3.4% → −2.7% | +0.8% |

The median view moved by 0.6–2.8%, the same as the run-to-run noise of one
capture. Bar bx07 went from +142% to +26% on the whole frame. The dark
Garbage tunnel views (gx00, gx04, gx10) swung both ways, as they also did
between earlier runs at 12.5 cm.

### Cost

`bench.ps1`, same build, `r_gi_balance 1`, `r_gi_escape 256`:

| Scene | WRC 12.5 → 6.25 cm | Gather | GPU frame |
|---|---|---|---|
| street | 0.42 → 0.32 ms | 2.02 → 2.01 ms | 15.87 → 15.85 ms |
| hall | 0.65 → 0.70 ms | 2.13 → 2.17 ms | 13.65 → 13.69 ms |
| road | 0.61 → 0.40 ms | 2.06 → 2.07 ms | 15.58 → 15.57 ms |

No measurable cost. Cell size is `r_wrc_cell` doubled per LOD step, chosen
by distance × `r_wrc_lod`, so only cells within 6.25 m of the camera get
finer. Past that the sizes are the same as before, except the coarsest step,
which is now 2 m instead of 4 m.

### The bottom of the stairs

`st4` stays at 0.4 against a PT of 0.02. Tried, two or three runs each:

| Variant | bx07 | st2 | st4 |
|---|---|---|---|
| 6.25 cm (the preset) | 6.65 | 0.11 | 0.40 |
| 6.25 cm, cache only (`r_wrc_debug 2`) | 1.14 | 0.12 | 0.27 |
| 5 cm | 6.55–6.61 | 0.12–0.15 | 0.06 |
| 6.25 cm, half cells for short corner rays in the cache shade | 6.68 | 0.16 | 0.22–0.38 |
| 6.25 cm, `r_wrc_bounce 0` | 6.10 | 0.01 | 0.02 |
| PT | 7.14 | 0.07 | 0.02 |

Two thirds of the rest comes from the cache, a third from the probe
lattice and sky. 5 cm cells remove it, but the rooms pay: on Bar and Agroprom
the median view moved 2.0–4.5% darker than at 12.5 cm, against 1.1–2.8% at
6.25 cm, with rooms already a few percent under PT. The corner refinement
Gather uses did not help inside the cache shade. The preset stays at
6.25 cm. The remaining light at the bottom is under 1.5% of a dim room.

### Change

`rspec_vk_rt.ltx`: `r_wrc_cell 0.0625` (was 0.125). The engine default
(0.25) is unchanged. The check covered only the RT preset.

Shots: `D:\DDGI-Claude-1214\shots\rt-stair-*`, `rt-c06-*`. Bench runs:
`D:\OGSR-Bench\claude\runs\c06-base`, `c06-cell`.

## Leaves and bushes, 14 Dec 2026

Views full of leaves came out 7–25% darker than PT. The cache cell, the
clamp on bright rays, the near-field sun, the screen cache, the temporal pass
and the in-game wind were each ruled out: switching them changed the leafy
Agroprom views by 1–3%. Switching off the firefly clip in the Gather resolve
(`r_gather_ffreject`) closed the gap.

The clip caps each pixel and each filter tap at the mean plus k standard
deviations of its 3x3 neighbourhood. Light through leaves is a few bright
rays among many dark ones. Capping the bright ones removes real energy, and
removes more the higher the variance. In play the clip stays on with Ray
Reconstruction unless `r_dlss_rr_raw 1`.

Agroprom at 18:00, energy whole / without movable props:

| Clip | ax01 room | ax06 | ax08 bush | ax11 bush |
|---|---|---|---|---|
| k = 2 (the old default) | −6.8 / −6.6 | −1.1 / −6.1 | −11.7 / −8.6 | −14.5 / −8.8 |
| k = 3 | −6.8 / −6.7 | −2.7 / −8.4 | −5.7 / −7.2 | −12.0 / −6.2 |
| k = 4 | −7.8 / −7.5 | −3.9 / −9.8 | +3.9 / −1.6 | −6.7 / −6.3 |
| off, run 1 | −5.1 / −5.1 | −1.3 / −7.6 | +4.2 / +0.7 | +2.3 / −1.2 |
| off, run 2 | −6.3 / −6.4 | −1.2 / −7.8 | +8.2 / +1.2 | +2.1 / −1.4 |

Four levels, 11:00 and 18:00, against the 6.25 cm cell run. Energy without
movable props:

| Level | Median | Median error | Leafy views |
|---|---|---|---|
| Cordon village | −3.0 → −1.5% | 3.0 → 1.5% | cv22 −7.2 → −1.6% |
| Bar | −5.1 → −2.4% | 5.1 → 2.4% | bx04 −10.7 → +0.3% |
| Agroprom | −3.0 → −2.0% | 3.5 → 2.9% | ax08 −8.1 → +0.5%, ax11 −8.7 → −0.5% |
| Garbage | −2.7 → −1.0% | 4.8 → 2.6% | gx09 −10.7 → −0.6% |

Two kinds of views moved the wrong way:

- The Agroprom tunnel (ax04) went from +25% to +54%. That is lamp light, not
  an excess: these runs kept the screen cache on and PT has no lamps. Without
  lamps the tunnel is too dark; see "The Agroprom tunnel" at the end.
- The darkest Garbage rooms (gx00, gx04, gx10, gx11) swing by ±10–25% between
  runs and times of day. Under 1% of their tiles are above the noise
  threshold.

Noise: isolated bright pixels in the final frame (brighter than twice the
5x5 median plus 12) came to the same count with and without the clip. Per
10,000 pixels: Bar 0.97 → 0.92, Agroprom 4.9 → 5.4, Garbage 0.79 → 0.70,
village 1.08 → 1.00. At 18:00 the bush crops showed no new specks. Moving
play was not checked.

Cost: none measurable; see the bench table in the next section.

### Change

`rspec_vk_rt.ltx`: `r_gather_ffreject 0`. The engine default (2) is
unchanged.

Shots: `D:\DDGI-Claude-1214\shots\rt-leaf-*`, `rt-ff0-*`.

## Dashed white lines in dark rooms, 14-15 Dec 2026

Dark Garbage rooms (gx00, gx04, gx11) had dashed white lines along skirtings,
door frames and the feet of barrels, up to 1000 times brighter than the room.
PT showed them too, so a comparison with PT could not flag them.

About 90% of those pixels lay within 2 px of a surface edge, against 13-14%
of the others, and brightness rose towards the edge. Gather and PT share one
ray origin: the visible point pushed along its normal. A wall pixel a few
millimetres above the floor keeps that height, and some of its rays leave the
closed room. The likely way out is a seam in the render geometry. No triangle
was identified.

These did not remove the lines: near-field sun, screen cache, normal bias,
window focus, corner cells, 32 or 64 rays per cache cell, a visibility test
between cache cells, a parallel-ray test on sky misses, and a short ray that
checks the origin. With the world cache off the lines went, but the frame came
out 40-50 times too bright.

`r_gather_origin` moves the origin towards the camera, by the given distance
plus 0.5% of depth. The move leaves both surfaces of a crease at once. Gather
and PT both use it. Pixels above 200 times the room median, 18:00:

| Push | gx04 | gx00 | gx11 |
|---|---|---|---|
| none | 962 | 404 | 1108 |
| 2 cm + 0.2% | 225 | 73 | 319 |
| 5 cm + 0.2% | 134 | 28 | 111 |
| **1 cm + 0.5%** | 204 | 30 | 70 |
| 2 cm + 0.5% | 136 | 21 | 49 |

Bright areas remain at the far doorway and under the fallen boards. They look
like daylight; that was not traced.

The push also weakens contact shading. PT within 2 px of an edge, in four Bar
views and one Garbage view, rose 6-12% at 5 cm and 1-5% at 1 cm + 0.5%. One
view, bx00, rose 14% at 1 cm + 0.5% but 10% at 5 cm; that is unexplained.

### Four levels

11:00 and 18:00, before and after, energy without movable props. PT moved with
Gather here, so this table cannot show lost contact shading.

| Level | Median | Median error |
|---|---|---|
| Cordon village | -1.5 → -1.4% | 1.5 → 1.4% |
| Bar | -2.4 → -3.0% | 2.4 → 3.0% |
| Agroprom | -2.0 → -2.1% | 2.9 → 2.7% |
| Garbage | -1.3 → -0.8% | 2.0 → 1.6% |

- In gx00, gx04 and gx11 mean GI fell by 66-88%: most of it was the leak.
- These runs kept the screen cache on, so GI includes lamp light and PT does
  not. Near lamps the error is not a GI error. The Agroprom tunnel (ax04)
  read +174% and +140% over the whole view this way; without lamps it is
  about 35% too dark. See the next section.
- gx07 read +326% and +162% for the same reason. Without lamps its GI is
  still above PT, 0.07 against 0.03 (×10⁻⁴), mostly around the pipe on the
  floor. Both are close to black.

The leafy views ax08, ax11 and gx09 changed by up to 79% at 11:00, in GI and
PT alike. Earlier runs already differ by about as much.

### Cost

`bench.ps1`, whole GPU frame, ms, two runs each:

| Scene | Clip on | Clip off | Clip off + push |
|---|---|---|---|
| street | 18.29 / 18.30 | 18.13 / 18.23 | 18.28 / 18.26 |
| hall | 17.45 / 17.32 | 17.14 / 17.32 | 17.17 / 17.44 |
| road | 18.38 / 18.44 | 18.32 / 18.49 | 18.39 / 18.26 |

All within run-to-run spread. These runs had `r_wrc_stats 1`, a debug counter
that takes Gather from 1.4-1.9 to 3.3-4.5 ms, so the frame times are too high.
Without it the push still costs nothing (15 Dec 2026: Gather 1.38-1.85 ms with
it, 1.40-1.87 ms without).

### Change

`rspec_vk_rt.ltx`: `r_gather_origin 0.01`. The engine default is 0 (off).

Shots: `D:\DDGI-Claude-1214\shots\rt-seam-*`, `rt-org5-*`, `rt-org1-*`. Bench
runs: `D:\OGSR-Bench\claude\runs\org-*`.

## The Agroprom tunnel, 15 Dec 2026

### Compare with lamps excluded

`r_gi_reference` counts daylight only. Gather's screen cache carries lamp
light drawn by the raster, as found in the Bar cellar. GI mean ×10⁻⁴:

| View | GI, cache on | GI, cache off | PT |
|---|---|---|---|
| ax04, 11:00 | 1.93 | 0.46 | 0.70 |
| ax04, 18:00 | 2.03 | 0.57 | 0.84 |
| bx07, 18:00 | 8.93 | 6.63 | 7.17 |
| gx07, 18:00 | 0.10 | 0.07 | 0.03 |

Use `r_gather_scache 0` for every comparison with PT. The four-level tables
in the sections above were taken with the cache on, so near lamps they make
GI look brighter than it is. In play the cache stays on.

### What was wrong

`r_wrc_ema_up 0.25` makes world cache cells at level 2 and above brighten at
a quarter of the speed they darken. It stops distant windows from glowing and
was meant for cells past about 25 m. The test looked only at the level. With
6.25 cm cells level 2 starts at 12.5 m, so the change of cell size brought
the bias twice as close. ax04, 11:00, GI against PT:

| Setting | ax04 | ax02 |
|---|---|---|
| RT preset | -34.7% | -3.6% |
| `r_wrc_ema_up 1` | -13.3% | -1.3% |
| `r_wrc_field_clamp 0` | -34.6% | -3.1% |
| `r_gather_clamp 64` | -33.7% | -4.6% |

### The fix

`wrc_shade.comp.glsl` now also requires a distance of 25 m. Closer cells use
the symmetric average and the fast response to light changes. Past 25 m
nothing changed. With the engine's 25 cm cells, and with 12.5 cm cells,
level 2 already starts at 25 m.

11:00 and 18:00, two captures per view, cache off, before and after, energy
without movable props:

| Level | Median | Median error |
|---|---|---|
| Cordon village | -1.4 → -1.2% | 1.4 → 1.2% |
| Bar | -2.4 → -1.2% | 2.4 → 1.2% |
| Agroprom | -2.7 → -1.1% | 3.0 → 1.5% |
| Garbage | -0.3 → -0.5% | 2.5 → 2.2% |

- ax04 went from -34…-36% to -15…-18% over the whole view. Two separate runs
  gave -19% and -21%. The rest is open; part of it is the same bias past
  25 m, since `r_wrc_ema_up 1` still reads 6-8 points higher.
- ax06 at 18:00 went from -1…-3% to +9…+10% over the whole view, but its
  median tile error fell from 14% to 6%. The small total before was dark and
  bright tiles cancelling out.
- The difference between two captures of the same view did not grow: median
  3.3 → 3.5% in the Bar, 4.2 → 3.8% on Agroprom, 5.8 → 3.9% on Garbage, 1.8%
  in the village.
- bx10 at 18:00 (-13%) and cv26 (-11…-13%) stay dark.

GPU cost, measured later with `r_wrc_stats 1` on both sides: 18.18 / 17.40 / 18.33 ms before,
18.15-18.28 / 17.43-17.54 / 18.50-18.56 ms after (street / hall / road), at the edge of run-to-run spread.

Shots: `D:\DDGI-Claude-1214\shots\rt-nolamp-*` (before), `rt-dist-*` (after),
`rt-seam-t-*`, `rt-seam-d-*`.

## Ambient occlusion on top of GI, 15 Dec 2026

### What was wrong

`r_ao_gi` (default 0.5) multiplies the traced light by AO. The Gather and cache
rays already start at the surface and hit the same walls, so static geometry
was counted twice. World pixels only, GI × AO factor against PT, 11:00 and
18:00, median per level:

| Level | `r_ao_gi 0.5`: view / darkest fifth | `r_ao_gi 0`, new: view / darkest fifth | GI without AO |
|---|---|---|---|
| Cordon village | -10.8 / -22.1% | -3.7 / -3.2% | -1.3 / -1.1% |
| Bar | -8.5 / -17.3% | -3.2 / -2.7% | -1.4 / -1.1% |
| Agroprom | -8.9 / -16.5% | -3.2 / -3.2% | -1.5 / -1.7% |
| Garbage | -5.5 / -14.9% | -2.0 / -1.8% | -0.7 / -0.5% |

"Darkest fifth" is the 20% of tiles with the lowest AO visibility: corners,
under furniture, along walls.

### The fix

Plain 0 would also remove the contact shading of NPCs, doors and props. GI rays
trace the static world only, so RTAO is the one pass that sees them
(`r_rt_dyn`). RTAO now also writes the visibility past those objects alone, to
the alpha of the SSIL target, which was unused. `ddgiAmbientAO` applies it when
`r_ao_gi` is below 0.5, at full weight at 0. At 0.5 and above the result is the
old one.

Surface relief (POM) is not in the ray geometry either, so it keeps the weight
it had at 0.5. It accounts for about 1-2 points of the new column; PT does not
see relief or moving objects.

On static surfaces the new factor averages 0.995. In cv19, next to a movable
object, it is 0.82.

### Cost

Same build, shaders before and after, two runs each, whole GPU frame, ms:

| Scene | Before | After |
|---|---|---|
| street | 16.88 / 16.55 | 16.45 / 16.53 |
| hall | 14.70 / 14.78 | 14.96 / 14.70 |
| road | 16.68 / 16.10 | 16.05 / 16.17 |

No measurable cost. `World/Statics` jumps by 0.5 ms between launches of the
same build, with and without this change.

### Change

- `rspec_vk_rt.ltx`: `r_ao_gi 0`.
- The engine default stays 0.5, and leaving the RT preset restores it (see
  "Leaving the preset").

### Not checked

- An NPC on bare floor close up: in the views used they stand in grass or far
  away. Trolleys, lockers, boards and crates do get the soft shade under them.
- Without RTAO (`r_rtao 0`) there is no moving-object channel, and `r_ao_gi 0`
  leaves such objects without ambient contact shading.

Shots: `D:\DDGI-Claude-1214\shots\rt-ao-*` (0.5), `rt-ao0n-*` (new),
`rt-move-*` (props). Bench runs: `D:\OGSR-Bench\claude\runs\m-*`.

## Dark interiors, 15 Dec 2026

The Agroprom barracks (ax02, 11:00) looked too dark. The light is right: GI
differs from the reference by 1-2%, the rays see the windows open, and the
floor is 25x darker than the view outside. The exposure was the limit. The
metered room asked for far more than the ceiling of 2.64 (`r_expo_max 2.2` x
`r_expo_indoor_max 1.2`).

Path tracing says nothing about exposure. This setting only decides how far
the eye adapts. Mean displayed (linear) brightness against the stock ceiling:

| View | 2 | 3 | 4 |
|---|---|---|---|
| ax02, barracks | x1.4 | x1.8 | x2.2 |
| ax05, corridor | x1.5 | x2.0 | x2.5 |
| cv09, Cordon house | x1.5 | x2.0 | x2.4 |
| bx10, Bar | x1.3 | x1.8 | x2.3 |
| street | x1.0 | x1.0 | x1.0 |

Nothing is tied to a room. With 3, the 22 indoor views of the Bar and Garbage
settle anywhere from 0.8 to the ceiling of 6.6, by what is in the frame.

A roof counted only within 6 m of the camera. One view (gx08) read as 60%
indoors for that reason, and 100% at 30 m. Streets and yards kept their
exposure. None of the views is a really tall hall, so that case is not checked.

Change: `rspec_vk_rt.ltx`: `r_expo_indoor_max 3`, `r_expo_indoor_dist 30`. The
engine defaults stay 1.2 and 6, and leaving the RT preset restores them.

Shots: `D:\DDGI-Claude-1214\shots\rt-f4-*`, `rt-roof-*`.

## Light lost in the temporal filter, 15 Dec 2026

In a room lit by one window (cv26) raw Gather averaged to 99-100% of the
path-traced light and the filtered result to 88%. The loss grew as the light
got rarer: the Agroprom tunnel showed 79%.

### What was wrong

In order of size, all in `gather_resolve.comp.glsl`:

1. The quick release after a light goes out fired on a single dark kernel. With
   6-8 rays a small window is missed on many frames, and each miss dropped the
   history.
2. The upper history bound kept at most 7 of 8 samples, and only with a still
   camera, so a rare bright path was cut on the frames without it.
3. Writing to a half float dropped the low bits on every frame: about 3% at
   long histories.

### The fix

- The release needs a run of dark frames: it starts after 4 and is complete at
  10. The run is stored in the age image (R32F).
- A static surface keeps its whole depth-validated history above the bound.
- The stored colour is rounded up or down at random, so its mean stays.

### White spot at the mattress

The hem of a mattress on the barracks floor (ax02) glowed about 100x brighter
than the room. Its normal points down, so the normal push put the ray origin
below the floor, where nothing is built, and the rays saw the sky. An
underside seen from above no longer starts below the visible point
(`gatherOriginClear`). The reference starts from the same point and glowed too,
so GI against PT could not show this error.

### Result

12 views, 11:00 and 18:15, against 1024 samples:

| | Before | After |
|---|---|---|
| Mean energy error | 4.5% | 1.5% |
| Median energy error | 1.6% | 0.7% |
| Median tile error | 3.7% | 3.4% |
| Flicker | 0.84% | 0.70% |
| cv26, Cordon room | -11.8 / -12.3% | 0.0 / -0.1% |
| bx10, Bar | -5.4 / -12.6% | -0.4 / -5.6% |
| ax04, tunnel | -21.3 / -21.7% | -6.8 / -8.5% |

Specks in the median view went from 55 to 59.

Light off (the resolve input forced to zero), frames and ms:

| View | To 10%, before | After | Back to 90%, before | After |
|---|---|---|---|---|
| cv26 | 3 / 58 | 10 / 177 | 4 / 76 | 12 / 213 |
| j3n2 | 2 / 37 | 10 / 175 | 7 / 133 | 9 / 159 |
| j3n5 | 2 / 34 | 9 / 161 | 4 / 69 | 7 / 118 |

That delay is the price. It is indirect light only; direct lamps do not pass
through this filter. After switching the sun off, 90% of the change takes 490
instead of 778 ms in j3n2 and 193 instead of 452 ms in j3n5. While the camera
moves sideways, the filtered light is 99-100% of raw instead of 90-98%.

### Cost

Two runs each, same build. `Gather/Resolve` is unchanged: 0.09 ms on the
street, 0.12 in the hall, 0.10 on the road. Whole GPU frame, ms:

| Scene | Before | After |
|---|---|---|
| street | 16.43 / 16.50 | 16.39 / 16.66 |
| hall | 15.05 / 14.82 | 14.88 / 15.07 |
| road | 16.38 / 16.24 | 16.49 / 16.53 |

### Limits of these numbers

- Tile errors leave out tiles that differ from the reference by more than 35%,
  taken for doors and other movable props. That rule hid the white spot and the
  glowing props in earlier checks too. Look at the pictures as well.
- Still open: the tunnel (-7 to -9%), bx10 in the evening (-5.6%), and more
  specks in bx10 (59 to 76).

Runs: `D:\DDGI-Claude-1214\shots\rt-res-*`, `rt-sq2-*`, `rt-s5-*`;
`D:\OGSR-Bench\claude\runs\res-*`.

## Bright squares after a fast turn, 20 Dec 2026

After a fast turn or a teleport, dark rooms showed bright squares of 25-30
pixels on freshly revealed walls and floors for 11-12 frames.

### What was wrong

A dark room is lit by rare rays that reach a window. Raw Gather shows them as
single bright texels. On dark static surfaces the resolve widens its window to
7x7 at quarter resolution, which is about 28 screen pixels. With no history
yet, each rare ray is spread evenly over that window, so it shows as a square
with hard edges. The rays are real light: path tracing matches the room only
with them, so cutting them is not the fix. `r_gather_ffreject 2` did not
remove the squares. Neither DLSS RR nor the screen cache is involved.

### The fix

For a young pixel on a dark static surface (fewer than 8 accumulated frames),
the resolve blends in a wider average: 11x11 cells of 2x2 texels, weights
falling off towards the edge, the same depth-plane and normal tests, and
mixed-surface cells left out. The blend is full up to age 3 and gone by age 8.
It replaces only the current sample's share. History, SH and the loss test
are unchanged, and nothing is clipped by brightness. Groups with no young
pixel skip the extra work.

### Result

Squares per frame on the wall over frames 1-16 (sum of two runs):

| | Base | After |
|---|---|---|
| Squares | 333 | 10 |
| Last frame above noise | 11-15 | none |

Light against path tracing, change from base: cv26 -0.04%, j3n2 -0.04%,
sunroom -0.19%, ax08 -0.07% (wind off for those two), bx05 +0.04%,
ax04 +0.37%.

### Cost

`Gather/Resolve`, ms: street 0.140 / 0.145 to 0.160 / 0.160, hall 0.210 /
0.205 to 0.220 / 0.220. On the frames after the turn it peaks at 0.28 ms
against 0.19. A first version that read the wider window directly cost 2.44 ms
on those frames.

### Not checked

Leaves in motion with this version, lights switching, other GPUs and the
whole original hd-review route. Work, frames and scripts:
`D:\OGSR-Bench\codex-gi` (REPORT-A/B/C.md), shots in
`D:\DDGI-Claude-1214\shots\turn-A20-*`, `turn-B20-*`, `turn-C20-*`.

## Lamps against path tracing, and the screen cache, 20 Dec 2026

### Reference with lamps

`r_gi_patch 10` (with `r_gi_reference N`, `r_ddgi_lights 256`) adds lamp light
with shadow rays at every secondary hit of the reference path, over the whole
lamp list and without the probe range limit. It is built as
`gather_lamps.comp.spv` (`GI_REFERENCE` + `GI_LAMPS`). The LP01 dump holds
reflected lamp light and direct light for checks. Scripts: `D:\OGSR-Bench\codex-gi`
(`runD.ps1`, `statsD.py`, `tablesD.py`).

### What it showed

Lamps in Gather match the reference: without the screen cache the mean error
over 24 view/time pairs (village, bar, Agroprom, Garbage; 12:00 and 23:00) was
1.69%. Lamp falloff and cone matched the raster on three wall points to buffer
precision. Emissive texture names add no light to GI and should not: a lamp
usually stands next to them.

With `r_gather_scache 1` the bar was too bright: bx03 +7 to +10%, bx09 +10 to
+14.5% after walking in from bx06. Two causes, both found by switching parts
off:

- bx09: the cache copied the HDR frame after particles, so a dense smoke cloud
  was reprojected as the wall behind it. The cloud grows while the player
  stays nearby, hence the dependence on the way in.
- bx03: raster lamp light on sheltered walls; the raster light pool is not a
  visibility test for every lamp the ray tracer shadows.

### The fix

- The HDR copy for Gather is now taken right after Sky, before water, light
  cones, glass and particles. SSIL keeps the late copy; one producer per frame.
- When the lamp table is not empty, sheltered static surfaces (baked sky
  access under 0.42) are marked by a negative sign in the cache depth. The
  next frame does not reuse their colour and takes WRC/probes instead. No
  brightness threshold.

| | Before | After |
|---|---|---|
| Mean error with cache, 20 village and bar rows | 3.36% | 1.07% |
| bx09 after bx06, three repeats | +11.7 to +13.0% | -1.40 to -0.29% |
| bx03 | +6.8 to +10.0% | -0.99 to +1.79% |

Daylight views of the squares fix moved by at most 0.33%. Wall flicker by the
entrance window at rest: p95 1.95% before and after. Cost: no growth in
`World/Gather`; Sky +0.02 ms for the copy.

### Limits

The shelter test is a heuristic: it does not check the range of a specific
lamp and can drop useful light on a sheltered wall. With `r_ddgi_lights 0` it
is off. At night cv26 and masksecond came out at -2.1% in one series, bx01 at
-3.2%. Why raster and ray-traced lamps disagree on sheltered walls is not
proven. Report: `D:\OGSR-Bench\codex-gi\REPORT-D.md`, `REPORT-E.md`.

## Dark rooms at dusk: rays toward openings, 20 Dec 2026

At 06:00 a dark room lit through a window showed blotches that drifted from
frame to frame and stayed 10-15 frames after a turn. Gather already samples
the level's opening table, but only when the daylight ramp
(`smoothstep(0.195, 0.38, outside)`) is above zero. At dusk it is zero, so no
ray aimed at the window: about 0.05 rays per pixel per frame reached it.

Now, in balanced GI with the screen cache, dark static surfaces (tag
0.27-0.42) sample openings even when the ramp is zero. The ray budget stays
the same: of three rays, two are cosine-weighted and one aims at the opening,
weighted `3p/(2p+q)` so the mean stays unbiased. About 0.5 rays per pixel now
reach the opening.

Linear Gather output, relative frame-to-frame deviation at rest (16 screen px):

| Area | Before | After |
|---|---|---|
| Entrance, wall by the window | 16.7% | 5.7% |
| Entrance, left wall | 14.2% | 3.8% |
| j3n2 | 5.4% | 2.4% |
| cv26 | 2.2% | 2.5% |
| sunroom | 0.38% | 0.47% |

Left wall against an 8192-path reference after a turn: frame 1 77.7% to 30.5%,
frame 16 27.5% to 9.1%. Daylight views moved by at most 0.7%, the lamp table
by 0.5% on average. Lights switching off react at the same speed.

Cost: street and hall unchanged (within 0.02 ms). In the dusk room itself
`World/Gather` goes from 1.19 to 1.41 ms, still below the 2.3 ms of the hall.

Not checked: the smooth transition through the daylight ramp, other weather
and rooms without an opening table. cv26 and sunroom got slightly noisier,
likely because the opening ray takes a cosine ray where the opening gives
little light. Report: `D:\OGSR-Bench\codex-gi\REPORT-F.md`.

## Veranda finish in the ray scene, 20 Dec 2026

Old `level.decor` rows with `hd=` (the Cordon veranda: floor, walls, opening
trim, bucket) went only through `DynamicVisuals`, so Gather, probes, WRC and
the reference traced the old walls behind them. Without a `level.hddecor`
manifest the HD Static Decor BLAS path never saw them.

Now `rvk_loader.cpp` also registers such static rows as HD RT placements when
`r_hd_lods` and `r_hd_rt_instances` are on at load time and every part uses an
atlas or relief UV tag with `models\model`. Otherwise the old path stays. The
manifest keeps priority. No level or texture names are checked.

On Cordon: 12 placements, 12 local BLAS, 31 909 triangles, 0.75 MiB after
compaction plus 1.0 MiB geometry tables.

| j3n2 (veranda) | Before | After |
|---|---|---|
| Bucket: rays with zero colour | 66.8% | 5.4% |
| Left wallpaper: ray albedo (screen 0.250) | 0.170 | 0.273 |
| GI against its own reference, daylight | +2.55% | +1.87% |

Light on the veranda rose by 8% in both GI and the reference: before, the
reference missed the same geometry, so a small error against it hid the gap.
Other daylight views moved by at most 0.24%.

Cost: street and hall show no stable change (four hall pairs: +0.27, +0.54,
+0.04, -0.16 ms; the two long pairs show none). j3n2 got faster.

Limits: ray materials still lack the raster's relief, wear and dirt layers.
Beyond the raster LOD range (5.6-14 m) the rays keep seeing the HD model.
Lamp-table repeats in cellar and the bar spread by up to 4.7 pp even where no
model was added, so the 1% check there is below the stand's noise. Doors and
physics props are not in the ray scene yet. Report:
`D:\OGSR-Bench\codex-gi\REPORT-G.md`.

## Doors and large props in the ray scene, 20 Dec 2026

Physics doors and large furniture were drawn but not traced by GI. RTAO
already had a dynamic BLAS (mask 4), but Gather, probes, WRC and the reference
used the static TLAS only.

Now, before the DDGI constants are written, a second filtered BLAS is built
from the RTAO pre-skin pool and merged with the static instances under opaque
mask 1 into one GI TLAS shared by DDGI, WRC, Gather and the reference. Parts
are picked by resource group: `physics\door`, `stol`, `stul`, `shkaf`,
`krovati`; up to 128 parts within the RTAO radius, off-screen ones included.
NPCs and small items stay out. Hits read UV and skinned positions from the
pre-skin pool and the raster diffuse texture (`RT_RIGID_GI` in
`rt_shade.glsl`).

Sidorovich's door on Cordon (ID 7710), floor behind it, 12:00:

| Door | In rays | GI | Reference | Error |
|---|---|---:|---:|---:|
| Closed | yes | 0.504 | 0.496 | +1.7% |
| Open | yes | 1.220 | 1.314 | -7.2% |
| Closed | no | 1.272 | 1.366 | -6.9% |

Closing the door cuts reference light by 62% and GI by 59%. After opening,
GI reaches 90% of the new level 35-40 frames after the command, door motion
included. The table and bench in sunroom now have their wood colour in rays.

Stand self-repeat with wind off and slowed simulation: mean 0.25%, max 0.92%
over 20 lamp pairs, so 1% of GI/reference is the usable threshold. Daylight
views and 19 of 20 lamp pairs stayed within it; the last passed on a repeat.

Cost: street, hall and j3n2 show no growth. By the door the new build costs
0.24 ms; the measured sum grew 0.12 and 0.20 ms. About 110 KB BLAS per slot
for the door.

Limits: selection by resource names, not by size; glass and small items on
tables are not traced; old `level.decor` props are traced only while drawn.
The open doorway is still 7% darker than the reference. Report:
`D:\OGSR-Bench\codex-gi\REPORT-H.md`.
