# VDDGI · 09. Surface relief in indirect light

15 December 2026. `r_gather_sh 1` is on in the RT preset.

One colour per pixel lights a brick, its joint and its chipped corner the same
way. With `r_gather_sh 1` the Gather also stores, per colour channel, where the
light comes from, and the receiver answers for the normal it shades with. Where
that normal equals the surface normal the result is the old one.

This was tried in August and parked: the direction was mostly noise. The
estimator in `gather_resolve.comp.glsl` has since been replaced with a centred
one. This page checks the new one.

## Against path tracing

`r_gi_patch 7` with `r_gi_reference 1024` measures it. At each receiver the
surface is tilted 30 degrees in four directions. The path tracer and the Gather
each give the light on the tilted facet. The path tracer averages radiance over
the part of the cosine lobe above the surface, so even light gives no relief.
Relief is half the difference of two opposite tilts, divided by the mean.

12 views on Cordon, Bar, Agroprom and Garbage, 11:00 and 18:15, medians:

| | Path tracing | Game |
|---|---|---|
| Relief per axis | 32% | 34% |
| Correlation | | 0.88 |
| Gain | | 0.89 |
| Error, 1.00 = no relief at all (`r_gather_sh 0`) | | 0.51 |

It is closer to path tracing than no relief in every view. The weakest are the
Agroprom tunnel ax04 (0.82-0.89), bx10 (0.65-0.73) and bx02 (0.65-0.68).

With a 60 degree tilt, 7 views on Cordon and Bar, 11:00: correlation 0.90, gain
1.05, error 0.46.

`r_gi_patch 8` feeds the same storage from the path tracer itself. At 11:00 it
reaches correlation 0.85 and error 0.61, the game 0.87 and 0.56. What remains is
the limit of storing one direction per channel, not noise or the cache.

## Change to the receiver

The relief was read with the bent normal, which AO leans away from whatever
hides the light. The Gather rays have already found that, so it was counted
twice. It now uses the shading normal. The probes and the sky keep the bent one.
Brightness against `r_gather_sh 0` went from +1.3 to +0.4% in bx05 and from -5.9
to -5.1% in gx05, and from about -0.3 to -0.8% in ax03
and ax05. Path tracing was not used for this choice. `r_gather_sh 0` is
unaffected; Extreme, which already had `r_gather_sh 1`, changes slightly.

## Noise

`r_gather_sh_k` 0 against 1, or `r_gather_sh` 0 against 1, shots every 0.5 s.

| Case | Result |
|---|---|
| Still camera, 15 views x 2 times | flicker 0.88 -> 0.92 of 255, brightness -0.3% |
| Same flight, 3 runs each, 3 routes | frame difference 0 to +5%, about as much as the detail it adds |
| Jump to another view, 3 runs each, 3 views | settles as fast as without relief |
| Rain, 3 views | flicker 1.51 -> 1.51, 8.30 -> 8.80, 1.18 -> 1.16 |
| Night with lamps, 6 views | pictures are clean; the fire flickers more than the effect, so the numbers say nothing |

## Cost

Median GPU frame, ms, at 2544 x 1353 with Ray Reconstruction. Runs alternate.

| Scene | Off, 3 runs | On |
|---|---|---|
| street | 16.65 / 17.61 / 17.20 | 17.55 / 17.93 / 17.27 |
| hall | 15.00 / 15.41 / 15.12 | 15.80 / 16.08 / 15.51 / 15.32 |
| road | 16.48 / 16.87 / 16.59 | 17.37 / 17.37 / 17.53 / 16.66 |

About +0.4 to +0.8 ms, 2-5% of the frame. 0.1 ms of it is in the Gather, the
rest is spread and partly run-to-run drift. One street run is left out: its
whole frame was twice as long, from other work on the GPU. Memory is higher too,
since the Gather targets gain three colour tiles; it was not measured here.

## Not checked

- Relief from lamps against path tracing. The reference covers daylight only.
- The same setting in Extreme, beyond the receiver change above.

Runs: `D:\DDGI-Claude-1214\shots\rt-relief-*`, `rt-shfr-*`, `rt-bent*`,
`rt-mvab-*`, `rt-cut-*`, `rt-nr-*`; `D:\OGSR-Bench\claude\runs\sh*`.
