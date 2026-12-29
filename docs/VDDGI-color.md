# VDDGI · 10. Colour of the bounced light

15 December 2026. The colour a surface gives to bounced light now matches the
colour it has on screen.

A green lawn should tint a wall green, a wooden floor should warm it. Two things
have to be right for that: light must keep its colour on the way, and a ray must
read the right colour from the surface it hits. The game already carried colour
like the path tracer. The second part was wrong, and comparing the game with the
path tracer could not show it, because both read the same material table.

## What was wrong

The screen shades with `2 * base * detail`. Rays read the base texture alone.
Few detail maps average to the neutral 0.5, so many surfaces bounced too much
light in a slightly wrong colour. The ground was the worst: its base texture is
close to one tone, and grass, asphalt, soil and gravel come from four detail maps
blended by a mask. A lawn bounced like pale bare soil.

## Change

- `vk_rt_world.cpp` gives each textured material the slot of its detail map,
  packed above the diffuse slot in `w`. `rtHitAlbedo` multiplies by twice the
  mean of that map (its last mip).
- The terrain row also lists its four colour maps. `rtHitAlbedo` blends their
  means by the splat mask. Levels with a baked mask find it through the affine in
  the last row of the table.
- HD materials keep their own path, trees have no detail map. Nothing is tied to
  a level or a room.

Probes, Gather, cache, reflections and the path tracer share `rtHitAlbedo`, so
all of them changed together. Update the engine and the shaders together.

## Measurement

`r_shade_debug 1` with `r_gi_patch 9` and `r_gi_reference 1024`. At each visible
point a short ray goes into the surface. The file holds last frame's albedo view
next to the colour the ray reads, at the finest and the coarsest mip.
`r_shade_debug` is saved in `user.ltx`. Set it back to 0, otherwise the Gather's
screen cache reads albedo as light.

15 views on Cordon, Bar, Agroprom and Garbage at 11:00, opaque surfaces, colour the
ray reads divided by the colour on screen:

| | Before, R / G / B | After |
|---|---|---|
| Median view | 1.04 / 1.06 / 1.09 | 0.99 / 0.99 / 0.99 |
| Brightest view | 1.26 / 1.28 / 1.33 | 1.01 / 1.02 / 1.07 |
| Ground on the village street | 1.42 / 1.33 / 1.59 | 0.98 / 0.96 / 1.08 |
| Wall in cv26 | 1.31 / 1.33 / 1.38 | 0.97 / 0.97 / 0.97 |
| Brightness error per tile, median | 5.6% | 3.0% |
| Colour error per tile, R/G and B/G | 1.7%, 2.2% | 1.2%, 1.1% |

Not every view gained. cv11 went from 1.00 / 1.03 / 1.08 to 0.93 / 0.92 / 0.91 and
ax03 from 0.96 / 0.98 / 1.00 to 0.92 / 0.94 / 0.95.

### Game against path tracing after the change

15 views x 2 times, per-tile colour of the indirect light, medians: R/G differs by
0.4%, B/G by 0.6%, brightness by 0.2-0.3%. The colour spread across a picture is
reproduced with gain 0.99 and 1.01, correlation 1.00. The worst are dark places:
bx10 at 18:15 (-9 / -6 / -3%) and the tunnel ax04 (-5 to -7%).

### What it does to the picture

The path-traced light falls by 5 / 3 / 2% (median, R / G / B), up to about 23% in
single tiles indoors, and turns slightly less red. On screen the change is subtle.
Exposure follows the light, so the mean brightness of a frame moves by 1-4% at
most in the five views compared.

### Cost

Median GPU frame, ms, at 2544 x 1353 with Ray Reconstruction, two alternating runs.

| Scene | Before | After |
|---|---|---|
| street | 19.85 / 17.23 | 18.99 / 16.56 |
| hall | 17.18 / 15.37 | 17.48 / 15.21 |
| road | 19.32 / 16.45 | 18.72 / 16.64 |

No cost above the run-to-run drift.

## What still differs

- **Movable objects are not in the ray scene.** The refurbished veranda (j3n2) is
  one of them: its darker wallpaper and boards lie over the old walls, and rays
  still read the old walls, 2 to 5 times brighter. Doors and loose props are the
  same.
- Snow whitens the screen only. Wetness and small-scale ground shading are left
  out too.
- Trees, doors and glass do not draw the albedo view, so this method says nothing
  about them. bx10 and bx06 are dominated by such surfaces.

## Not checked

- Colour from lamps. The reference covers daylight only (stage 12).
- Extreme and a level with a baked terrain mask on its own. The tests ran on the
  RT preset.

Runs: `D:\DDGI-Claude-1214\shots\rt-alb-*` (before), `rt-det-*` (after),
`rt-gi10c-*`; path-traced light before and after from `rt-gi10-*`, whose game
half is invalid (the albedo view was on); `D:\OGSR-Bench\claude\runs\c10-*`.
