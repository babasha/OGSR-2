@echo off
REM ===========================================================================
REM Compile ALL Vulkan stage shaders (vert/frag/comp .glsl) in this directory
REM to SPIR-V (.spv) next to the source.
REM
REM Shared includes (light_ubo.glsl, shadow_common.glsl, wet_common.glsl,
REM froxel.glsl, ...) are pulled in automatically by glslc via #include
REM (GL_GOOGLE_include_directive). They have no stage suffix so the patterns
REM below skip them - they are not compiled standalone.
REM
REM Usage:  compile_all.bat            compile, then deploy if the game dir exists
REM         compile_all.bat nodeploy   compile only
REM ===========================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM Locate glslc: prefer the VULKAN_SDK env var, else the known install here.
if not defined VULKAN_SDK set "VULKAN_SDK=C:\VulkanSDK\1.4.350.0"
set "GLSLC=%VULKAN_SDK%\Bin\glslc.exe"
if not exist "%GLSLC%" (
    echo ERROR: glslc.exe not found at "%GLSLC%"
    echo Set the VULKAN_SDK environment variable to your Vulkan SDK install.
    exit /b 1
)
echo Using %GLSLC%
echo.

set ERR=0
for %%f in (*.vert.glsl) do call :one "%%f" vertex
for %%f in (*.frag.glsl) do call :one "%%f" fragment
for %%f in (*.comp.glsl) do call :one "%%f" compute
call :onedef "rt_gather_tree.comp.glsl" compute SUN_RAYS "rt_sun_tree.comp.spv" -O
call :onedef "vsm_resolve.comp.glsl" compute SUN_RAYS "vsm_resolve_rays.comp.spv" -O
call :onedef "gather.comp.glsl" compute SAMPLE_LAMPS "lamp_sample.comp.spv" -O
call :onedef "lamp_rays.comp.glsl" compute LAMP_KNOWN "lamp_rays_known.comp.spv" -O
call :onedef "particle.vert.glsl" vertex PARTICLE_LAMPS "particle_lamps.vert.spv" -O
call :onedef "particle.frag.glsl" fragment PARTICLE_LAMPS "particle_lamps.frag.spv" -O
call :onedef "particle.frag.glsl" fragment PARTICLE_SOFT "particle_soft.frag.spv"
call :onedef2 "particle.frag.glsl" fragment PARTICLE_SOFT PARTICLE_PUFF "particle_puff.frag.spv" -O
call :onedef "lamp_rays.comp.glsl" compute LAMP_EYE "lamp_rays_eye.comp.spv" -O
call :onedef2 "gather.comp.glsl" compute GI_REFERENCE GI_LAMPS "gather_lamps.comp.spv" -O
call :onedef3 "gather.comp.glsl" compute GI_REFERENCE GI_LAMPS GI_AIR "gather_air.comp.spv"
call :onedef "gather.comp.glsl" compute GI_REFERENCE "gather_reference.comp.spv" -O
call :onedef2 "gather.comp.glsl" compute GI_REFERENCE GI_STAGES "gather_reference_stages.comp.spv" -O
call :onedef "gather_resolve.comp.glsl" compute GI_STAGES "gather_resolve_stages.comp.spv"
call :onedef "gather_resolve.comp.glsl" compute GI_SEQUENCE "gather_sequence.comp.spv"
for %%f in (*.tesc.glsl) do call :one "%%f" tesscontrol
for %%f in (*.tese.glsl) do call :one "%%f" tesseval
for %%f in (*.mesh.glsl) do call :one "%%f" mesh

REM EARLY_ZTEST twins of the world FS (forced early depth test; bound only to
REM no-z-write statics pipelines by EarlyTwin in vk_pipeline_cache.cpp). Same
REM sources, -DEARLY_ZTEST, distinct .spv names.
call :onedef "world_lmap.frag.glsl"      fragment EARLY_ZTEST "world_lmap_earlyz.frag.spv"
call :onedef "vsm_page.vert.glsl" vertex HD_CUTOUT "vsm_hd_cutout.vert.spv"
call :onedef "vsm_hd_cutout.frag.glsl" fragment WORLD_BINDLESS "vsm_hd_cutout_bl.frag.spv"
call :onedef "hd_cutout.frag.glsl" fragment WORLD_BINDLESS "hd_cutout_bl.frag.spv"
call :onedef "hd_cutout_normal.frag.glsl" fragment WORLD_BINDLESS "hd_cutout_normal_bl.frag.spv"
call :onedef "vsm_page.vert.glsl" vertex HD_INSTANCED "vsm_hd.vert.spv"
call :onedef "world_hd.frag.glsl"      fragment EARLY_ZTEST "world_hd_earlyz.frag.spv"
call :onedef  "world_hd.frag.glsl"      fragment WORLD_FLAT "world_hd_flat.frag.spv"
call :onedef2 "world_hd.frag.glsl"      fragment WORLD_FLAT EARLY_ZTEST "world_hd_flat_earlyz.frag.spv"
call :onedef2 "world_hd.frag.glsl"      fragment WORLD_BINDLESS EARLY_ZTEST "world_hd_earlyz_bl.frag.spv" -O
call :onedef2 "world_hd.frag.glsl"      fragment WORLD_BINDLESS WORLD_FLAT "world_hd_flat_bl.frag.spv"
call :onedef3 "world_hd.frag.glsl"      fragment WORLD_BINDLESS WORLD_FLAT EARLY_ZTEST "world_hd_flat_earlyz_bl.frag.spv"
call :onedef "world_hd.frag.glsl" fragment WORLD_BINDLESS "world_hd_bl.frag.spv" -O
call :onedef "world_hd.vert.glsl" vertex WORLD_BINDLESS "world_hd_bl.vert.spv"
call :onedef "world_vlit.frag.glsl"      fragment EARLY_ZTEST "world_vlit_earlyz.frag.spv"
call :onedef "world_lmap_fade.frag.glsl" fragment EARLY_ZTEST "world_lmap_fade_earlyz.frag.spv"
call :onedef "world_vlit_fade.frag.glsl" fragment EARLY_ZTEST "world_vlit_fade_earlyz.frag.spv"
REM Window glass (glass.glsl), bound by PipelineCache::Key::glass.
call :onedef "world_lmap.frag.glsl"      fragment WORLD_GLASS "world_lmap_glass.frag.spv"
call :onedef "world_vlit.frag.glsl"      fragment WORLD_GLASS "world_vlit_glass.frag.spv"

REM Pool mask with the SECOND target the shore wetness runs on (live water
REM surface + ground height per tile texel). Same source, one more attachment;
REM the plain twin above still drives the 2048^2 level map, which would pay
REM 16 MB for a second target that means nothing at 2 m per texel.
call :onedef "water_mask.frag.glsl"      fragment WATER_MASK_SURF "water_mask_surf.frag.spv"

REM Fog with one ray per froxel for lamps without a shadow map (needs a TLAS).
call :onedef "vol_inject.comp.glsl" compute FOG_RAY "vol_inject_rt.comp.spv"

REM LEAN water surface (r_wtr_lean, the Switch preset): no spectral field, no ripple
REM sim, no shelter/refraction/shore break, six swell octaves, R1 sun lookup.
call :onedef "hd_pane.frag.glsl" fragment RT_REFLECTIONS "hd_pane_rt.frag.spv"
call :onedef "water.frag.glsl" fragment RT_REFLECTIONS "water_rt.frag.spv"
call :onedef2 "water.frag.glsl" fragment RT_REFLECTIONS RT_SCALAR "water_rt_scalar.frag.spv"
call :onedef "puddles.frag.glsl" fragment RT_REFLECTIONS "puddles_rt.frag.spv"
call :onedef2 "puddles.frag.glsl" fragment RT_REFLECTIONS RT_SCALAR "puddles_rt_scalar.frag.spv"
call :onedef "water.frag.glsl"           fragment WATER_LEAN "water_lean.frag.spv"

REM r_tree_gi_inst 1 twin of the crown VERTEX shader: reads the per-tree probe
REM field tree_gi.comp wrote instead of walking the probe atlases per vertex.
call :onedef "tree.vert.glsl"            vertex   TREE_GI_INST "tree_giinst.vert.spv"
REM r_grass_gi_inst 1 twin of the grass FS: reads the per-tuft probe field
REM detail_generate.comp packed into the instance record (rgb9e5 in color.g)
REM instead of walking ~16 atlas taps per fragment. Same cure as the crown.
call :onedef "detail.frag.glsl"          fragment GRASS_GI_INST "detail_giinst.frag.spv"
call :onedef2 "detail.frag.glsl"         fragment GRASS_GI_INST SUN_GRASS "detail_sun.frag.spv" -O
call :onedef2 "detail.frag.glsl"         fragment GRASS_GI_INST SUN_GRASS_TEST "detail_sun_test.frag.spv" -O
call :onedef "detail.frag.glsl"          fragment GRASS_DEPTH_ONLY "detail_depth.frag.spv"

REM Reduced-cost twins the minimal (Switch) preset selects by cvar; the PC defaults never bind them.
REM r_grass_r1 1/2: R1 grass (sun x baked occlusion + hemi + ambient + fog) per pixel / per vertex.
REM (detail_r1v.frag.glsl is a stage file of its own and comes from the wildcard loop.)
call :onedef "detail.frag.glsl"          fragment DETAIL_R1 "detail_r1.frag.spv"
call :onedef "detail.vert.glsl"          vertex   DETAIL_R1V "detail_r1v.vert.spv"
REM r_grass_gen 1/2/3: lean generator, lean2 (no local memory / HZB code), the tuft cache bake + cull.
call :onedef  "detail_generate.comp.glsl" compute DETAIL_GEN_LEAN "detail_generate_lean.comp.spv"
call :onedef2 "detail_generate.comp.glsl" compute DETAIL_GEN_LEAN DETAIL_GEN_LEAN2 "detail_generate_lean2.comp.spv"
call :onedef  "detail_generate.comp.glsl" compute DETAIL_CACHE_BAKE "detail_cache_bake.comp.spv"
call :onedef  "detail_generate.comp.glsl" compute DETAIL_CACHE_CULL "detail_cache_cull.comp.spv"
REM r_tree_sky_push 1: the crown FS with the up-facing sky term from the push constant (one CPU value per frame).
call :onedef "tree.frag.glsl"            fragment TREE_SKY_PUSH "tree_skypush.frag.spv"
REM r_tree_r1 1: the R1 crown VS (light + live sun shadow + fog per vertex); its FS tree_r1.frag.glsl is wildcard.
call :onedef "tree.vert.glsl"            vertex   TREE_R1 "tree_r1.vert.spv"

REM ZOFF twin of the terrain FS: exports a displaced gl_FragDepth (layout
REM depth_greater) so SSAO and shadows land inside the POM cracks. This one used
REM to be compiled BY HAND and was therefore the only .spv this script did not
REM own -- the committed binary had already drifted away from its source (see
REM the terrain-splatting notes). Building it here keeps the pair honest.
call :onedef "world_terrain.frag.glsl"   fragment ZOFF "world_terrain_zoff.frag.spv"

REM RG16F fallback of the DDGI distance blend, for a device without linear
REM filtering of RG32F (vk_ddgi.cpp picks the atlas format and this .spv to match).
call :onedef "vsm_mark.comp.glsl" compute VSM_DDGI "vsm_mark_ddgi.comp.spv"
call :onedef "ddgi_blend_dep.comp.glsl"  compute  DDGI_DEP_FP16 "ddgi_blend_dep_fp16.comp.spv"

REM ALPHA-TESTED twin of the statics NORMAL G-buffer (GTAO real normals for
REM grates/bushes baked into the level). Same sources, -DNORMAL_AT: the VS gains
REM the base UV, the FS the diffuse punch-out. The solid twin above is built by
REM the wildcard loop.
call :onedef "world_normal.vert.glsl"    vertex   NORMAL_AT "world_normal_at.vert.spv"
call :onedef "world_normal.frag.glsl"    fragment NORMAL_AT "world_normal_at.frag.spv"
call :onedef2 "world_normal.vert.glsl"   vertex   NORMAL_AT WORLD_BINDLESS "world_normal_bl.vert.spv"
call :onedef2 "world_normal.frag.glsl"   fragment NORMAL_AT WORLD_BINDLESS "world_normal_bl.frag.spv"

REM r_world_flat 1 twins (R1-class statics/terrain + the live sun shadow, nfs43-47;
REM the Switch preset turns it on). The console shipped them as world_*_r8[_earlyz]
REM and world_terrain_r4/r5/r6 -- vk_pipeline_cache.cpp loads these names now.
call :onedef  "world_lmap.frag.glsl"      fragment WORLD_FLAT "world_lmap_flat.frag.spv"
call :onedef  "world_vlit.frag.glsl"      fragment WORLD_FLAT "world_vlit_flat.frag.spv"
call :onedef  "world_lmap_fade.frag.glsl" fragment WORLD_FLAT "world_lmap_fade_flat.frag.spv"
call :onedef  "world_vlit_fade.frag.glsl" fragment WORLD_FLAT "world_vlit_fade_flat.frag.spv"
call :onedef2 "world_lmap.frag.glsl"      fragment WORLD_FLAT EARLY_ZTEST "world_lmap_flat_earlyz.frag.spv"
call :onedef2 "world_vlit.frag.glsl"      fragment WORLD_FLAT EARLY_ZTEST "world_vlit_flat_earlyz.frag.spv"
call :onedef2 "world_lmap_fade.frag.glsl" fragment WORLD_FLAT EARLY_ZTEST "world_lmap_fade_flat_earlyz.frag.spv"
call :onedef2 "world_vlit_fade.frag.glsl" fragment WORLD_FLAT EARLY_ZTEST "world_vlit_fade_flat_earlyz.frag.spv"
call :onedef  "world_terrain.frag.glsl"   fragment TERRAIN_FLAT "world_terrain_flat.frag.spv"

REM r_skin_ubo twins: the bone palette as a dynamic-UBO window (skin_bones.glsl) --
REM the constant bank on pre-Turing NVK instead of memory loads.
call :onedef "skinned.vert.glsl"               vertex SKIN_BONES_UBO "skinned_ubo.vert.spv"
call :onedef "shadow_skinned.vert.glsl"        vertex SKIN_BONES_UBO "shadow_skinned_ubo.vert.spv"
call :onedef "shadow_skinned_at.vert.glsl"     vertex SKIN_BONES_UBO "shadow_skinned_at_ubo.vert.spv"
call :onedef "shadow_skinned_normal.vert.glsl" vertex SKIN_BONES_UBO "shadow_skinned_normal_ubo.vert.spv"

REM r_world_bindless twins (10-09, world_bindless.glsl): the GPU world statics draw material-agnostic groups and
REM index the textures per draw. Each twin = the module above it + "_bl" (vk_pipeline_cache BindlessTwin).
call :onedef  "world_lmap.vert.glsl"      vertex WORLD_BINDLESS "world_lmap_bl.vert.spv"
call :onedef  "world_vlit.vert.glsl"      vertex WORLD_BINDLESS "world_vlit_bl.vert.spv"
call :onedef  "world_lmap_fade.vert.glsl" vertex WORLD_BINDLESS "world_lmap_fade_bl.vert.spv"
call :onedef  "world_vlit_fade.vert.glsl" vertex WORLD_BINDLESS "world_vlit_fade_bl.vert.spv"
call :onedef  "world_lmap.frag.glsl"      fragment WORLD_BINDLESS "world_lmap_bl.frag.spv" -O
call :onedef  "world_vlit.frag.glsl"      fragment WORLD_BINDLESS "world_vlit_bl.frag.spv" -O
call :onedef  "world_lmap_fade.frag.glsl" fragment WORLD_BINDLESS "world_lmap_fade_bl.frag.spv" -O
call :onedef  "world_vlit_fade.frag.glsl" fragment WORLD_BINDLESS "world_vlit_fade_bl.frag.spv" -O
call :onedef2 "world_lmap.frag.glsl"      fragment WORLD_BINDLESS EARLY_ZTEST "world_lmap_earlyz_bl.frag.spv" -O
call :onedef2 "world_vlit.frag.glsl"      fragment WORLD_BINDLESS EARLY_ZTEST "world_vlit_earlyz_bl.frag.spv" -O
call :onedef2 "world_lmap_fade.frag.glsl" fragment WORLD_BINDLESS EARLY_ZTEST "world_lmap_fade_earlyz_bl.frag.spv" -O
call :onedef2 "world_vlit_fade.frag.glsl" fragment WORLD_BINDLESS EARLY_ZTEST "world_vlit_fade_earlyz_bl.frag.spv" -O
call :onedef2 "world_lmap.frag.glsl"      fragment WORLD_BINDLESS WORLD_FLAT "world_lmap_flat_bl.frag.spv"
call :onedef2 "world_vlit.frag.glsl"      fragment WORLD_BINDLESS WORLD_FLAT "world_vlit_flat_bl.frag.spv"
call :onedef2 "world_lmap_fade.frag.glsl" fragment WORLD_BINDLESS WORLD_FLAT "world_lmap_fade_flat_bl.frag.spv"
call :onedef2 "world_vlit_fade.frag.glsl" fragment WORLD_BINDLESS WORLD_FLAT "world_vlit_fade_flat_bl.frag.spv"
call :onedef3 "world_lmap.frag.glsl"      fragment WORLD_BINDLESS WORLD_FLAT EARLY_ZTEST "world_lmap_flat_earlyz_bl.frag.spv"
call :onedef3 "world_vlit.frag.glsl"      fragment WORLD_BINDLESS WORLD_FLAT EARLY_ZTEST "world_vlit_flat_earlyz_bl.frag.spv"
call :onedef3 "world_lmap_fade.frag.glsl" fragment WORLD_BINDLESS WORLD_FLAT EARLY_ZTEST "world_lmap_fade_flat_earlyz_bl.frag.spv"
call :onedef3 "world_vlit_fade.frag.glsl" fragment WORLD_BINDLESS WORLD_FLAT EARLY_ZTEST "world_vlit_fade_flat_earlyz_bl.frag.spv"

if %ERR% NEQ 0 (
    echo.
    echo BUILD FAILED: %ERR% shader had errors.
    exit /b 1
)
echo.
echo All shaders compiled OK.

REM Optional deploy to the test game install (see memory: vulkan-build-deploy).
if /I "%~1"=="nodeploy" goto :done
set "DEPLOY=D:\OGSR Gunslinger Addon\gamedata\shaders"
if exist "%DEPLOY%\" (
    echo Deploying *.spv to "%DEPLOY%" ...
    copy /Y *.spv "%DEPLOY%\" >nul
    echo Deploy complete.
) else (
    echo Deploy dir "%DEPLOY%" not found - skipping deploy.
)

:done
exit /b 0

:one
REM %1 = source .glsl (quoted), %2 = shader stage; output = name-without-.glsl + .spv
REM --target-env=vulkan1.3: the engine requires a VK 1.3 device (HWCaps_Vulkan.h),
REM and vsm_mark.comp subgroup ops need SPIR-V >= 1.3 (default target is vulkan1.0).
"%GLSLC%" --target-env=vulkan1.3 -fshader-stage=%2 "%~1" -o "%~n1.spv"
if errorlevel 1 (
    echo   FAILED: %~1
    set /a ERR+=1
) else (
    echo   ok: %~1
)
goto :eof

:onedef
REM %1 = source .glsl (quoted), %2 = stage, %3 = preprocessor define, %4 = output .spv (quoted)
"%GLSLC%" --target-env=vulkan1.3 -fshader-stage=%2 -D%3 %5 "%~1" -o "%~4"
if errorlevel 1 (
    echo   FAILED: %~1 [%3]
    set /a ERR+=1
) else (
    echo   ok: %~4
)
goto :eof

:onedef2
REM %1 = source .glsl (quoted), %2 = stage, %3 + %4 = two preprocessor defines, %5 = output .spv (quoted)
"%GLSLC%" --target-env=vulkan1.3 -fshader-stage=%2 -D%3 -D%4 %6 "%~1" -o "%~5"
if errorlevel 1 (
    echo   FAILED: %~1 [%3 %4]
    set /a ERR+=1
) else (
    echo   ok: %~5
)
goto :eof

:onedef3
REM %1 = source .glsl (quoted), %2 = stage, %3 %4 %5 = three preprocessor defines, %6 = output .spv (quoted)
"%GLSLC%" --target-env=vulkan1.3 -fshader-stage=%2 -D%3 -D%4 -D%5 "%~1" -o "%~6"
if errorlevel 1 (
    echo   FAILED: %~1 [%3 %4 %5]
    set /a ERR+=1
) else (
    echo   ok: %~6
)
goto :eof
