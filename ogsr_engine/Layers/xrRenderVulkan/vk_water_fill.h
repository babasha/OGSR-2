// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).
#pragma once

// Level water that stops short of the bank. The sheets are drawn by hand and in places end
// over ground that lies below their level: a dry pit with a straight saw-tooth edge of water.
// Built once per level: the water runs on from the edge of the sheet to where the ground rises
// above it, and that part is drawn as one more sheet.
namespace VK::WaterFill {
void Build();    // end of level load: needs the level visuals and the collision model
void Submit();   // main thread, before the water pass reads its list
void Clear();    // level unload, GPU idle
}
