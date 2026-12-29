// xrRenderVulkan — AMD's upscaler loaded from its signed DLLs (FSR SDK 2.x "ffx-api").
//
// Drop amd_fidelityfx_loader_vk.dll + amd_fidelityfx_upscaler_vk.dll next to the exe and
// vk_fsr.cpp runs the upscaler from them (a newer FSR 3.1, and FSR 4 on the cards AMD
// supports). Without the DLLs, or when they refuse, the built-in FSR 3.1.4 runs.
//
// ⚠A translation unit of its own: the ffx-api headers and the built-in SDK 1.1.4 headers
// both define VkDeviceContext, so nothing may include the two together. That is also why
// this header speaks only in Vulkan and engine types.
#pragma once
#include "vk_core.h"

namespace VK { namespace FsrDll {

bool Load();             // once, after the device exists; false = no usable DLL (logged)
void Unload();
bool Has(u32 major);     // 3 or 4: the DLL offers such an upscaler on this card

// The context, for outputs up to this size. A refusal drops that major from Has().
bool Create(u32 major, u32 displayW, u32 displayH, bool debugCheck);
void Destroy();          // the caller has idled the GPU
u64  MemoryBytes();      // of the live context

struct Image { VkImage image; VkFormat format; u32 width, height; };
struct Frame
{
    Image color, depth, motion, output;   // all VK_IMAGE_LAYOUT_GENERAL, and left so
    float jitterX, jitterY;               // render pixels
    float sharpness;                      // 0 = no sharpening pass
    float frameMs;
    float cameraNear, cameraFar, fovY;
    bool  reset;
};
bool Dispatch(VkCommandBuffer cmd, const Frame& f);   // false also drops that major from Has()

}} // namespace VK::FsrDll
