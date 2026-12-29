// xrRenderVulkan — AMD's upscaler from amd_fidelityfx_loader_vk.dll. See vk_fsr_dll.h.
#include "stdafx.h"
#include "vk_fsr_dll.h"

#ifndef _WIN32
namespace VK { namespace FsrDll {
bool Load() { return false; }
void Unload() {}
bool Has(u32) { return false; }
bool Create(u32, u32, u32, bool) { return false; }
void Destroy() {}
u64  MemoryBytes() { return 0; }
bool Dispatch(VkCommandBuffer, const Frame&) { return false; }
}} // namespace VK::FsrDll
#else

#include "HW_Vulkan.h"
#ifndef PLATFORM_WINDOWS
#define PLATFORM_WINDOWS   // ffx_api_loader.h picks GetProcAddress by it
#endif
#include "../../../3rd_party/Src/FFX_API/api/include/ffx_api_loader.h"
#include "../../../3rd_party/Src/FFX_API/api/include/vk/ffx_api_vk.h"
#include "../../../3rd_party/Src/FFX_API/upscalers/include/ffx_upscale.h"

namespace VK { namespace FsrDll {

namespace {

HMODULE      s_module = nullptr;
ffxFunctions s_api    = {};
ffxContext   s_ctx    = nullptr;
u32          s_ctxMajor = 0;
u64          s_id[2]  = {};   // provider version id for FSR 3.x / 4.x, 0 = not offered

u32 Slot(u32 major) { return major == 4 ? 1u : 0u; }

VkDeviceContext DeviceContext()
{
    return { VulkanHW.m_Device, VulkanHW.m_PhysicalDevice, vkGetDeviceProcAddr };
}

void OnMessage(uint32_t type, const wchar_t* message)
{
    if (!message) return;
    char buf[1024];
    const size_t n = wcstombs(buf, message, sizeof(buf) - 1);
    buf[(n == (size_t)-1) ? 0 : n] = 0;
    Msg("%s[VK FSR DLL] %s", type == FFX_API_MESSAGE_TYPE_ERROR ? "!" : "~", buf);
}

void Drop(u32 major, const char* why, ffxReturnCode_t rc)
{
    s_id[Slot(major)] = 0;
    Msg("![VK FSR DLL] FSR %u from the DLL %s (%u) - not offered again this run", major, why, (unsigned)rc);
}

// The newest 3.x and 4.x the DLL lists for this device.
bool ReadVersions()
{
    VkDeviceContext device = DeviceContext();
    uint64_t count = 0;
    ffxQueryDescGetVersions q{};
    q.header.type    = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    q.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    q.device         = &device;
    q.outputCount    = &count;
    if (s_api.Query(nullptr, &q.header) != FFX_API_RETURN_OK || count == 0) return false;

    uint64_t    ids[16]{};
    const char* names[16]{};
    count = _min<uint64_t>(count, 16);
    q.versionIds   = ids;
    q.versionNames = names;
    if (s_api.Query(nullptr, &q.header) != FFX_API_RETURN_OK) return false;

    int best[2] = { -1, -1 };   // minor*100 + patch
    for (uint64_t i = 0; i < count; ++i)
    {
        unsigned major = 0, minor = 0, patch = 0;
        if (!names[i] || sscanf_s(names[i], "%u.%u.%u", &major, &minor, &patch) < 1) continue;
        Msg("[VK FSR DLL] offers upscaler %s", names[i]);
        const int rank = int(minor * 100 + patch);
        if ((major == 3 || major == 4) && rank > best[Slot(major)]) { best[Slot(major)] = rank; s_id[Slot(major)] = ids[i]; }
    }
    return s_id[0] != 0 || s_id[1] != 0;
}

} // anonymous namespace

bool Load()
{
    if (s_module) return true;

    wchar_t path[MAX_PATH]{};
    const DWORD n = GetModuleFileNameW(nullptr, path, MAX_PATH);
    wchar_t* slash = (n && n < MAX_PATH) ? wcsrchr(path, L'\\') : nullptr;
    if (!slash || wcscpy_s(slash + 1, MAX_PATH - (slash + 1 - path), L"amd_fidelityfx_loader_vk.dll") != 0) return false;

    // Full path: only the DLL next to the exe, never one found on the search path.
    s_module = LoadLibraryExW(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!s_module)
    {
        const DWORD err = GetLastError();
        if (GetFileAttributesW(path) == INVALID_FILE_ATTRIBUTES)
            Msg("[VK FSR DLL] no amd_fidelityfx_loader_vk.dll next to the exe - using the built-in FSR");
        else
            Msg("![VK FSR DLL] amd_fidelityfx_loader_vk.dll does not load (error %lu) - using the built-in FSR", err);
        return false;
    }
    ffxLoadFunctions(&s_api, s_module);
    if (!s_api.CreateContext || !s_api.DestroyContext || !s_api.Query || !s_api.Dispatch || !ReadVersions())
    {
        Msg("![VK FSR DLL] the DLL offers no upscaler here - using the built-in FSR");
        Unload();
        return false;
    }
    // A listed FSR 4 is a promise; a created context is the proof the menu is built on.
    if (s_id[1] && Create(4, 640, 360, false)) Destroy();
    return Has(3) || Has(4);
}

void Unload()
{
    Destroy();
    if (s_module) FreeLibrary(s_module);
    s_module = nullptr;
    s_api = {};
    s_id[0] = s_id[1] = 0;
}

bool Has(u32 major) { return s_id[Slot(major)] != 0; }

bool Create(u32 major, u32 displayW, u32 displayH, bool debugCheck)
{
    Destroy();
    if (!s_module || !Has(major)) return false;

    ffxOverrideVersion version{};
    version.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
    version.versionId   = s_id[Slot(major)];

    ffxCreateBackendVKDesc backend{};
    backend.header.type   = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    backend.header.pNext  = &version.header;
    backend.deviceContext = DeviceContext();

    ffxCreateContextDescUpscaleVersion api{};
    api.header.type  = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION;
    api.header.pNext = &backend.header;
    api.version      = FFX_UPSCALER_VERSION;

    ffxCreateContextDescUpscale desc{};
    desc.header.type  = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    desc.header.pNext = &api.header;
    // The same claims about our buffers as the built-in context (vk_fsr.cpp).
    desc.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE | FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION;
    if (debugCheck) desc.flags |= FFX_UPSCALE_ENABLE_DEBUG_CHECKING;
    desc.maxRenderSize  = { displayW, displayH };
    desc.maxUpscaleSize = { displayW, displayH };
    desc.fpMessage      = OnMessage;

    ffxReturnCode_t rc = s_api.CreateContext(&s_ctx, &desc.header, nullptr);
    if (rc != FFX_API_RETURN_OK) { s_ctx = nullptr; Drop(major, "could not be created", rc); return false; }

    ffxQueryGetProviderVersion got{};
    got.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    rc = s_api.Query(&s_ctx, &got.header);
    unsigned gotMajor = 0;
    if (rc == FFX_API_RETURN_OK && got.versionName) sscanf_s(got.versionName, "%u", &gotMajor);
    // A silent stand-in (FSR 3 handed out under the FSR 4 name) is a refusal.
    if (gotMajor != major) { Destroy(); Drop(major, "was replaced by another version", rc); return false; }

    s_ctxMajor = major;
    Msg("[VK FSR DLL] upscaler %s ready, max %ux%u, VRAM %.1f MB", got.versionName, displayW, displayH,
        double(MemoryBytes()) / (1024.0 * 1024.0));
    return true;
}

void Destroy()
{
    if (s_ctx) s_api.DestroyContext(&s_ctx, nullptr);
    s_ctx = nullptr;
    s_ctxMajor = 0;
}

u64 MemoryBytes()
{
    if (!s_ctx) return 0;
    FfxApiEffectMemoryUsage usage{};
    ffxQueryDescUpscaleGetGPUMemoryUsage q{};
    q.header.type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE;
    q.gpuMemoryUsageUpscaler = &usage;
    return s_api.Query(&s_ctx, &q.header) == FFX_API_RETURN_OK ? usage.totalUsageInBytes : 0;
}

bool Dispatch(VkCommandBuffer cmd, const Frame& f)
{
    if (!s_ctx) return false;

    // UNORDERED_ACCESS is GENERAL in the VK backend, and resources are handed back in the
    // state they arrived in (the seam contract of vk_fsr.h).
    auto wrap = [](const Image& i, VkImageUsageFlags usage) -> FfxApiResource {
        VkImageCreateInfo ci{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        ci.imageType   = VK_IMAGE_TYPE_2D;
        ci.format      = i.format;
        ci.extent      = { i.width, i.height, 1 };
        ci.mipLevels   = 1;
        ci.arrayLayers = 1;
        ci.samples     = VK_SAMPLE_COUNT_1_BIT;
        ci.usage       = usage;
        return ffxApiGetResourceVK((void*)i.image, ffxApiGetImageResourceDescriptionVK(i.image, ci, 0),
                                   FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
    };

    ffxDispatchDescUpscale d{};
    d.header.type   = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    d.commandList   = cmd;
    d.color         = wrap(f.color, 0);
    d.depth         = wrap(f.depth, 0);
    d.motionVectors = wrap(f.motion, 0);
    d.output        = wrap(f.output, VK_IMAGE_USAGE_STORAGE_BIT);
    d.jitterOffset      = { f.jitterX, f.jitterY };
    d.motionVectorScale = { float(f.color.width), float(f.color.height) };   // MVs are in UV
    d.renderSize        = { f.color.width, f.color.height };
    d.upscaleSize       = { f.output.width, f.output.height };
    d.enableSharpening  = f.sharpness > 0.001f;
    d.sharpness         = f.sharpness;
    d.frameTimeDelta    = f.frameMs;
    d.preExposure       = 1.0f;
    d.reset             = f.reset;
    d.cameraNear        = f.cameraNear;
    d.cameraFar         = f.cameraFar;
    d.cameraFovAngleVertical  = f.fovY;
    d.viewSpaceToMetersFactor = 1.0f;

    const ffxReturnCode_t rc = s_api.Dispatch(&s_ctx, &d.header);
    if (rc != FFX_API_RETURN_OK) { Drop(s_ctxMajor, "failed to dispatch", rc); return false; }
    return true;
}

}} // namespace VK::FsrDll

#endif // _WIN32
