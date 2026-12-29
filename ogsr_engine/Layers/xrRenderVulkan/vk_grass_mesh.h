#pragma once
// Preview has the same lifetime as the one loaded detail field. GMS1 data
// follows the regular type/habitat records. The extra indirect commands
// follow (and never alias) the ordinary draw-indexed array.
extern int ps_r_grass_mesh, ps_r_grass_transport;
namespace VK {
extern bool reliefMeshEnabled;
namespace GrassMesh {
inline u32 first[GPU_MAX_OBJ_TYPES]{}, groups[GPU_MAX_OBJ_TYPES]{};
inline PFN_vkCmdDrawMeshTasksIndirectEXT draw{};
inline VkPipeline color{}, depth{}, noWrite{};
inline constexpr u32 base = GPU_MAX_OBJ_TYPES * sizeof(VkDrawIndexedIndirectCommand);
inline constexpr u32 stride = sizeof(VkDrawMeshTasksIndirectCommandEXT);
inline VkShaderStageFlags stage() { return draw ? VK_SHADER_STAGE_MESH_BIT_EXT : 0; }
inline VkPipelineStageFlags sync() { return draw ? VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT : 0; }
inline bool active() { return draw && color && ps_r_grass_mesh && !ps_r_grass_transport; }
}
}
