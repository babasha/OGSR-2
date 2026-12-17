// xrRenderVulkan - Vulkan renderer for X-Ray Engine
// Copyright (c) 2024-2026 Egor Babushkin (https://github.com/babasha)
//
// Original work, "declared otherwise" per the root LICENSE.md. Non-commercial
// use only (per the X-Ray Engine license); redistribution in source or binary
// form must keep this notice and credit the author in-game (credits or splash).

#pragma once
#include "vk_rt_scene.h"
#include "vk_rt_world.h"
#include "vk_descriptors.h"
#include "vk_command_buffer.h"
#include "vk_shaders.h"
#include "vk_render_view.h"
#include "HW_Vulkan.h"

extern int ps_r_rt_reflections;

namespace VK {
// Each pass owns its own frame slots. Sets 0/1 and the push range stay
// compatible with the raster pipeline, including when a variant fails.
struct ReflectionPass {
    static constexpr u32 count = CVulkanCommandManager::FRAMES_IN_FLIGHT;
    VkDescriptorSetLayout scene = {};
    VkDescriptorPool pool = {};
    VkDescriptorSet sets[count] = {};
    VkPipelineLayout layout = {};
    VkShaderModule fs = {};
    VkPipeline pipes[3] = {};
    VkPushConstantRange push = {};
    bool failed = false;

    bool Prepare(VkCommandBuffer cmd, VkDescriptorSetLayout local, VkDescriptorSetLayout env, const char* shader, const char* scalar = nullptr)
    {
        if (failed || !env || !RTScene::Ready()) return false;
        const auto tlas = RTScene::TLAS();
        const VkBuffer buffers[] = { RTScene::VertexBuffer(), RTScene::MaterialBuffer(), RTScene::AlbedoBuffer() };
        if (!tlas || !buffers[0] || !buffers[1] || !buffers[2]) return false;
        if (RTScene::Coverage() - RV().vCameraPosition.distance_to(RTScene::Anchor()) < 8.f) return false;
        if (!layout) {
            failed = true;
            const auto textures = RTWorld::TexSetLayout();
            VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
            VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            props.pNext = &sg;
            vkGetPhysicalDeviceProperties2(VulkanHW.m_PhysicalDevice, &props);
            constexpr auto ops = VK_SUBGROUP_FEATURE_QUAD_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT;
            if (!(sg.supportedStages & VK_SHADER_STAGE_FRAGMENT_BIT) || (sg.supportedOperations & ops) != ops)
                shader = scalar ? scalar : !strcmp(shader, "water_rt.frag.spv") ? "water_rt_scalar.frag.spv" : "tonemap_rt_scalar.frag.spv";
            if (!textures || !(fs = g_ShaderManager->Load(shader))) return false;
            if (!MakeDescriptorSets({VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, count, scene, pool, sets,
                VK_SHADER_STAGE_FRAGMENT_BIT, "Reflections")) return false;
            const VkDescriptorSetLayout layouts[] = {local, env, scene, textures};
            VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
            ci.setLayoutCount = 4;
            ci.pSetLayouts = layouts;
            ci.pushConstantRangeCount = 1;
            ci.pPushConstantRanges = &push;
            if (vkCreatePipelineLayout(VulkanHW.m_Device, &ci, nullptr, &layout) != VK_SUCCESS) return false;
            failed = false;
            Msg("[VK Reflections] ready: %s", shader);
        }
        const auto tex = RTWorld::TexSet();
        if (!tex) return false;
        const u32 slot = CommandManager.GetCurrentFrame() % count;
        VkWriteDescriptorSetAccelerationStructureKHR as{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        as.accelerationStructureCount = 1;
        as.pAccelerationStructures = &tlas;
        VkDescriptorBufferInfo info[3]{};
        VkWriteDescriptorSet writes[4]{};
        for (u32 i = 0; i < 4; ++i) {
            auto& w = writes[i];
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = sets[slot];
            w.dstBinding = i;
            w.descriptorCount = 1;
            if (i == 0) {
                w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
                w.pNext = &as;
            } else {
                info[i-1] = {buffers[i-1], 0, VK_WHOLE_SIZE};
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w.pBufferInfo = &info[i-1];
            }
        }
        vkUpdateDescriptorSets(VulkanHW.m_Device, 4, writes, 0, nullptr);
        const VkDescriptorSet extra[] = {sets[slot], tex};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 2, extra, 0, nullptr);
        return true;
    }

    void Destroy()
    {
        for (auto p : pipes) if (p) vkDestroyPipeline(VulkanHW.m_Device, p, nullptr);
        if (layout) vkDestroyPipelineLayout(VulkanHW.m_Device, layout, nullptr);
        if (pool) vkDestroyDescriptorPool(VulkanHW.m_Device, pool, nullptr);
        if (scene) vkDestroyDescriptorSetLayout(VulkanHW.m_Device, scene, nullptr);
        *this = ReflectionPass{};
    }
};
}
