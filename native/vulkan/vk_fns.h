// Vulkan function table (ARCHITECTURE 5.3): the global, instance and device
// functions VkBackend calls, loaded at run time from vulkan-1.dll /
// libvulkan.so.1 (no SDK at build time).
//
// Input: vkGetInstanceProcAddr from the loader, then the VkInstance and
// VkDevice of one backend. Output: one VkFns per VkBackend. Device functions
// are valid only for the device they were loaded for, so every backend owns
// its table (the language model and a vision encoder each open a device in
// the same process). Leaves to others: loading (VkBackend::LoadLoader,
// CreateDevice), handles and their lifetime.
//
// Extending: a new Vulkan call is one X(name) line in the list for its level
// (global, instance or device); it is then fns_.name in VkBackend.

#pragma once

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>

namespace odana::vulkan {

#define VK_GLOBAL_FUNCS(X) X(vkCreateInstance)

#define VK_INSTANCE_FUNCS(X)                  \
  X(vkDestroyInstance)                        \
  X(vkEnumeratePhysicalDevices)               \
  X(vkEnumerateDeviceExtensionProperties)     \
  X(vkGetPhysicalDeviceProperties)            \
  X(vkGetPhysicalDeviceProperties2)           \
  X(vkGetPhysicalDeviceFeatures2)             \
  X(vkGetPhysicalDeviceMemoryProperties)      \
  X(vkGetPhysicalDeviceMemoryProperties2)     \
  X(vkGetPhysicalDeviceQueueFamilyProperties) \
  X(vkGetPhysicalDeviceFormatProperties)      \
  X(vkCreateDevice)                           \
  X(vkGetDeviceProcAddr)

#define VK_DEVICE_FUNCS(X)         \
  X(vkDestroyDevice)               \
  X(vkGetDeviceQueue)              \
  X(vkCreateBuffer)                \
  X(vkDestroyBuffer)               \
  X(vkGetBufferMemoryRequirements) \
  X(vkAllocateMemory)              \
  X(vkFreeMemory)                  \
  X(vkBindBufferMemory)            \
  X(vkMapMemory)                   \
  X(vkUnmapMemory)                 \
  X(vkCreateShaderModule)          \
  X(vkDestroyShaderModule)         \
  X(vkCreateDescriptorSetLayout)   \
  X(vkDestroyDescriptorSetLayout)  \
  X(vkCreatePipelineLayout)        \
  X(vkDestroyPipelineLayout)       \
  X(vkCreateComputePipelines)      \
  X(vkDestroyPipeline)             \
  X(vkCreateDescriptorPool)        \
  X(vkDestroyDescriptorPool)       \
  X(vkResetDescriptorPool)         \
  X(vkAllocateDescriptorSets)      \
  X(vkUpdateDescriptorSets)        \
  X(vkCreateCommandPool)           \
  X(vkDestroyCommandPool)          \
  X(vkResetCommandPool)            \
  X(vkAllocateCommandBuffers)      \
  X(vkBeginCommandBuffer)          \
  X(vkEndCommandBuffer)            \
  X(vkCmdBindPipeline)             \
  X(vkCmdBindDescriptorSets)       \
  X(vkCmdPushConstants)            \
  X(vkCmdDispatch)                 \
  X(vkCmdCopyBuffer)               \
  X(vkCmdFillBuffer)               \
  X(vkCmdPipelineBarrier)          \
  X(vkCreateFence)                 \
  X(vkDestroyFence)                \
  X(vkResetFences)                 \
  X(vkWaitForFences)               \
  X(vkQueueSubmit)                 \
  X(vkDeviceWaitIdle)              \
  X(vkCreateQueryPool)             \
  X(vkDestroyQueryPool)            \
  X(vkCmdResetQueryPool)           \
  X(vkCmdWriteTimestamp)           \
  X(vkGetQueryPoolResults)

struct VkFns {
  PFN_vkGetInstanceProcAddr get_instance_proc = nullptr;
#define DECL(fn) PFN_##fn fn = nullptr;
  VK_GLOBAL_FUNCS(DECL)
  VK_INSTANCE_FUNCS(DECL)
  VK_DEVICE_FUNCS(DECL)
#undef DECL
};

}  // namespace odana::vulkan
