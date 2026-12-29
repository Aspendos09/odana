// Vulkan backend core (see vk_backend.h, ARCHITECTURE 5.3): loading the
// loader, instance and device selection, memory and buffers (ReBAR or
// staging), command recording and submission, descriptor sets, tensors
// (Allocate, Upload, Read, Argmax) and the per-kernel profile.
//
// Input: a GGUF file and its tensor bytes (Init); Backend calls. Output:
// device tensors and host reads. Leaves to others: pipelines
// (vk_pipelines.cpp), model operations (vk_ops.cpp, vk_vision_ops.cpp) and
// ceiling measurement (vk_roofline.cpp).
//
// Extending: a new buffer kind is a CreateBuffer call with its usage and
// memory flags; a new device feature is read in CreateDevice and kept as a
// member flag.

#include "vulkan/vk_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "vulkan/vk_internal.h"
#include "quants/dequant.h"

namespace odana::vulkan {

using namespace internal;

// ---- RAII owners ------------------------------------------------------------

bool ScopedDynLib::Open(const char* name) {
  Reset();
#ifdef _WIN32
  handle_ = reinterpret_cast<uintptr_t>(LoadLibraryA(name));
#else
  handle_ = reinterpret_cast<uintptr_t>(dlopen(name, RTLD_NOW | RTLD_LOCAL));
#endif
  return handle_ != 0;
}

uintptr_t ScopedDynLib::Symbol(const char* name) const {
  if (handle_ == 0) return 0;
#ifdef _WIN32
  return reinterpret_cast<uintptr_t>(
      GetProcAddress(reinterpret_cast<HMODULE>(handle_), name));
#else
  return reinterpret_cast<uintptr_t>(
      dlsym(reinterpret_cast<void*>(handle_), name));
#endif
}

void ScopedDynLib::Reset() {
  if (handle_ == 0) return;
#ifdef _WIN32
  FreeLibrary(reinterpret_cast<HMODULE>(handle_));
#else
  dlclose(reinterpret_cast<void*>(handle_));
#endif
  handle_ = 0;
}

void VkBufferAlloc::Unmap() {
  if (!mapped_.empty() && device_ != VK_NULL_HANDLE) {
    fns_->vkUnmapMemory(device_, memory_);
    mapped_ = {};
  }
}

void VkBufferAlloc::Reset() {
  if (device_ == VK_NULL_HANDLE) return;
  Unmap();
  if (handle_ != VK_NULL_HANDLE) {
    fns_->vkDestroyBuffer(device_, handle_, nullptr);
    handle_ = VK_NULL_HANDLE;
  }
  if (memory_ != VK_NULL_HANDLE) {
    fns_->vkFreeMemory(device_, memory_, nullptr);
    memory_ = VK_NULL_HANDLE;
  }
  size_ = 0;
  device_ = VK_NULL_HANDLE;
}

void VkPipelineObj::Reset() {
  if (device_ == VK_NULL_HANDLE) return;
  if (handle_ != VK_NULL_HANDLE) {
    fns_->vkDestroyPipeline(device_, handle_, nullptr);
    handle_ = VK_NULL_HANDLE;
  }
  if (layout_ != VK_NULL_HANDLE) {
    fns_->vkDestroyPipelineLayout(device_, layout_, nullptr);
    layout_ = VK_NULL_HANDLE;
  }
  if (set_layout_ != VK_NULL_HANDLE) {
    fns_->vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
    set_layout_ = VK_NULL_HANDLE;
  }
  device_ = VK_NULL_HANDLE;
}

// ---- VkBackend --------------------------------------------------------------

VkBackend::~VkBackend() {
  if (host_timing_.on && host_timing_.flushes > 0) {
    const double f = double(host_timing_.flushes);
    std::fprintf(stderr,
                 "[host timing: %llu flushes, %llu submits; per flush: record "
                 "%.1f us, submit %.1f us, fence wait %.1f us]\n",
                 (unsigned long long)host_timing_.flushes,
                 (unsigned long long)host_timing_.submits,
                 host_timing_.record_us / f, host_timing_.submit_us / f,
                 host_timing_.wait_us / f);
  }
  if (device_ != VK_NULL_HANDLE) {
    if (recording_) Flush();
    fns_.vkDeviceWaitIdle(device_);
    // Release RAII children before destroying the device.
    weights_.clear();
    tensors_.clear();
    staging_.Reset();
    readback_.Reset();
    norm_scratch_.Reset();
    attn_scratch_.Reset();
    gate_scratch_.Reset();
    q8_scratch_.Reset();
    q8_shadow_.Reset();
    v_scratch_.Reset();
    argmax_out_.Reset();
    device_tokens_.Reset();
    iq_grid_.Reset();
    ClearDescCache();
    ResetPipelines();
    for (VkFence f : fences_) {
      if (f != VK_NULL_HANDLE) fns_.vkDestroyFence(device_, f, nullptr);
    }
    if (query_pool_ != VK_NULL_HANDLE) {
      fns_.vkDestroyQueryPool(device_, query_pool_, nullptr);
    }
    if (desc_pool_ != VK_NULL_HANDLE) {
      fns_.vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
    }
    for (VkCommandPool pool : cmd_pools_) {
      if (pool != VK_NULL_HANDLE) {
        fns_.vkDestroyCommandPool(device_, pool, nullptr);
      }
    }
    fns_.vkDestroyDevice(device_, nullptr);
  }
  if (instance_ != VK_NULL_HANDLE) {
    fns_.vkDestroyInstance(instance_, nullptr);
  }
}

bool VkBackend::LoadLoader() {
#ifdef _WIN32
  if (!lib_.Open("vulkan-1.dll")) return false;
#else
  if (!lib_.Open("libvulkan.so.1") && !lib_.Open("libvulkan.so")) return false;
#endif
  fns_.get_instance_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
      lib_.Symbol("vkGetInstanceProcAddr"));
  if (!fns_.get_instance_proc) return false;
#define LOAD_GLOBAL(fn)                                                        \
  fns_.fn =                                                                    \
      reinterpret_cast<PFN_##fn>(fns_.get_instance_proc(VK_NULL_HANDLE, #fn)); \
  if (!fns_.fn) return false;
  VK_GLOBAL_FUNCS(LOAD_GLOBAL)
#undef LOAD_GLOBAL
  return true;
}

bool VkBackend::CreateDevice() {
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "odana";
  app.apiVersion = VK_API_VERSION_1_1;

  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  if (fns_.vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
    return false;
  }
#define LOAD_INST(fn)                                                     \
  fns_.fn =                                                               \
      reinterpret_cast<PFN_##fn>(fns_.get_instance_proc(instance_, #fn)); \
  if (!fns_.fn) return false;
  VK_INSTANCE_FUNCS(LOAD_INST)
#undef LOAD_INST

  uint32_t count = kMaxDevices;
  std::array<VkPhysicalDevice, kMaxDevices> devs{};
  const VkResult enum_res =
      fns_.vkEnumeratePhysicalDevices(instance_, &count, devs.data());
  if ((enum_res != VK_SUCCESS && enum_res != VK_INCOMPLETE) || count == 0) {
    return false;
  }

  const char* want_env = std::getenv("ODANA_VK_DEVICE");
  const bool want_cpu = want_env && std::strcmp(want_env, "cpu") == 0;
  int best_score = -1;
  bool is_cpu_dev = false;
  for (uint32_t i = 0; i < count; ++i) {
    VkPhysicalDeviceProperties props{};
    fns_.vkGetPhysicalDeviceProperties(devs[i], &props);
    if (props.apiVersion < VK_API_VERSION_1_1) continue;
    int score = 0;
    if (want_cpu) {
      score = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) ? 100 : -1;
    } else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
      score = 100;
    } else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
      score = 50;
    } else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
      score = 10;
    }
    if (score > best_score) {
      best_score = score;
      phys_ = devs[i];
      device_name_ = props.deviceName;
      driver_version_ = std::to_string(props.driverVersion);
      timestamp_period_ns_ = props.limits.timestampPeriod;
      is_cpu_dev = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
      facts_.vendor_id = props.vendorID;
      facts_.device_id = props.deviceID;
      facts_.max_workgroup_threads =
          props.limits.maxComputeWorkGroupInvocations;
      facts_.max_shared_bytes = props.limits.maxComputeSharedMemorySize;
    }
  }
  if (phys_ == VK_NULL_HANDLE) return false;

  VkPhysicalDeviceSubgroupProperties sg_props{};
  sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
  VkPhysicalDeviceProperties2 props2{};
  props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  props2.pNext = &sg_props;
  fns_.vkGetPhysicalDeviceProperties2(phys_, &props2);
  subgroup_size_ = sg_props.subgroupSize;

  fns_.vkGetPhysicalDeviceMemoryProperties(phys_, &mem_props_);
  const VkMemoryPropertyFlags rebar_flags =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
    const auto& mt = mem_props_.memoryTypes[i];
    if ((mt.propertyFlags & rebar_flags) == rebar_flags &&
        mem_props_.memoryHeaps[mt.heapIndex].size > kRebarThresholdBytes) {
      rebar_active_ = true;
    }
  }

  uint32_t qcount = kMaxQueueFamilies;
  std::array<VkQueueFamilyProperties, kMaxQueueFamilies> qprops{};
  fns_.vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qcount, qprops.data());
  bool found_q = false;
  facts_.sdma_queues = 0;
  facts_.async_compute_queues = 0;
  for (uint32_t i = 0; i < qcount; ++i) {
    const VkQueueFlags flags = qprops[i].queueFlags;
    if (!found_q && (flags & VK_QUEUE_COMPUTE_BIT)) {
      queue_family_ = i;
      found_q = true;
    }
    if ((flags & VK_QUEUE_TRANSFER_BIT) &&
        !(flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
      facts_.sdma_queues += qprops[i].queueCount;
    }
    if ((flags & VK_QUEUE_COMPUTE_BIT) && !(flags & VK_QUEUE_GRAPHICS_BIT)) {
      facts_.async_compute_queues += qprops[i].queueCount;
    }
  }
  if (!found_q) return false;

  if (fns_.vkGetPhysicalDeviceFormatProperties != nullptr) {
    VkFormatProperties fp{};
    fns_.vkGetPhysicalDeviceFormatProperties(phys_, VK_FORMAT_R8G8B8A8_SNORM,
                                             &fp);
    facts_.tmu_rgba8_snorm =
        (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    fp = {};
    fns_.vkGetPhysicalDeviceFormatProperties(phys_, VK_FORMAT_BC4_SNORM_BLOCK,
                                             &fp);
    facts_.tmu_bc4_snorm =
        (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
  }

  is_cpu_device_ = is_cpu_dev;

  // Probe optional VK_KHR_shader_integer_dot_product (DP4A) for Q8_1 decode.
  uint32_t ext_count = 0;
  fns_.vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count,
                                            nullptr);
  std::vector<VkExtensionProperties> exts(ext_count);
  if (ext_count > 0) {
    fns_.vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ext_count,
                                              exts.data());
  }
  bool ext_int_dot = false;
  bool ext_fp16 = false;
  bool ext_exec_props = false;
  bool ext_sg_size = false;
  for (const auto& e : exts) {
    if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) ==
        0) {
      has_memory_budget_ = true;
    }
    if (std::strcmp(e.extensionName,
                    VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0) {
      ext_sg_size = true;
    }
    if (std::strcmp(e.extensionName,
                    VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) ==
        0) {
      ext_exec_props = true;
    }
    if (std::strcmp(e.extensionName,
                    VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) == 0) {
      ext_int_dot = true;
    } else if (std::strcmp(e.extensionName,
                           VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) == 0) {
      ext_fp16 = true;
    }
  }
  VkPhysicalDeviceShaderIntegerDotProductFeatures dot_feat{};
  dot_feat.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
  VkPhysicalDeviceShaderFloat16Int8Features f16_feat{};
  f16_feat.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
  const char* fast_env = std::getenv("ODANA_VK_FAST");
  if (fast_env && std::strcmp(fast_env, "1") == 0) fast_math_ = true;
  const char* kv_q8_env = std::getenv("ODANA_KV_Q8");
  // ODANA_KV_Q8 wins (1 on, anything else off); unset, the model's default.
  kv_q8_ = fast_math_ && (kv_q8_env ? std::strcmp(kv_q8_env, "1") == 0
                                    : kv_q8_default_);
  const char* kv_turbo_env = std::getenv("ODANA_KV_TURBO");
  kv_turbo_mode_ = 0;
  if (fast_math_ && kv_turbo_env) {
    if (std::strcmp(kv_turbo_env, "d4") == 0) kv_turbo_mode_ = 3;
    else if (std::strcmp(kv_turbo_env, "all") == 0) kv_turbo_mode_ = 2;
    else if (std::strcmp(kv_turbo_env, "1") == 0) kv_turbo_mode_ = 1;
  }
  if (fast_math_ && (ext_int_dot || ext_fp16)) {
    VkPhysicalDeviceFeatures2 feats2{};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    void** tail = &feats2.pNext;
    if (ext_int_dot) {
      *tail = &dot_feat;
      tail = &dot_feat.pNext;
    }
    if (ext_fp16) {
      *tail = &f16_feat;
      tail = &f16_feat.pNext;
    }
    fns_.vkGetPhysicalDeviceFeatures2(phys_, &feats2);
    // ODANA_VK_NO_INT_DOT=1 turns DP4A off (tests of the FP16 kernels, which
    // run only without DP4A since the int8 MMQ GEMM takes priority).
    const char* no_int_dot = std::getenv("ODANA_VK_NO_INT_DOT");
    const bool allow_int_dot =
        !(no_int_dot && std::strcmp(no_int_dot, "1") == 0);
    has_int_dot_ = allow_int_dot && ext_int_dot &&
                   (dot_feat.shaderIntegerDotProduct == VK_TRUE);
    // FP16 kernels are off on CPU devices (no speed gain there); tests turn
    // them on with ODANA_VK_FORCE_FP16=1 so Lavapipe checks their results.
    const char* force_fp16 = std::getenv("ODANA_VK_FORCE_FP16");
    const bool allow_fp16 =
        !is_cpu_dev || (force_fp16 && std::strcmp(force_fp16, "1") == 0);
    has_fp16_ = allow_fp16 && ext_fp16 && (f16_feat.shaderFloat16 == VK_TRUE);
  }

  const float prio = 1.0f;
  VkDeviceQueueCreateInfo qci{};
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = queue_family_;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;

  std::array<const char*, 5> dev_exts{};
  uint32_t dev_ext_count = 0;
  VkDeviceCreateInfo dci{};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dot_feat.pNext = nullptr;
  f16_feat.pNext = nullptr;
  void** dci_tail = const_cast<void**>(&dci.pNext);
  if (has_int_dot_) {
    dev_exts[dev_ext_count++] =
        VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
    *dci_tail = &dot_feat;
    dci_tail = &dot_feat.pNext;
  }
  if (has_fp16_) {
    dev_exts[dev_ext_count++] = VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME;
    *dci_tail = &f16_feat;
    dci_tail = &f16_feat.pNext;
  }
  // Register and occupancy statistics of every pipeline, for kernel tuning
  // (ODANA_VK_PIPELINE_STATS=1; ARCHITECTURE 5.3.1).
  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exec_feat{};
  exec_feat.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
  const char* stats_env = std::getenv("ODANA_VK_PIPELINE_STATS");
  if (ext_exec_props && stats_env && std::strcmp(stats_env, "1") == 0) {
    exec_feat.pipelineExecutableInfo = VK_TRUE;
    dev_exts[dev_ext_count++] =
        VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
    *dci_tail = &exec_feat;
    dci_tail = &exec_feat.pNext;
    pipeline_stats_ = true;
  }
  // Required subgroup size for chosen pipelines (VK_EXT_subgroup_size_control):
  // the MMQ GEMM is tuned for wave32 on RDNA (ARCHITECTURE 5.3.2).
  VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sg_feat{};
  sg_feat.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
  if (ext_sg_size) {
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sg_size_props{};
    sg_size_props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sg_size_props;
    fns_.vkGetPhysicalDeviceProperties2(phys_, &p2);
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &sg_feat;
    fns_.vkGetPhysicalDeviceFeatures2(phys_, &f2);
    sg_feat.pNext = nullptr;
    if (sg_feat.subgroupSizeControl == VK_TRUE &&
        (sg_size_props.requiredSubgroupSizeStages &
         VK_SHADER_STAGE_COMPUTE_BIT)) {
      min_subgroup_size_ = sg_size_props.minSubgroupSize;
      max_subgroup_size_ = sg_size_props.maxSubgroupSize;
      dev_exts[dev_ext_count++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
      *dci_tail = &sg_feat;
      dci_tail = &sg_feat.pNext;
    }
  }
  if (has_memory_budget_) {
    dev_exts[dev_ext_count++] = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
  }
  if (!ReadDeviceProfile(is_cpu_dev)) return false;
  dci.enabledExtensionCount = dev_ext_count;
  dci.ppEnabledExtensionNames = dev_ext_count > 0 ? dev_exts.data() : nullptr;
  if (fns_.vkCreateDevice(phys_, &dci, nullptr, &device_) != VK_SUCCESS) {
    return false;
  }
#define LOAD_DEV(fn)                                                      \
  fns_.fn =                                                               \
      reinterpret_cast<PFN_##fn>(fns_.vkGetDeviceProcAddr(device_, #fn)); \
  if (!fns_.fn) return false;
  VK_DEVICE_FUNCS(LOAD_DEV)
  if (pipeline_stats_) {
    get_exec_props_ =
        reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
            fns_.vkGetDeviceProcAddr(device_,
                                     "vkGetPipelineExecutablePropertiesKHR"));
    get_exec_stats_ =
        reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
            fns_.vkGetDeviceProcAddr(device_,
                                     "vkGetPipelineExecutableStatisticsKHR"));
    get_exec_ir_ =
        reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
            fns_.vkGetDeviceProcAddr(
                device_, "vkGetPipelineExecutableInternalRepresentationsKHR"));
    pipeline_stats_ = get_exec_props_ != nullptr && get_exec_stats_ != nullptr;
  }
#undef LOAD_DEV

  fns_.vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

  for (int i = 0; i < kCmdRing; ++i) {
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.queueFamilyIndex = queue_family_;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (fns_.vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pools_[i]) !=
        VK_SUCCESS) {
      return false;
    }
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pools_[i];
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (fns_.vkAllocateCommandBuffers(device_, &cbai, &cmds_[i]) !=
        VK_SUCCESS) {
      return false;
    }
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (fns_.vkCreateFence(device_, &fci, nullptr, &fences_[i]) != VK_SUCCESS) {
      return false;
    }
  }
  cmd_slot_ = 0;
  cmd_pool_ = cmd_pools_[0];
  cmd_ = cmds_[0];
  fence_ = fences_[0];
  if (const char* env = std::getenv("ODANA_VK_SUBMIT_EVERY")) {
    submit_every_ = uint32_t(std::max(0, std::atoi(env)));
  }
  if (const char* env = std::getenv("ODANA_VK_SUBMIT_FIRST")) {
    submit_first_ = uint32_t(std::max(0, std::atoi(env)));
  }
  if (const char* env = std::getenv("ODANA_VK_LAZY_BARRIER")) {
    lazy_barriers_ = std::strcmp(env, "0") != 0;
  }
  if (const char* env = std::getenv("ODANA_VK_HOST_TIMING")) {
    host_timing_.on = std::strcmp(env, "1") == 0;
  }
  tune_mode_ = ParseTuneMode(std::getenv("ODANA_TUNE"));
  perf_db_.enabled = (tune_mode_ != TuneMode::kOff);
  if (perf_db_.enabled) {
    perf_db_.LoadSystemDefaults();
    const std::string user_path = PerfDb::UserDbPath(device_name_);
    (void)perf_db_.LoadUserFile(user_path);
  }

  VkDescriptorPoolSize pool_size{};
  pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  pool_size.descriptorCount = kMaxStorageBufDescs;
  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = kMaxDescSets;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &pool_size;
  if (fns_.vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_) !=
      VK_SUCCESS) {
    return false;
  }

  VkQueryPoolCreateInfo qpci{};
  qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpci.queryCount = uint32_t(stamp_kinds_.size() * 2);
  if (fns_.vkCreateQueryPool(device_, &qpci, nullptr, &query_pool_) !=
      VK_SUCCESS) {
    query_pool_ = VK_NULL_HANDLE;
    profiling_ = false;
    std::fprintf(stderr, "vulkan: vkCreateQueryPool failed; profiling off\n");
  }
  return true;
}

uint32_t VkBackend::FindMemoryType(uint32_t type_bits,
                                   VkMemoryPropertyFlags want,
                                   VkMemoryPropertyFlags avoid) const {
  for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
    const VkMemoryPropertyFlags flags = mem_props_.memoryTypes[i].propertyFlags;
    if ((type_bits & (1u << i)) && (flags & want) == want &&
        (flags & avoid) == 0) {
      return i;
    }
  }
  return UINT32_MAX;
}

std::optional<VkBufferAlloc> VkBackend::CreateBuffer(
    VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
    bool map_memory, bool avoid_device_local) {
  const VkDeviceSize alloc_size = std::max<VkDeviceSize>(size, 16);
  VkBufferCreateInfo bci{};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = alloc_size;
  bci.usage = usage;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkBuffer handle = VK_NULL_HANDLE;
  if (fns_.vkCreateBuffer(device_, &bci, nullptr, &handle) != VK_SUCCESS) {
    return std::nullopt;
  }

  VkMemoryRequirements req{};
  fns_.vkGetBufferMemoryRequirements(device_, handle, &req);
  uint32_t mem_type =
      avoid_device_local
          ? FindMemoryType(req.memoryTypeBits, props,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
          : FindMemoryType(req.memoryTypeBits, props);
  if (mem_type == UINT32_MAX && avoid_device_local) {
    // Unified memory (Lavapipe, integrated GPUs): every host-visible type is
    // also device-local, and there is no VRAM to save.
    mem_type = FindMemoryType(req.memoryTypeBits, props);
  }
  if (mem_type == UINT32_MAX) {
    mem_type = FindMemoryType(req.memoryTypeBits,
                              props & ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  }
  if (mem_type == UINT32_MAX) {
    fns_.vkDestroyBuffer(device_, handle, nullptr);
    return std::nullopt;
  }

  VkMemoryAllocateInfo mai{};
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = mem_type;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  if (fns_.vkAllocateMemory(device_, &mai, nullptr, &memory) != VK_SUCCESS) {
    fns_.vkDestroyBuffer(device_, handle, nullptr);
    return std::nullopt;
  }
  if (fns_.vkBindBufferMemory(device_, handle, memory, 0) != VK_SUCCESS) {
    fns_.vkDestroyBuffer(device_, handle, nullptr);
    fns_.vkFreeMemory(device_, memory, nullptr);
    return std::nullopt;
  }

  std::span<std::byte> mapped{};
  if (map_memory) {
    void* raw = nullptr;
    if (fns_.vkMapMemory(device_, memory, 0, alloc_size, 0, &raw) !=
        VK_SUCCESS) {
      fns_.vkDestroyBuffer(device_, handle, nullptr);
      fns_.vkFreeMemory(device_, memory, nullptr);
      return std::nullopt;
    }
    mapped = {static_cast<std::byte*>(raw), size_t(alloc_size)};
  }
  return VkBufferAlloc(&fns_, device_, handle, memory, alloc_size, mapped);
}

bool VkBackend::EnsureStaging(VkDeviceSize size) {
  if (staging_.size() >= size && staging_.mapped().data() != nullptr) {
    return true;
  }
  if (recording_) Flush();
  auto buf = CreateBuffer(
      size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      true);
  if (buf) staging_ = std::move(*buf);
  return staging_.size() >= size && staging_.mapped().data() != nullptr;
}

void VkBackend::EnsureReadback(VkDeviceSize size) {
  if (readback_.size() >= size) return;
  if (recording_) Flush();
  constexpr VkMemoryPropertyFlags kMapped =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  // Cached first (fast CPU reads); any mapped coherent memory otherwise.
  auto buf = CreateBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          kMapped | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
  if (!buf) {
    buf = CreateBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kMapped, true);
  }
  if (buf) readback_ = std::move(*buf);
}

void VkBackend::EnsureScratchNorm(VkDeviceSize bytes) {
  if (norm_scratch_.size() >= bytes) return;
  // Recorded dispatches still bind the old buffer and descriptor sets: submit
  // them before both are released (a use-after-free otherwise; growth happens
  // once, on the first large batch).
  if (recording_) Flush();
  ClearDescCache();
  auto buf = CreateBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
  if (buf) norm_scratch_ = std::move(*buf);
}

void VkBackend::EnsureAttnScratch(VkDeviceSize bytes) {
  if (attn_scratch_.size() >= bytes) return;
  // Recorded dispatches still bind the old buffer and descriptor sets: submit
  // them before both are released (a use-after-free otherwise; growth happens
  // once, on the first large batch).
  if (recording_) Flush();
  ClearDescCache();
  auto buf = CreateBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
  if (buf) attn_scratch_ = std::move(*buf);
}

void VkBackend::EnsureGateScratch(VkDeviceSize bytes) {
  if (gate_scratch_.size() >= bytes) return;
  // Recorded dispatches still bind the old buffer and descriptor sets: submit
  // them before both are released (a use-after-free otherwise; growth happens
  // once, on the first large batch).
  if (recording_) Flush();
  ClearDescCache();
  auto buf = CreateBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
  if (buf) gate_scratch_ = std::move(*buf);
}

void VkBackend::EnsureQ8Scratch(VkDeviceSize bytes) {
  if (q8_scratch_.size() >= bytes) return;
  // Recorded dispatches still bind the old buffer and descriptor sets: submit
  // them before both are released (a use-after-free otherwise; growth happens
  // once, on the first large batch).
  if (recording_) Flush();
  ClearDescCache();
  auto buf = CreateBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
  if (buf) q8_scratch_ = std::move(*buf);
  q8_norm_cache_.valid = false;
}

void VkBackend::EnsureVScratch(VkDeviceSize bytes) {
  if (v_scratch_.size() >= bytes) return;
  // Recorded dispatches still bind the old buffer and descriptor sets: submit
  // them before both are released (a use-after-free otherwise; growth happens
  // once, on the first large batch).
  if (recording_) Flush();
  ClearDescCache();
  auto buf = CreateBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
  if (buf) v_scratch_ = std::move(*buf);
}

bool VkBackend::EnsureQ8Shadow(VkDeviceSize bytes) {
  if (q8_shadow_.size() >= bytes) return true;
  if (recording_) Flush();  // as in EnsureQ8Scratch
  ClearDescCache();
  auto buf = CreateBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
  if (buf) q8_shadow_ = std::move(*buf);
  q8_shadow_key_.valid = false;
  return q8_shadow_.size() >= bytes;
}

std::optional<VkBufferAlloc> VkBackend::UploadBytes(
    std::span<const std::byte> src) {
  const VkDeviceSize size = VkDeviceSize(src.size());
  const VkBufferUsageFlags usage =
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (rebar_active_) {
    const VkMemoryPropertyFlags props = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto dst = CreateBuffer(size, usage, props, true);
    if (!dst) return std::nullopt;
    std::memcpy(dst->mapped().data(), src.data(), src.size());
    dst->Unmap();
    return dst;
  }
  auto dst =
      CreateBuffer(size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
  if (!dst) return std::nullopt;
  if (!EnsureStaging(size)) return std::nullopt;
  std::memcpy(staging_.mapped().data(), src.data(), src.size());
  BeginCmd();
  const VkBufferCopy region{0, 0, size};
  fns_.vkCmdCopyBuffer(cmd_, staging_.handle(), dst->handle(), 1, &region);
  Flush();
  return dst;
}

bool VkBackend::ApplyDeviceTuning(const char* tune) {
  tuning_ = TuningFor(facts_);
  // Older name of the "wave" tunable, kept so existing scripts still work.
  if (const char* env = std::getenv("ODANA_VK_MMQ_SUBGROUP")) {
    tuning_.wave = uint32_t(std::atoi(env));
  }
  return ApplyTuneOverrides(tune, &tuning_);
}

bool VkBackend::ReadDeviceProfile(bool is_cpu_dev) {
  facts_.is_cpu = is_cpu_dev;
  facts_.subgroup_size = subgroup_size_;
  facts_.size_control = max_subgroup_size_ != 0;
  facts_.min_subgroup =
      facts_.size_control ? min_subgroup_size_ : subgroup_size_;
  facts_.max_subgroup =
      facts_.size_control ? max_subgroup_size_ : subgroup_size_;
  facts_.fp16 = has_fp16_;
  facts_.int_dot = has_int_dot_;
  const char* tune = std::getenv("ODANA_VK_TUNE");
  // Defaults for the device, then the overrides. A shared_limit below the
  // device's makes it a smaller device: the defaults are picked again for
  // that size, then the overrides applied again on top.
  bool tune_ok = ApplyDeviceTuning(tune);
  if (tune_ok && tuning_.shared_limit != 0 &&
      (facts_.max_shared_bytes == 0 ||
       tuning_.shared_limit < facts_.max_shared_bytes)) {
    facts_.max_shared_bytes = tuning_.shared_limit;
    tune_ok = ApplyDeviceTuning(tune);
  }
  if (!tune_ok) {
    tune_error_ =
        std::string("ODANA_VK_TUNE: unknown key or bad value in \"") + tune +
        "\" (keys: wave, element_threads, gemm_tile, mmq_threads, mmq_tm, "
        "mmq_tn, mulmm_tile, matvec_rows, fa_rows, shared_limit)";
    return false;
  }
  if (!TuningValid(tuning_, facts_)) {
    tune_error_ = "ODANA_VK_TUNE: element_threads must be a power of two in [" +
                  std::to_string(kMinElementThreads) + ", " +
                  std::to_string(facts_.max_workgroup_threads) +
                  "], gemm_tile a power of two in [" +
                  std::to_string(kMinGemmTile) + ", " +
                  std::to_string(kMaxGemmTile) +
                  "] (2 x tile threads and its shared memory within limits), "
                  "mmq_* see MmqTileValid (ARCHITECTURE 5.3.11)";
    return false;
  }
  return true;
}

std::string VkBackend::Init(const gguf::File& file, Bytes tensor_data,
                            bool fast_math, const PlaceWeights& place_weights) {
  tensor_infos_ = file.tensors;
  tensor_data_ = tensor_data;
  fast_math_ = fast_math;
  if (!LoadLoader())
    return "Vulkan loader (libvulkan / vulkan-1.dll) not found";
  if (!CreateDevice()) {
    return tune_error_.empty() ? "no Vulkan 1.1+ compute device available"
                               : tune_error_;
  }
  if (!CreatePipelines()) return "failed to create Vulkan compute pipelines";
  // CreatePipelines turns a feature group off when one of its kernels cannot
  // be built on this device; the profile reports what is really in use.
  facts_.fp16 = has_fp16_;
  facts_.int_dot = has_int_dot_;

  auto argmax =
      CreateBuffer(256 * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   (rebar_active_ ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0) |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   true);
  if (!argmax) return "failed to allocate argmax buffer";
  argmax_out_ = std::move(*argmax);
  auto tokens = CreateBuffer(
      kTokenRing * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      (rebar_active_ ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0) |
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      true);
  if (!tokens) return "failed to allocate the device token ring";
  device_tokens_ = std::move(*tokens);

  const std::vector<uint32_t> grid = IqGridWords();
  auto grid_buf = UploadBytes(std::as_bytes(std::span(grid)));
  if (!grid_buf) return "failed to upload i-quant grids";
  iq_grid_ = std::move(*grid_buf);

  // Placement once the device (and its free memory) is known.
  const std::vector<WeightPlace> places =
      place_weights ? place_weights(FreeDeviceBytes())
                    : std::vector<WeightPlace>{};
  if (!places.empty() && places.size() != file.tensors.size) {
    return "weight placement does not cover every tensor";
  }
  tensors_.clear();
  tensors_.reserve(128);
  tensors_.push_back({});  // id 0 is invalid sentinel
  weights_.resize(size_t(file.tensors.size));

  for (uint64_t i = 0; i < file.tensors.size; ++i) {
    const gguf::TensorInfo& ti = file.tensors[i];
    int64_t rows = 1;
    for (uint32_t d = 1; d < ti.n_dims; ++d) rows *= int64_t(ti.dims[d]);
    weights_[i].type = uint32_t(ti.type);
    weights_[i].cols = int64_t(ti.dims[0]);
    weights_[i].rows = rows;
    const WeightPlace place = places.empty() ? WeightPlace::kDevice : places[i];
    if (place == WeightPlace::kSkip) continue;
    const uint32_t type = uint32_t(ti.type);
    if (type != kGgmlF32 && type != kGgmlF16 && type != kGgmlQ4K &&
        type != kGgmlQ6K && type != kGgmlQ5K && type != kGgmlQ8_0 &&
        ExtraLinearSlot(type) < 0 && IqSlot(type) < 0 && MoeSlot(type) < 0 &&
        TernarySlot(type) < 0) {
      return "unsupported ggml tensor type on Vulkan: " +
             std::to_string(uint32_t(ti.type));
    }
    std::span<const std::byte> src{
        reinterpret_cast<const std::byte*>(tensor_data.data + ti.offset),
        size_t(ti.nbytes)};
    // F16 weights (small: conv kernels) are widened once so every kernel
    // that reads float weights reads them.
    std::vector<float> widened;
    if (type == kGgmlF16) {
      widened.resize(size_t(weights_[i].cols * rows));
      quants::Dequantize(type, tensor_data.data + ti.offset,
                         int64_t(widened.size()), widened.data());
      src = std::as_bytes(std::span(widened));
      weights_[i].type = kGgmlF32;
    }
    auto uploaded =
        place == WeightPlace::kHost ? UploadBytesHost(src) : UploadBytes(src);
    if (!uploaded) {
      return "failed to upload weight tensor " + std::to_string(i) +
             (place == WeightPlace::kHost ? " to host memory" : "");
    }
    weights_[i].buf = std::move(*uploaded);
  }
  return "";
}

int64_t VkBackend::FreeDeviceBytes() const {
  // The largest device-local heap is VRAM. With VK_EXT_memory_budget: its
  // budget minus what this process already uses there (other processes and
  // the desktop are inside the budget); else its size minus a desktop
  // reserve.
  constexpr int64_t kDesktopReserveBytes = int64_t(1) << 30;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
  budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  VkPhysicalDeviceMemoryProperties2 props{};
  props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
  props.pNext = has_memory_budget_ ? &budget : nullptr;
  fns_.vkGetPhysicalDeviceMemoryProperties2(phys_, &props);
  int64_t best = 0;
  for (uint32_t h = 0; h < props.memoryProperties.memoryHeapCount; ++h) {
    const VkMemoryHeap& heap = props.memoryProperties.memoryHeaps[h];
    if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) continue;
    const int64_t free_bytes =
        has_memory_budget_
            ? int64_t(budget.heapBudget[h]) - int64_t(budget.heapUsage[h])
            : int64_t(heap.size) - kDesktopReserveBytes;
    best = std::max(best, free_bytes);
  }
  return best;
}

std::optional<VkBufferAlloc> VkBackend::UploadBytesHost(
    std::span<const std::byte> src) {
  constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  auto dst = CreateBuffer(VkDeviceSize(src.size()),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHost, true,
                          /*avoid_device_local=*/true);
  if (!dst) return std::nullopt;
  std::memcpy(dst->mapped().data(), src.data(), src.size());
  dst->Unmap();
  return dst;
}

void VkBackend::EnableProfiling(bool enable) {
  profiling_ =
      enable && query_pool_ != VK_NULL_HANDLE && timestamp_period_ns_ > 0.0f;
  ResetProfile();
}

void VkBackend::ResetProfile() {
  profile_.clear();
  profile_wall_us_ = 0;
  host_timing_.record_us = 0;
  host_timing_.submit_us = 0;
  host_timing_.wait_us = 0;
  host_timing_.submits = 0;
  host_timing_.flushes = 0;
}

namespace {

constexpr double kBytesPerFloat = 4;

}  // namespace

VkBackend::Stamp VkBackend::MatmulStamp(const char* kernel,
                                        const backend::Weight& w,
                                        int64_t n) const {
  const double weight_bytes =
      double(quants::RowBytes(w.type, w.cols)) * double(w.rows);
  const double activations =
      double(n) * double(w.cols + w.rows) * kBytesPerFloat;
  return {kernel,
          ProfileKind::kMatmul,
          w.rows,
          w.cols,
          n,
          2.0 * double(n) * double(w.rows) * double(w.cols),
          weight_bytes + activations};
}

VkBackend::Stamp VkBackend::RowsStamp(const char* kernel, ProfileKind kind,
                                      int64_t n, int64_t cols) {
  // Read once and written once; arithmetic is negligible next to matmuls.
  return {
      kernel, kind, n, cols, n, 0.0, 2.0 * double(n * cols) * kBytesPerFloat};
}

VkBackend::Stamp VkBackend::SumStamps(Stamp a, const Stamp& b) {
  a.rows += b.rows;
  a.flops += b.flops;
  a.bytes += b.bytes - double(a.n * a.cols) * kBytesPerFloat;  // shared input
  return a;
}

VkBackend::Stamp VkBackend::QkvStamp(const char* kernel,
                                     const backend::Weight& wq,
                                     const backend::Weight& wk,
                                     const backend::Weight& wv, bool with_v,
                                     int64_t n) const {
  Stamp s = SumStamps(MatmulStamp(kernel, wq, n), MatmulStamp("", wk, n));
  return with_v ? SumStamps(s, MatmulStamp("", wv, n)) : s;
}

VkBackend::Stamp VkBackend::AttentionStamp(const char* kernel,
                                           const backend::AttentionShape& shape,
                                           int64_t n, int32_t first_position,
                                           int64_t kv_cols,
                                           double kv_bytes_per_elem) {
  // Query row r attends to first_position + r + 1 positions: QK and PV are
  // 2 FLOPs per multiply-add each. K and V are read at least once.
  const double pairs =
      double(n) * double(first_position) + double(n) * double(n + 1) / 2.0;
  const double flops =
      4.0 * double(shape.heads) * double(shape.head_dim) * pairs;
  const double kv_bytes =
      2.0 * double(first_position + n) * double(kv_cols) * kv_bytes_per_elem;
  const double qo_bytes =
      2.0 * double(n) * double(shape.heads * shape.head_dim) * kBytesPerFloat;
  return {kernel, ProfileKind::kAttention, shape.heads, shape.head_dim, n,
          flops,  kv_bytes + qo_bytes};
}

void VkBackend::PrintProfile(int steps) const {
  if (!profiling_ || steps <= 0 || profile_.empty()) return;
  std::vector<std::pair<ProfileKey, ProfileTotals>> rows(profile_.begin(),
                                                         profile_.end());
  std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
    return a.second.us > b.second.us;
  });
  double total_us = 0;
  for (const auto& [key, t] : rows) total_us += t.us;
  std::fprintf(
      stderr,
      "\n[Vulkan GPU time per step (avg of %d), GPU active = %.2f ms]\n"
      "%-20s %-9s %7s %6s %5s %6s %9s %6s %8s %8s\n",
      steps, total_us / (1000.0 * steps), "kernel", "kind", "rows", "cols", "n",
      "calls", "us/step", "share", "TFLOPS", "GB/s");
  for (const auto& [key, t] : rows) {
    const auto& [kernel, kind, r, c, n] = key;
    const double seconds = t.us * 1e-6;
    std::fprintf(
        stderr,
        "%-20s %-9s %7lld %6lld %5lld %6.1f %9.1f %5.1f%% %8.2f %8.1f\n",
        kernel.c_str(), KindName(int(kind)), (long long)r, (long long)c,
        (long long)n, double(t.calls) / steps, t.us / steps,
        total_us > 0 ? 100.0 * t.us / total_us : 0.0,
        seconds > 0 ? t.flops / seconds * 1e-12 : 0.0,
        seconds > 0 ? t.bytes / seconds * 1e-9 : 0.0);
  }
  std::fflush(stderr);
}

std::string VkBackend::ProfileCsv() const {
  std::string csv = "kernel,kind,rows,cols,n,calls,us,flops,bytes\n";
  char line[256];
  for (const auto& [key, t] : profile_) {
    const auto& [kernel, kind, r, c, n] = key;
    std::snprintf(line, sizeof(line),
                  "%s,%s,%lld,%lld,%lld,%llu,%.3f,%.0f,%.0f\n", kernel.c_str(),
                  KindName(int(kind)), (long long)r, (long long)c, (long long)n,
                  (unsigned long long)t.calls, t.us, t.flops, t.bytes);
    csv += line;
  }
  return csv;
}

void VkBackend::StampBegin(const Stamp& stamp) {
  if (!profiling_ || stamp_ops_ >= stamp_kinds_.size()) return;
  stamp_kinds_[stamp_ops_] = stamp;
  // Isolated kernel times (ARCHITECTURE 16.4): a TOP_OF_PIPE begin stamp is
  // written before the previous dispatch finishes, charging a small kernel
  // its predecessor's time (2026-12-17: a 64-row matvec showed 97 us).
  // A barrier, then a begin stamp written after all earlier work completed.
  EmitBarrier();
  fns_.vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                           query_pool_, stamp_ops_ * 2);
}

void VkBackend::StampEnd() {
  if (!profiling_ || stamp_ops_ >= stamp_kinds_.size()) return;
  fns_.vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                           query_pool_, stamp_ops_ * 2 + 1);
  ++stamp_ops_;
}

void VkBackend::BeginCmd() {
  if (recording_) return;
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (fns_.vkBeginCommandBuffer(cmd_, &bi) != VK_SUCCESS) {
    std::fprintf(stderr, "vulkan: vkBeginCommandBuffer failed\n");
    std::abort();
  }
  barriers_since_submit_ = 0;
  if (host_timing_.on)
    host_timing_.record_start = std::chrono::steady_clock::now();
  if (profiling_) {
    fns_.vkCmdResetQueryPool(cmd_, query_pool_, 0,
                             uint32_t(stamp_kinds_.size() * 2));
    stamp_ops_ = 0;
  }
  recording_ = true;
}

void VkBackend::Barrier() {
  // Timestamps need every dispatch on its own: no lazy barriers while
  // profiling.
  if (lazy_barriers_ && !profiling_) {
    barrier_pending_ = true;
  } else {
    EmitBarrier();
  }
  // Early submit (ARCHITECTURE 5.3.7) counts requested barriers, so its
  // cadence does not depend on how many are elided; SubmitCurrent records a
  // pending one first. Off while profiling: the timestamp queries of a step
  // live in one command buffer.
  ++barriers_since_submit_;
  const bool every =
      submit_every_ > 0 && barriers_since_submit_ >= submit_every_;
  const bool first = submit_first_ > 0 && !first_submitted_ &&
                     barriers_since_submit_ >= submit_first_;
  // Prompt chunks: Windows resets a device whose one submission runs past
  // ~2 s (TDR; a 512-row Qwen4 chunk with host-memory experts took ~2.6 s
  // and ended in VK_ERROR_DEVICE_LOST, 2026-12-17), so batch steps submit
  // every kBatchSubmitEvery barriers. Decode steps (one row) are unchanged.
  const bool batch = step_rows_ > 1 && barriers_since_submit_ >= kBatchSubmitEvery;
  if (!profiling_ && (every || first || batch)) {
    first_submitted_ = true;
    SubmitCurrent();
    NextCmdSlot();
    BeginCmd();
  }
}

void VkBackend::EmitBarrier() {
  // Compute to compute only: no transfer stage or access, so the driver need
  // not wait for or flush copy traffic (~300 of these per decoded token).
  VkMemoryBarrier mb{};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  // Nothing recorded since the last submit: nothing to order.
  if (recording_) {
    fns_.vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                              0, nullptr, 0, nullptr);
  }
  barrier_pending_ = false;
  touched_.clear();
}

void VkBackend::SubmitCurrent() {
  // A requested barrier also orders this command buffer before the next
  // one (barriers act across command buffers in submission order).
  EmitPendingBarrier();
  touched_.clear();
  using Clock = std::chrono::steady_clock;
  const Clock::time_point t0 = Clock::now();
  if (fns_.vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
    std::fprintf(stderr, "vulkan: vkEndCommandBuffer failed\n");
    std::abort();
  }
  if (fns_.vkResetFences(device_, 1, &fence_) != VK_SUCCESS) {
    std::fprintf(stderr, "vulkan: vkResetFences failed\n");
    std::abort();
  }
  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  const VkResult submitted = fns_.vkQueueSubmit(queue_, 1, &si, fence_);
  if (submitted != VK_SUCCESS) {
    // Waiting on this fence would never return: fail loudly instead.
    std::fprintf(stderr, "vulkan: vkQueueSubmit failed (VkResult %d)\n",
                 int(submitted));
    std::abort();
  }
  if (host_timing_.on) {
    const auto us = [](Clock::duration d) {
      return std::chrono::duration<double, std::micro>(d).count();
    };
    host_timing_.record_us += us(t0 - host_timing_.record_start);
    host_timing_.submit_us += us(Clock::now() - t0);
    ++host_timing_.submits;
  }
  in_flight_[cmd_slot_] = true;
  slot_serial_[cmd_slot_] = ++submit_serial_;
  recording_ = false;
}

void VkBackend::WaitFence(int slot) {
  // Long enough for any real step (a 512-token prompt chunk takes ~2 s on
  // host-memory experts), short enough to flag a stall while it happens.
  constexpr uint64_t kFenceReportNs = 20'000'000'000ULL;
  VkResult r =
      fns_.vkWaitForFences(device_, 1, &fences_[slot], VK_TRUE, kFenceReportNs);
  if (r == VK_TIMEOUT) {
    std::fprintf(stderr, "vulkan: GPU work still running after %llu s\n",
                 static_cast<unsigned long long>(kFenceReportNs / 1'000'000'000ULL));
    r = fns_.vkWaitForFences(device_, 1, &fences_[slot], VK_TRUE, UINT64_MAX);
  }
  if (r != VK_SUCCESS) {
    std::fprintf(stderr, "vulkan: vkWaitForFences failed (VkResult %d)\n",
                 int(r));
    std::abort();
  }
}

void VkBackend::NextCmdSlot() {
  cmd_slot_ = (cmd_slot_ + 1) % kCmdRing;
  if (in_flight_[cmd_slot_]) {
    WaitFence(cmd_slot_);
    if (fns_.vkResetCommandPool(device_, cmd_pools_[cmd_slot_], 0) !=
        VK_SUCCESS) {
      std::fprintf(stderr, "vulkan: vkResetCommandPool failed\n");
      std::abort();
    }
    in_flight_[cmd_slot_] = false;
  }
  cmd_pool_ = cmd_pools_[cmd_slot_];
  cmd_ = cmds_[cmd_slot_];
  fence_ = fences_[cmd_slot_];
}

void VkBackend::TransferBarrier() {
  barrier_pending_ = false;  // the barrier below covers compute to compute
  touched_.clear();
  VkMemoryBarrier mb{};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_TRANSFER_READ_BIT;
  fns_.vkCmdPipelineBarrier(
      cmd_,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
      1, &mb, 0, nullptr, 0, nullptr);
}

void VkBackend::Flush() {
  first_submitted_ = false;  // the next step may submit early again
  step_rows_ = 0;            // the next step says its own size
  if (recording_) SubmitCurrent();
  bool any = false;
  const auto wait_start = std::chrono::steady_clock::now();
  for (int i = 0; i < kCmdRing; ++i) {
    if (!in_flight_[i]) continue;
    any = true;
    WaitFence(i);
  }
  if (any) ++host_waits_.waits;
  if (host_timing_.on && any) {
    host_timing_.wait_us += std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - wait_start)
                                .count();
    ++host_timing_.flushes;
  }
  if (!any) return;
  if (profiling_ && stamp_ops_ > 0) {
    const uint32_t qcount = stamp_ops_ * 2;
    std::vector<uint64_t> ts(qcount);
    if (fns_.vkGetQueryPoolResults(
            device_, query_pool_, 0, qcount, qcount * sizeof(uint64_t),
            ts.data(), sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
      const double ns_to_us = double(timestamp_period_ns_) * 1e-3;
      // The step's GPU span: first begin to last end (one command buffer
      // per flush while profiling).
      uint64_t first = ts[0], last = ts[1];
      for (uint32_t i = 0; i < stamp_ops_; ++i) {
        first = std::min(first, ts[i * 2]);
        last = std::max(last, ts[i * 2 + 1]);
      }
      profile_wall_us_ += double(last - first) * ns_to_us;
      for (uint32_t i = 0; i < stamp_ops_; ++i) {
        const Stamp& st = stamp_kinds_[i];
        const uint64_t dt =
            ts[i * 2 + 1] >= ts[i * 2] ? (ts[i * 2 + 1] - ts[i * 2]) : 0;
        ProfileTotals& t =
            profile_[ProfileKey{st.kernel, st.kind, st.rows, st.cols, st.n}];
        t.us += double(dt) * ns_to_us;
        t.flops += st.flops;
        t.bytes += st.bytes;
        ++t.calls;
      }
    }
    stamp_ops_ = 0;
  }
  for (int i = 0; i < kCmdRing; ++i) {
    if (!in_flight_[i]) continue;
    if (fns_.vkResetCommandPool(device_, cmd_pools_[i], 0) != VK_SUCCESS) {
      std::fprintf(stderr, "vulkan: vkResetCommandPool failed\n");
      std::abort();
    }
    in_flight_[i] = false;
  }
  recording_ = false;
}

void VkBackend::ClearDescCache() {
  if (recording_) Flush();
  if (desc_used_ > 0) {
    fns_.vkResetDescriptorPool(device_, desc_pool_, 0);
    desc_used_ = 0;
    desc_cache_.fill({});
  }
}

VkDescriptorSet VkBackend::BindBuffers(const VkPipelineObj& p,
                                       std::span<const VkBuffer> bufs) {
  // Lazy barrier: record the pending one only if this dispatch shares a
  // buffer with the dispatches since the last barrier (any shared buffer,
  // read or write: conservative). Every dispatch binds its buffers here
  // right before vkCmdDispatch.
  if (barrier_pending_) {
    for (const VkBuffer b : bufs) {
      if (std::find(touched_.begin(), touched_.end(), b) != touched_.end()) {
        EmitBarrier();
        break;
      }
    }
  }
  for (const VkBuffer b : bufs) {
    if (std::find(touched_.begin(), touched_.end(), b) == touched_.end()) {
      touched_.push_back(b);
    }
  }
  const VkDescriptorSetLayout layout = p.set_layout();
  const uint8_t count = uint8_t(bufs.size());
  uint64_t h =
      uint64_t(reinterpret_cast<uintptr_t>(layout)) * 0x9e3779b97f4a7c15ULL;
  for (uint8_t i = 0; i < count; ++i) {
    h ^= uint64_t(reinterpret_cast<uintptr_t>(bufs[i])) +
         0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  }
  constexpr size_t kMask = 4095;
  size_t slot = size_t(h) & kMask;
  for (size_t probe = 0; probe < 64; ++probe) {
    const DescCacheEntry& e = desc_cache_[slot];
    if (e.set == VK_NULL_HANDLE) break;
    if (e.layout == layout && e.count == count) {
      bool match = true;
      for (uint8_t i = 0; i < count; ++i) {
        if (e.bufs[i] != bufs[i]) {
          match = false;
          break;
        }
      }
      if (match) return e.set;
    }
    slot = (slot + 1) & kMask;
  }

  if (desc_used_ >= 3072) {
    ClearDescCache();
    BeginCmd();
    slot = size_t(h) & kMask;
  }
  ++desc_used_;
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = desc_pool_;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &layout;
  VkDescriptorSet set = VK_NULL_HANDLE;
  if (fns_.vkAllocateDescriptorSets(device_, &dsai, &set) != VK_SUCCESS ||
      set == VK_NULL_HANDLE) {
    std::fprintf(stderr, "vulkan: vkAllocateDescriptorSets failed\n");
    std::abort();
  }

  std::array<VkDescriptorBufferInfo, kMaxBindings> infos{};
  std::array<VkWriteDescriptorSet, kMaxBindings> writes{};
  for (uint8_t i = 0; i < count; ++i) {
    infos[i] = {bufs[i], 0, VK_WHOLE_SIZE};
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  fns_.vkUpdateDescriptorSets(device_, count, writes.data(), 0, nullptr);

  if (desc_cache_[slot].set == VK_NULL_HANDLE) {
    DescCacheEntry& dst = desc_cache_[slot];
    dst.layout = layout;
    dst.count = count;
    for (uint8_t i = 0; i < count; ++i) dst.bufs[i] = bufs[i];
    dst.set = set;
  }
  return set;
}

backend::Tensor VkBackend::Allocate(int64_t rows, int64_t cols) {
  return AllocateBytes(rows, cols, VkDeviceSize(rows * cols) * sizeof(float),
                       TensorRecord::KvFormat::kF32);
}

backend::Tensor VkBackend::AllocateKv(int64_t rows, int64_t cols) {
  return AllocateKv(rows, cols, backend::KvSlotSpec{kv_alloc_index_ / 2});
}

backend::Tensor VkBackend::AllocateKv(int64_t rows, int64_t cols,
                                      backend::KvSlotSpec spec) {
  VkDeviceSize bytes = VkDeviceSize(rows * cols) * sizeof(float);
  TensorRecord::KvFormat fmt = TensorRecord::KvFormat::kF32;
  if (fast_math_) {
    if (spec.allow_turbo && kv_turbo_mode_ > 0 && cols % 128 == 0) {
      constexpr int64_t kMixedWindowThresholdRows = 2048;
      if (kv_turbo_mode_ == 2 || kv_turbo_mode_ == 3 ||
          rows > kMixedWindowThresholdRows) {
        constexpr VkDeviceSize kBytesPerTurbo4Block = 68;
        bytes = VkDeviceSize(rows * (cols / 128)) * kBytesPerTurbo4Block;
        fmt = kv_turbo_mode_ == 3 ? TensorRecord::KvFormat::kTurboD4
                                  : TensorRecord::KvFormat::kTurbo4;
      } else {
        constexpr VkDeviceSize kBytesPerQ8Block = 144;
        bytes = VkDeviceSize(rows * (cols / 128)) * kBytesPerQ8Block;
        fmt = TensorRecord::KvFormat::kQ8;
      }
    } else if (kv_q8_ && cols % 128 == 0) {
      constexpr VkDeviceSize kBytesPerQ8Block = 144;
      bytes = VkDeviceSize(rows * (cols / 128)) * kBytesPerQ8Block;
      fmt = TensorRecord::KvFormat::kQ8;
    } else {
      constexpr VkDeviceSize kBytesPerHalf = 2;
      bytes = VkDeviceSize(rows * cols) * kBytesPerHalf;
      fmt = TensorRecord::KvFormat::kF16;
    }
  }
  const int32_t layer_idx = spec.layer >= 0 ? spec.layer : kv_alloc_index_ / 2;
  const bool by_layer = kv_gpu_layers_ >= 0 && layer_idx >= kv_gpu_layers_;
  const bool by_budget =
      kv_vram_budget_ >= 0 && kv_vram_bytes_ + int64_t(bytes) > kv_vram_budget_;
  const bool host_kv = by_layer || by_budget;
  const backend::Tensor t = AllocateBytes(rows, cols, bytes, fmt, host_kv);
  if (!t.valid()) return t;
  ++kv_alloc_index_;
  if (host_kv) {
    kv_host_bytes_ += int64_t(bytes);
  } else {
    kv_vram_bytes_ += int64_t(bytes);
  }
  return t;
}

backend::Tensor VkBackend::AllocateBytes(int64_t rows, int64_t cols,
                                         VkDeviceSize bytes,
                                         TensorRecord::KvFormat kv_fmt,
                                         bool host_kv) {
  const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  const VkMemoryPropertyFlags mem =
      host_kv ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
              : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  auto buf = CreateBuffer(bytes, usage, mem, host_kv, /*avoid_device_local=*/host_kv);
  if (!buf) return {};
  if (host_kv && buf->mapped().data() != nullptr) {
    std::memset(buf->mapped().data(), 0, size_t(bytes));
    buf->Unmap();
  } else {
    // backend.h promises zero-filled tensors; device memory is not cleared by
    // vkAllocateMemory. Allocation happens at load and on scratch growth only,
    // so one fill per buffer costs nothing on the token path.
    BeginCmd();
    fns_.vkCmdFillBuffer(cmd_, buf->handle(), 0, VK_WHOLE_SIZE, 0u);
    TransferBarrier();
  }
  tensors_.push_back({rows, cols, std::move(*buf), 0, kv_fmt});
  tensor_bytes_ += int64_t(bytes);
  return {uint32_t(tensors_.size() - 1), rows, cols};
}

void VkBackend::Upload(backend::Tensor t, Span<const float> values) {
  UploadRows(t, 0, values);
}

void VkBackend::UploadRows(backend::Tensor t, int64_t first_row,
                           Span<const float> values) {
  if (values.empty() || t.id == 0 || t.id >= tensors_.size()) return;
  if (first_row < 0 ||
      uint64_t(first_row * t.cols) + values.size > uint64_t(t.size())) {
    return;
  }
  const VkDeviceSize bytes = VkDeviceSize(values.size) * sizeof(float);
  const VkDeviceSize offset = VkDeviceSize(first_row * t.cols) * sizeof(float);
  if (!EnsureStaging(bytes)) return;
  Flush();  // recorded copies may still read the staging buffer
  std::memcpy(staging_.mapped().data(), values.data, size_t(bytes));
  BeginCmd();
  const VkBufferCopy region{0, offset, bytes};
  fns_.vkCmdCopyBuffer(cmd_, staging_.handle(), tensors_[t.id].buf.handle(), 1,
                       &region);
  TransferBarrier();
  Flush();
  ++tensors_[t.id].version;
}

void VkBackend::Read(backend::Tensor t, int64_t row, Span<float> out) {
  ReadRows(t, row, 1, out);
}

void VkBackend::ReadRows(backend::Tensor t, int64_t first_row, int64_t rows,
                         Span<float> out) {
  if (t.id == 0 || t.id >= tensors_.size() || rows <= 0 || first_row < 0 ||
      first_row + rows > t.rows || out.size != uint64_t(rows * t.cols)) {
    return;
  }
  const VkDeviceSize bytes = VkDeviceSize(out.size) * sizeof(float);
  const VkDeviceSize offset = VkDeviceSize(first_row * t.cols) * sizeof(float);
  EnsureReadback(bytes);
  if (readback_.size() < bytes) return;
  BeginCmd();
  TransferBarrier();
  const VkBufferCopy region{offset, 0, bytes};
  fns_.vkCmdCopyBuffer(cmd_, tensors_[t.id].buf.handle(), readback_.handle(), 1,
                       &region);
  Flush();
  std::memcpy(out.data, readback_.mapped().data(), size_t(bytes));
}

int64_t VkBackend::TensorBytes(backend::Tensor t) const {
  if (t.id == 0 || t.id >= tensors_.size()) return 0;
  return int64_t(tensors_[t.id].buf.size());
}

bool VkBackend::ReadBytesAt(backend::Tensor t, uint64_t offset,
                            Span<uint8_t> out) {
  const int64_t total = TensorBytes(t);
  if (total <= 0 || offset > uint64_t(total) ||
      out.size > uint64_t(total) - offset) {
    return false;
  }
  if (out.empty()) return true;
  const VkDeviceSize bytes = VkDeviceSize(out.size);
  EnsureReadback(bytes);
  if (readback_.size() < bytes) return false;
  BeginCmd();
  TransferBarrier();
  const VkBufferCopy region{VkDeviceSize(offset), 0, bytes};
  fns_.vkCmdCopyBuffer(cmd_, tensors_[t.id].buf.handle(), readback_.handle(), 1,
                       &region);
  Flush();
  std::memcpy(out.data, readback_.mapped().data(), size_t(bytes));
  return true;
}

bool VkBackend::UploadBytesAt(backend::Tensor t, uint64_t offset,
                              Span<const uint8_t> src) {
  const int64_t total = TensorBytes(t);
  if (total <= 0 || offset > uint64_t(total) ||
      src.size > uint64_t(total) - offset) {
    return false;
  }
  if (src.empty()) return true;
  const VkDeviceSize bytes = VkDeviceSize(src.size);
  EnsureStaging(bytes);
  if (staging_.size() < bytes) return false;
  Flush();
  std::memcpy(staging_.mapped().data(), src.data, size_t(bytes));
  BeginCmd();
  const VkBufferCopy region{0, VkDeviceSize(offset), bytes};
  fns_.vkCmdCopyBuffer(cmd_, staging_.handle(), tensors_[t.id].buf.handle(), 1,
                       &region);
  TransferBarrier();
  Flush();
  ++tensors_[t.id].version;
  return true;
}

uint32_t VkBackend::RecordArgmaxPartials(backend::Tensor t, int64_t row) {
  BeginCmd();
  const std::array<VkBuffer, 2> bufs = {tensors_[t.id].buf.handle(),
                                        argmax_out_.handle()};
  const VkDescriptorSet set = BindBuffers(p_argmax_, bufs);
  fns_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                         p_argmax_.handle());
  fns_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                               p_argmax_.layout(), 0, 1, &set, 0, nullptr);
  const ArgmaxPC pc{uint32_t(row * t.cols), uint32_t(t.cols)};
  fns_.vkCmdPushConstants(cmd_, p_argmax_.layout(), VK_SHADER_STAGE_COMPUTE_BIT,
                          0, sizeof(pc), &pc);
  const uint32_t groups =
      std::min<uint32_t>(256u, uint32_t((t.cols + 255) / 256));
  StampBegin(RowsStamp("argmax", ProfileKind::kOther, 1, t.cols));
  fns_.vkCmdDispatch(cmd_, groups, 1, 1);
  StampEnd();
  return groups;
}

int32_t VkBackend::Argmax(backend::Tensor t, int64_t row) {
  const uint32_t groups = RecordArgmaxPartials(t, row);
  HostReadBarrier();
  Flush();
  struct ArgmaxPair {
    float val;
    uint32_t idx;
  };
  std::array<ArgmaxPair, 256> pairs{};
  std::memcpy(pairs.data(), argmax_out_.mapped().data(),
              size_t(groups) * sizeof(ArgmaxPair));
  float best_v = -3.4e38f;
  uint32_t best_i = uint32_t(t.cols);
  for (uint32_t i = 0; i < groups; ++i) {
    if (pairs[i].val > best_v ||
        (pairs[i].val == best_v && pairs[i].idx < best_i)) {
      best_v = pairs[i].val;
      best_i = pairs[i].idx;
    }
  }
  return int32_t(best_i);
}

void VkBackend::HostReadBarrier() {
  EmitPendingBarrier();
  VkMemoryBarrier mb{};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  fns_.vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                            0, nullptr);
}

void VkBackend::ArgmaxToDevice(backend::Tensor t, int64_t row) {
  const uint32_t groups = RecordArgmaxPartials(t, row);
  Barrier();
  const uint32_t slot = uint32_t(token_serial_ % kTokenRing);
  const std::array<VkBuffer, 2> bufs = {argmax_out_.handle(),
                                        device_tokens_.handle()};
  const ArgmaxFinalPC pc{groups, slot};
  DispatchSimple(p_argmax_final_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("argmax_final", ProfileKind::kOther, 1, groups), 1,
                 1, 1, /*with_barrier=*/true);
  HostReadBarrier();
  last_token_slot_ = slot;
  ++token_serial_;
}

bool VkBackend::CanEmbedFromDevice(uint32_t type) const {
  return type == kGgmlIq4Xs && p_embed_iq4_xs_.handle() != VK_NULL_HANDLE;
}

void VkBackend::EmbedFromDevice(const backend::Weight& w, backend::Tensor out) {
  const gguf::TensorInfo& ti = tensor_infos_[w.index];
  const uint32_t row_bytes = uint32_t(ti.nbytes / uint64_t(w.rows));
  const std::array<VkBuffer, 4> bufs = {
      weights_[w.index].buf.handle(), device_tokens_.handle(),
      tensors_[out.id].buf.handle(), iq_grid_.handle()};
  const EmbedPC pc{uint32_t(w.cols), last_token_slot_, row_bytes};
  DispatchSimple(p_embed_iq4_xs_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("embed_iq4_xs", ProfileKind::kOther, 1, w.cols), 1,
                 1, 1, /*with_barrier=*/true);
  ++tensors_[out.id].version;
}

backend::StepTicket VkBackend::SubmitStep() {
  const uint32_t token_slot = last_token_slot_;
  if (profiling_) {
    // Timestamps are read per Flush (5.3.10): no overlap while profiling.
    Flush();
    return {uint32_t(cmd_slot_), 0, token_slot};
  }
  first_submitted_ = false;  // the next step may submit early again
  step_rows_ = 0;            // the next step says its own size
  if (recording_) SubmitCurrent();
  const backend::StepTicket ticket{uint32_t(cmd_slot_), submit_serial_,
                                   token_slot};
  NextCmdSlot();
  return ticket;
}

int32_t VkBackend::WaitToken(backend::StepTicket ticket) {
  if (ticket.cmd_slot >= kCmdRing || ticket.token_slot >= kTokenRing) {
    std::fprintf(stderr, "vulkan: WaitToken invalid ticket (%u, %u)\n",
                 ticket.cmd_slot, ticket.token_slot);
    std::abort();
  }
  const int slot = int(ticket.cmd_slot);
  if (ticket.serial != 0 && in_flight_[slot] &&
      slot_serial_[slot] == ticket.serial) {
    ++host_waits_.waits;
    if (submit_serial_ > ticket.serial) ++host_waits_.overlapped;
    WaitFence(slot);
  }
  uint32_t token = 0;
  std::memcpy(
      &token,
      device_tokens_.mapped().data() + ticket.token_slot * sizeof(uint32_t),
      sizeof(token));
  return int32_t(token);
}

void VkBackend::EnsureScratch(backend::Tensor& t, int64_t rows, int64_t cols) {
  if (t.valid() && t.rows * t.cols >= rows * cols) return;
  if (t.id != 0 && t.id < tensors_.size()) {
    // Recorded commands may still reference the old scratch buffer.
    if (recording_) Flush();
    ClearDescCache();
    tensor_bytes_ -= int64_t(tensors_[t.id].buf.size());
    tensors_[t.id].buf.Reset();
  }
  t = Allocate(rows, cols);
}

void VkBackend::ResetPipelines() {
  for (VkPipelineObj& p : p_linear_iq_) p.Reset();
  for (VkPipelineObj& p : p_moe_gate_up_) p.Reset();
  for (VkPipelineObj& p : p_moe_down_) p.Reset();
  for (VkPipelineObj& p : p_moe_dec_gate_up_) p.Reset();
  for (VkPipelineObj& p : p_moe_dec_down_) p.Reset();
  for (VkPipelineObj& p : p_moe_mm_gate_up_) p.Reset();
  for (VkPipelineObj& p : p_moe_mm_down_) p.Reset();
  for (VkPipelineObj& p : p_moe_mm_gate_up_f16_) p.Reset();
  for (VkPipelineObj& p : p_moe_mm_down_f16_) p.Reset();
  p_moe_sort_.Reset();
  p_moe_combine_.Reset();
  p_moe_route_.Reset();
  p_rel_attention_.Reset();
  p_rel_attention_kv16_.Reset();
  p_rel_attention_kv8_.Reset();
  p_rel_attention_turbo_.Reset();
  p_rel_attention_turbo_d4_.Reset();
  p_rel_attention_fa_f16_.Reset();
  p_rel_attention_fa_kv8_.Reset();
  p_rel_attention_fa_turbo_.Reset();
  p_rel_attention_fa_turbo_d4_.Reset();
  p_rel_attention_dec_.Reset();
  p_rel_attention_dec_kv8_.Reset();
  p_rel_attention_dec_turbo_.Reset();
  p_rel_attention_dec_turbo_d4_.Reset();
  p_attention_reduce_sink_.Reset();
  p_clip_qkv_.Reset();
  p_clip_qkv_kv16_.Reset();
  p_clip_qkv_kv8_.Reset();
  p_clip_qkv_turbo_.Reset();
  p_clip_qkv_turbo_d4_.Reset();
  p_depth_mix_partial_.Reset();
  p_depth_mix_apply_.Reset();
  p_short_conv_.Reset();
  p_loop_ctrl_down_.Reset();
  p_loop_ctrl_apply_.Reset();
  p_loop_ctrl_down_bf16_.Reset();
  p_loop_ctrl_apply_bf16_.Reset();
  p_f32_to_bf16_.Reset();
  ctrl_bf16_.clear();
  p_softcap_.Reset();
  p_clamp_.Reset();
  p_elem_binary_.Reset();
  p_rope_only_.Reset();
  p_rope_only_normal_.Reset();
  p_layer_norm_.Reset();
  p_add_bias_.Reset();
  p_add_scaled_.Reset();
  p_gelu_.Reset();
  p_hadamard_128_.Reset();
  p_hadamard_512_.Reset();
  p_full_attention_.Reset();
  p_full_attention_f16_.Reset();
  p_full_attention_f16_d64_.Reset();
  p_mul_mm_bf16_.Reset();
  p_mul_mm_bf16_f16_.Reset();
  p_mul_mm_f32_f16_.Reset();
  p_rms_norm_.Reset();
  p_rms_norm_q8_1_.Reset();
  p_quantize_q8_1_.Reset();
  p_linear_q4k_.Reset();
  p_linear_q6k_.Reset();
  p_linear_q4k_dp4a_.Reset();
  p_linear_q6k_dp4a_.Reset();
  p_linear_iq4_xs_dp4a_.Reset();
  p_mul_mm_q4k_.Reset();
  p_mul_mm_q4k_f16_.Reset();
  p_mul_mmq_q4k_.Reset();
  p_mul_mmq_q6k_.Reset();
  p_mul_mmq_q8_0_.Reset();
  p_mul_mm_q6k_.Reset();
  p_mul_mm_q6k_f16_.Reset();
  p_silu_mul_.Reset();
  p_gate_up_q4k_.Reset();
  p_gate_up_q4k_dp4a_.Reset();
  p_qkv_q4k_.Reset();
  p_qkv_q4k_dp4a_.Reset();
  p_norm_rope_.Reset();
  p_qk_norm_rope_kv16_.Reset();
  p_attention_.Reset();
  p_attention_split_.Reset();
  p_attention_f16_.Reset();
  p_attention_kv8_.Reset();
  p_attention_turbo_.Reset();
  p_attention_turbo_d4_.Reset();
  p_attention_fa_f16_.Reset();
  p_attention_fa_f16_d256_.Reset();
  p_attention_fa_kv8_.Reset();
  p_attention_fa_kv8_d256_.Reset();
  p_attention_fa_turbo_.Reset();
  p_attention_fa_turbo_d256_.Reset();
  p_attention_fa_turbo_d4_.Reset();
  p_attention_fa_turbo_d4_d256_.Reset();
  p_attention_dec_f16_.Reset();
  p_attention_dec_f16_d256_.Reset();
  p_attention_dec_kv8_.Reset();
  p_attention_dec_kv8_d256_.Reset();
  p_attention_dec_turbo_.Reset();
  p_attention_dec_turbo_d256_.Reset();
  p_attention_dec_turbo_d4_.Reset();
  p_attention_dec_turbo_d4_d256_.Reset();
  p_attention_split_f16_.Reset();
  p_attention_reduce_.Reset();
  p_turbo_unrotate_.Reset();
  p_argmax_.Reset();
  p_argmax_final_.Reset();
  p_embed_iq4_xs_.Reset();
  p_linear_q5k_.Reset();
  p_mul_mm_q5k_.Reset();
  p_linear_q5k_dp4a_.Reset();
  p_mul_mmq_q5k_.Reset();
  p_linear_q8_0_.Reset();
  p_linear_q8_0_split_k_.Reset();
  p_linear_f32_split_k_.Reset();
  p_linear_bf16_split_k_.Reset();
  for (VkPipelineObj& p : p_linear_extra_) p.Reset();
  p_copy_2d_.Reset();
  p_write_kv_16_.Reset();
  p_write_kv_8_.Reset();
  p_head_norm_rope_.Reset();
  p_head_norm_rope_kv_.Reset();
  p_head_norm_rope_kv16_.Reset();
  p_head_norm_rope_kv8_.Reset();
  p_head_norm_rope_turbo_.Reset();
  p_head_norm_rope_turbo_d4_.Reset();
  p_sigmoid_gate_.Reset();
  p_causal_conv_silu_.Reset();
  p_gated_delta_net_.Reset();
  p_gated_rms_norm_.Reset();
  for (VkPipelineObj* p :
       {&p_sigmoid_gated_rms_norm_, &p_copy_columns_, &p_hc_low_rank_,
        &p_hc_mix_mean_, &p_hc_combine_, &p_scale_rows_sigmoid_, &p_hc_norm_,
        &p_ple_gate_, &p_dilated_conv_silu_add_, &p_indexer_pool_,
        &p_qsa_score_, &p_qsa_select_, &p_qsa_gather_, &p_qsa_attention_,
        &p_qsa_attention_kv16_, &p_qsa_attention_kv8_}) {
    p->Reset();
  }
  for (VkPipelineObj& p : p_moe_proj_) p.Reset();
  for (VkPipelineObj& p : p_moe_split_down_) p.Reset();
  for (VkPipelineObj& p : p_moe_mm_proj_) p.Reset();
  for (VkPipelineObj& p : p_moe_mm_split_down_) p.Reset();
  for (VkPipelineObj& p : p_moe_mm_proj_f16_) p.Reset();
  for (VkPipelineObj& p : p_moe_mm_split_down_f16_) p.Reset();
  for (VkPipelineObj& p : p_linear_ternary_) p.Reset();
  for (VkPipelineObj& p : p_moe_kquant_gate_up_) p.Reset();
  for (VkPipelineObj& p : p_moe_kquant_down_) p.Reset();
  p_embed_blend_.Reset();
}

std::string VkBackend::InitSynthetic(bool fast_math) {
  gguf::File empty{};
  return Init(empty, Bytes{nullptr, 0}, fast_math);
}

bool VkBackend::ReconfigureTuning(const Tuning& t, bool fast_math) {
  if (device_ == VK_NULL_HANDLE) return false;
  if (recording_) Flush();
  fns_.vkDeviceWaitIdle(device_);
  ClearDescCache();
  ResetPipelines();
  tuning_ = t;
  fast_math_ = fast_math;
  const bool ok = CreatePipelines();
  facts_.fp16 = has_fp16_;
  facts_.int_dot = has_int_dot_;
  return ok;
}

std::optional<backend::Weight> VkBackend::AddSyntheticWeight(
    uint32_t ggml_type, int64_t rows, int64_t cols,
    std::span<const std::byte> data) {
  if (rows <= 0 || cols <= 0) return std::nullopt;
  const int64_t rb = quants::RowBytes(ggml_type, cols);
  if (rb <= 0 || rb * rows != int64_t(data.size())) return std::nullopt;
  if (ggml_type != kGgmlF32 && ggml_type != kGgmlF16 &&
      ggml_type != kGgmlQ4K && ggml_type != kGgmlQ6K &&
      ggml_type != kGgmlQ5K && ggml_type != kGgmlQ8_0 &&
      ExtraLinearSlot(ggml_type) < 0 && IqSlot(ggml_type) < 0 &&
      MoeSlot(ggml_type) < 0 && TernarySlot(ggml_type) < 0) {
    return std::nullopt;
  }
  auto uploaded = UploadBytes(data);
  if (!uploaded) return std::nullopt;
  WeightRecord rec{};
  rec.type = ggml_type;
  rec.rows = rows;
  rec.cols = cols;
  rec.buf = std::move(*uploaded);
  const uint32_t idx = uint32_t(weights_.size());
  weights_.push_back(std::move(rec));
  return backend::Weight{idx, ggml_type, rows, cols};
}

void VkBackend::ClearSyntheticState() {
  if (device_ == VK_NULL_HANDLE) return;
  if (recording_) Flush();
  fns_.vkDeviceWaitIdle(device_);
  ClearDescCache();
  weights_.clear();
  tensors_.clear();
  tensors_.push_back({});  // id 0 is invalid sentinel
  tensor_bytes_ = 0;
  kv_host_bytes_ = 0;
  norm_cache_ = {};
  ResetProfile();
}

double VkBackend::LastKernelTimeUs() const {
  double total = 0.0;
  for (const auto& [k, t] : profile_) {
    (void)k;
    total += t.us;
  }
  return total;
}

void VkBackend::BenchRmsNorm(backend::Tensor x, int64_t n, backend::Norm norm,
                             backend::Tensor out) {
  const bool has_w = norm.weight.rows > 0;
  const std::array<VkBuffer, 3> bufs = {
      tensors_[x.id].buf.handle(),
      has_w ? weights_[norm.weight.index].buf.handle()
            : tensors_[x.id].buf.handle(),
      tensors_[out.id].buf.handle()};
  const RmsNormPC pc{0u, uint32_t(x.cols), norm.eps, has_w ? 1u : 0u};
  DispatchSimple(p_rms_norm_, bufs, std::as_bytes(std::span{&pc, 1}),
                 RowsStamp("rms_norm", ProfileKind::kNorm, n, x.cols),
                 uint32_t(n), 1, 1);
  ++tensors_[out.id].version;
}

}  // namespace odana::vulkan
