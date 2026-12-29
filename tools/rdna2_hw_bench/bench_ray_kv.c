// RX 6700 XT (RDNA2) Experiment 2:
// Compute-shader VK_KHR_ray_query (40x hardware Ray Accelerators)
// vs SSBO brute-force AABB scan for long-context Sparse KV-Cache page selection (Quest-style).
//
// Build (Windows exe from WSL for real RX 6700 XT):
//   zig cc -O2 -target x86_64-windows-gnu -I.zig-cache/vk_inc \
//     tools/rdna2_hw_bench/bench_ray_kv.c -o /mnt/c/odana_tmp/bench_ray_kv.exe -lm
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_VK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "Vulkan error %d at %s:%d: %s\n", (int)_r, __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

typedef struct VkFns {
    PFN_vkGetInstanceProcAddr getInstProc;
    PFN_vkCreateInstance createInstance;
    PFN_vkDestroyInstance destroyInstance;
    PFN_vkEnumeratePhysicalDevices enumDevs;
    PFN_vkGetPhysicalDeviceProperties getProps;
    PFN_vkGetPhysicalDeviceMemoryProperties getMemProps;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties getQF;
    PFN_vkCreateDevice createDevice;
    PFN_vkGetDeviceProcAddr getDevProc;

    PFN_vkDestroyDevice destroyDevice;
    PFN_vkGetDeviceQueue getQueue;
    PFN_vkCreateCommandPool createCmdPool;
    PFN_vkDestroyCommandPool destroyCmdPool;
    PFN_vkAllocateCommandBuffers allocCmdBufs;
    PFN_vkBeginCommandBuffer beginCmd;
    PFN_vkEndCommandBuffer endCmd;
    PFN_vkResetCommandBuffer resetCmd;
    PFN_vkQueueSubmit queueSubmit;
    PFN_vkQueueWaitIdle queueWaitIdle;
    PFN_vkCreateBuffer createBuffer;
    PFN_vkDestroyBuffer destroyBuffer;
    PFN_vkGetBufferMemoryRequirements getBufMemReq;
    PFN_vkGetBufferDeviceAddress getBufDevAddr;
    PFN_vkAllocateMemory allocMem;
    PFN_vkFreeMemory freeMem;
    PFN_vkBindBufferMemory bindBufMem;
    PFN_vkMapMemory mapMem;
    PFN_vkUnmapMemory unmapMem;
    PFN_vkCreateShaderModule createShader;
    PFN_vkDestroyShaderModule destroyShader;
    PFN_vkCreateDescriptorSetLayout createDSLayout;
    PFN_vkDestroyDescriptorSetLayout destroyDSLayout;
    PFN_vkCreatePipelineLayout createPipeLayout;
    PFN_vkDestroyPipelineLayout destroyPipeLayout;
    PFN_vkCreateComputePipelines createComputePipes;
    PFN_vkDestroyPipeline destroyPipe;
    PFN_vkCreateDescriptorPool createDescPool;
    PFN_vkDestroyDescriptorPool destroyDescPool;
    PFN_vkAllocateDescriptorSets allocDescSets;
    PFN_vkUpdateDescriptorSets updateDescSets;
    PFN_vkCreateQueryPool createQueryPool;
    PFN_vkDestroyQueryPool destroyQueryPool;
    PFN_vkGetQueryPoolResults getQueryResults;
    PFN_vkCmdPipelineBarrier cmdBarrier;
    PFN_vkCmdCopyBuffer cmdCopyBuf;
    PFN_vkCmdFillBuffer cmdFillBuf;
    PFN_vkCmdBindPipeline cmdBindPipe;
    PFN_vkCmdBindDescriptorSets cmdBindDS;
    PFN_vkCmdPushConstants cmdPushConst;
    PFN_vkCmdDispatch cmdDispatch;
    PFN_vkCmdResetQueryPool cmdResetQuery;
    PFN_vkCmdWriteTimestamp cmdWriteTs;

    // Acceleration structure KHR
    PFN_vkGetAccelerationStructureBuildSizesKHR getASBuildSizes;
    PFN_vkCreateAccelerationStructureKHR createAS;
    PFN_vkDestroyAccelerationStructureKHR destroyAS;
    PFN_vkGetAccelerationStructureDeviceAddressKHR getASDevAddr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmdBuildAS;
} VkFns;

static void load_inst_fns(VkFns* f, VkInstance inst) {
    #define LI(field, name) f->field = (PFN_##name)f->getInstProc(inst, #name)
    LI(destroyInstance, vkDestroyInstance);
    LI(enumDevs, vkEnumeratePhysicalDevices);
    LI(getProps, vkGetPhysicalDeviceProperties);
    LI(getMemProps, vkGetPhysicalDeviceMemoryProperties);
    LI(getQF, vkGetPhysicalDeviceQueueFamilyProperties);
    LI(createDevice, vkCreateDevice);
    LI(getDevProc, vkGetDeviceProcAddr);
    #undef LI
}

static void load_dev_fns(VkFns* f, VkDevice dev) {
    #define LD(field, name) f->field = (PFN_##name)f->getDevProc(dev, #name)
    LD(destroyDevice, vkDestroyDevice);
    LD(getQueue, vkGetDeviceQueue);
    LD(createCmdPool, vkCreateCommandPool);
    LD(destroyCmdPool, vkDestroyCommandPool);
    LD(allocCmdBufs, vkAllocateCommandBuffers);
    LD(beginCmd, vkBeginCommandBuffer);
    LD(endCmd, vkEndCommandBuffer);
    LD(resetCmd, vkResetCommandBuffer);
    LD(queueSubmit, vkQueueSubmit);
    LD(queueWaitIdle, vkQueueWaitIdle);
    LD(createBuffer, vkCreateBuffer);
    LD(destroyBuffer, vkDestroyBuffer);
    LD(getBufMemReq, vkGetBufferMemoryRequirements);
    LD(getBufDevAddr, vkGetBufferDeviceAddress);
    LD(allocMem, vkAllocateMemory);
    LD(freeMem, vkFreeMemory);
    LD(bindBufMem, vkBindBufferMemory);
    LD(mapMem, vkMapMemory);
    LD(unmapMem, vkUnmapMemory);
    LD(createShader, vkCreateShaderModule);
    LD(destroyShader, vkDestroyShaderModule);
    LD(createDSLayout, vkCreateDescriptorSetLayout);
    LD(destroyDSLayout, vkDestroyDescriptorSetLayout);
    LD(createPipeLayout, vkCreatePipelineLayout);
    LD(destroyPipeLayout, vkDestroyPipelineLayout);
    LD(createComputePipes, vkCreateComputePipelines);
    LD(destroyPipe, vkDestroyPipeline);
    LD(createDescPool, vkCreateDescriptorPool);
    LD(destroyDescPool, vkDestroyDescriptorPool);
    LD(allocDescSets, vkAllocateDescriptorSets);
    LD(updateDescSets, vkUpdateDescriptorSets);
    LD(createQueryPool, vkCreateQueryPool);
    LD(destroyQueryPool, vkDestroyQueryPool);
    LD(getQueryResults, vkGetQueryPoolResults);
    LD(cmdBarrier, vkCmdPipelineBarrier);
    LD(cmdCopyBuf, vkCmdCopyBuffer);
    LD(cmdFillBuf, vkCmdFillBuffer);
    LD(cmdBindPipe, vkCmdBindPipeline);
    LD(cmdBindDS, vkCmdBindDescriptorSets);
    LD(cmdPushConst, vkCmdPushConstants);
    LD(cmdDispatch, vkCmdDispatch);
    LD(cmdResetQuery, vkCmdResetQueryPool);
    LD(cmdWriteTs, vkCmdWriteTimestamp);
    LD(getASBuildSizes, vkGetAccelerationStructureBuildSizesKHR);
    LD(createAS, vkCreateAccelerationStructureKHR);
    LD(destroyAS, vkDestroyAccelerationStructureKHR);
    LD(getASDevAddr, vkGetAccelerationStructureDeviceAddressKHR);
    LD(cmdBuildAS, vkCmdBuildAccelerationStructuresKHR);
    #undef LD
}

static uint32_t g_rng = 0xCAFEBABEu;
static float rand_u01(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}
static float rand_sym(void) { return rand_u01() * 2.0f - 1.0f; }

typedef struct Buf {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
    VkDeviceAddress addr;
    void* mapped;
} Buf;

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties* mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) return i;
    fprintf(stderr, "No memory type found for req=0x%x\n", req);
    exit(1);
}

static Buf make_buf(VkFns* f, VkDevice dev, const VkPhysicalDeviceMemoryProperties* mp,
                    VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_flags, int need_addr) {
    Buf b = {0};
    b.size = size;
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage | (need_addr ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHECK_VK(f->createBuffer(dev, &bci, NULL, &b.buf));
    VkMemoryRequirements mr = {0};
    f->getBufMemReq(dev, b.buf, &mr);
    VkMemoryAllocateFlagsInfo mafi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.pNext = need_addr ? &mafi : NULL;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, mem_flags);
    CHECK_VK(f->allocMem(dev, &mai, NULL, &b.mem));
    CHECK_VK(f->bindBufMem(dev, b.buf, b.mem, 0));
    if (need_addr) {
        VkBufferDeviceAddressInfo bdai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bdai.buffer = b.buf;
        b.addr = f->getBufDevAddr(dev, &bdai);
    }
    if (mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        CHECK_VK(f->mapMem(dev, b.mem, 0, size, 0, &b.mapped));
    }
    return b;
}

static void free_buf(VkFns* f, VkDevice dev, Buf* b) {
    if (b->mapped) f->unmapMem(dev, b->mem);
    if (b->buf) f->destroyBuffer(dev, b->buf, NULL);
    if (b->mem) f->freeMem(dev, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

static VkShaderModule load_spv(VkFns* f, VkDevice dev, const char* path) {
    FILE* fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "Cannot open SPIR-V: %s\n", path); exit(1); }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint32_t* data = (uint32_t*)malloc((size_t)sz);
    if (fread(data, 1, (size_t)sz, fp) != (size_t)sz) { fprintf(stderr, "Read failed: %s\n", path); exit(1); }
    fclose(fp);
    VkShaderModuleCreateInfo smci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = (size_t)sz;
    smci.pCode = data;
    VkShaderModule mod = VK_NULL_HANDLE;
    CHECK_VK(f->createShader(dev, &smci, NULL, &mod));
    free(data);
    return mod;
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}

static void upload_buf(VkFns* f, VkDevice dev, VkQueue q, VkCommandBuffer cmd,
                       const void* src, Buf* dst, const VkPhysicalDeviceMemoryProperties* mp) {
    Buf stg = make_buf(f, dev, mp, dst->size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    memcpy(stg.mapped, src, (size_t)dst->size);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CHECK_VK(f->resetCmd(cmd, 0));
    CHECK_VK(f->beginCmd(cmd, &bi));
    VkBufferCopy cp = {0, 0, dst->size};
    f->cmdCopyBuf(cmd, stg.buf, dst->buf, 1, &cp);
    CHECK_VK(f->endCmd(cmd));
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    CHECK_VK(f->queueSubmit(q, 1, &si, VK_NULL_HANDLE));
    CHECK_VK(f->queueWaitIdle(q));
    free_buf(f, dev, &stg);
}

static void download_buf(VkFns* f, VkDevice dev, VkQueue q, VkCommandBuffer cmd,
                         Buf* src, void* dst, const VkPhysicalDeviceMemoryProperties* mp) {
    Buf stg = make_buf(f, dev, mp, src->size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CHECK_VK(f->resetCmd(cmd, 0));
    CHECK_VK(f->beginCmd(cmd, &bi));
    VkBufferCopy cp = {0, 0, src->size};
    f->cmdCopyBuf(cmd, src->buf, stg.buf, 1, &cp);
    CHECK_VK(f->endCmd(cmd));
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    CHECK_VK(f->queueSubmit(q, 1, &si, VK_NULL_HANDLE));
    CHECK_VK(f->queueWaitIdle(q));
    memcpy(dst, stg.mapped, (size_t)src->size);
    free_buf(f, dev, &stg);
}

int main(int argc, char** argv) {
    const char* spv_dir = (argc > 1) ? argv[1] : ".";
    VkFns f = {0};
#ifdef _WIN32
    HMODULE mod = LoadLibraryA("vulkan-1.dll");
    if (!mod) { fprintf(stderr, "LoadLibrary vulkan-1.dll failed\n"); return 1; }
    f.getInstProc = (PFN_vkGetInstanceProcAddr)GetProcAddress(mod, "vkGetInstanceProcAddr");
#else
    void* mod = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!mod) { fprintf(stderr, "dlopen libvulkan.so.1 failed\n"); return 1; }
    f.getInstProc = (PFN_vkGetInstanceProcAddr)dlsym(mod, "vkGetInstanceProcAddr");
#endif
    f.createInstance = (PFN_vkCreateInstance)f.getInstProc(VK_NULL_HANDLE, "vkCreateInstance");

    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    CHECK_VK(f.createInstance(&ici, NULL, &inst));
    load_inst_fns(&f, inst);

    uint32_t dev_cnt = 0;
    CHECK_VK(f.enumDevs(inst, &dev_cnt, NULL));
    VkPhysicalDevice* devs = (VkPhysicalDevice*)calloc(dev_cnt, sizeof(VkPhysicalDevice));
    CHECK_VK(f.enumDevs(inst, &dev_cnt, devs));
    VkPhysicalDevice pdev = devs[0];
    VkPhysicalDeviceProperties props = {0};
    for (uint32_t i = 0; i < dev_cnt; ++i) {
        f.getProps(devs[i], &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { pdev = devs[i]; break; }
    }
    f.getProps(pdev, &props);
    free(devs);
    printf("GPU: %s (Vulkan %u.%u.%u, tsPeriod=%.2f ns)\n", props.deviceName,
           VK_API_VERSION_MAJOR(props.apiVersion), VK_API_VERSION_MINOR(props.apiVersion),
           VK_API_VERSION_PATCH(props.apiVersion), props.limits.timestampPeriod);

    VkPhysicalDeviceMemoryProperties mp = {0};
    f.getMemProps(pdev, &mp);
    uint32_t qfc = 0;
    f.getQF(pdev, &qfc, NULL);
    VkQueueFamilyProperties* qfps = (VkQueueFamilyProperties*)calloc(qfc, sizeof(VkQueueFamilyProperties));
    f.getQF(pdev, &qfc, qfps);
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < qfc; ++i)
        if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    free(qfps);

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo dqci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqci.queueFamilyIndex = qfam;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &qprio;

    const char* dev_exts[3] = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME
    };
    VkPhysicalDeviceRayQueryFeaturesKHR rq_feat = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    rq_feat.rayQuery = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    as_feat.accelerationStructure = VK_TRUE;
    as_feat.pNext = &rq_feat;
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.bufferDeviceAddress = VK_TRUE;
    f12.pNext = &as_feat;

    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f12;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    dci.enabledExtensionCount = 3;
    dci.ppEnabledExtensionNames = dev_exts;
    VkDevice dev = VK_NULL_HANDLE;
    CHECK_VK(f.createDevice(pdev, &dci, NULL, &dev));
    load_dev_fns(&f, dev);

    VkQueue queue = VK_NULL_HANDLE;
    f.getQueue(dev, qfam, 0, &queue);
    VkCommandPoolCreateInfo cpci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qfam;
    VkCommandPool cpool = VK_NULL_HANDLE;
    CHECK_VK(f.createCmdPool(dev, &cpci, NULL, &cpool));
    VkCommandBufferAllocateInfo cbai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    CHECK_VK(f.allocCmdBufs(dev, &cbai, &cmd));

    VkQueryPoolCreateInfo qpci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qp = VK_NULL_HANDLE;
    CHECK_VK(f.createQueryPool(dev, &qpci, NULL, &qp));

    // Descriptor pool + 2 pipelines (bruteforce, rayquery)
    VkDescriptorPoolSize dps[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16},
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4}
    };
    VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 4;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    CHECK_VK(f.createDescPool(dev, &dpci, NULL, &dpool));

    VkDescriptorSetLayout dsl_bf = VK_NULL_HANDLE, dsl_rq = VK_NULL_HANDLE;
    VkPipelineLayout pl_bf = VK_NULL_HANDLE, pl_rq = VK_NULL_HANDLE;
    VkPipeline pipe_bf = VK_NULL_HANDLE, pipe_rq = VK_NULL_HANDLE;
    VkDescriptorSet ds_bf = VK_NULL_HANDLE, ds_rq = VK_NULL_HANDLE;

    for (int mode = 0; mode < 2; ++mode) {
        VkDescriptorSetLayoutBinding b[4] = {0};
        b[0].binding = 0; b[0].descriptorCount = 1; b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[0].descriptorType = (mode == 0) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        for (int j = 1; j < 4; ++j) {
            b[j].binding = (uint32_t)j; b[j].descriptorCount = 1;
            b[j].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            b[j].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
        VkDescriptorSetLayoutCreateInfo dslci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = 4; dslci.pBindings = b;
        VkDescriptorSetLayout* dsl = (mode == 0) ? &dsl_bf : &dsl_rq;
        VkPipelineLayout* pl = (mode == 0) ? &pl_bf : &pl_rq;
        VkPipeline* pipe = (mode == 0) ? &pipe_bf : &pipe_rq;
        VkDescriptorSet* ds = (mode == 0) ? &ds_bf : &ds_rq;
        CHECK_VK(f.createDSLayout(dev, &dslci, NULL, dsl));

        VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = dsl;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        CHECK_VK(f.createPipeLayout(dev, &plci, NULL, pl));

        char path[512];
        snprintf(path, sizeof(path), "%s/%s", spv_dir,
                 (mode == 0) ? "sparse_kv_bruteforce.spv" : "sparse_kv_rayquery.spv");
        VkShaderModule sm = load_spv(&f, dev, path);
        VkComputePipelineCreateInfo cp = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp.stage.module = sm;
        cp.stage.pName = "main";
        cp.layout = *pl;
        CHECK_VK(f.createComputePipes(dev, VK_NULL_HANDLE, 1, &cp, NULL, pipe));
        f.destroyShader(dev, sm, NULL);

        VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = dsl;
        CHECK_VK(f.allocDescSets(dev, &dsai, ds));
    }

    const uint32_t n_queries = (argc > 2) ? (uint32_t)atoi(argv[2]) : 32u;
    const uint32_t max_hits = 64;
    const uint32_t page_counts[5] = {1024, 4096, 8192, 16384, 32768}; // 16K .. 512K tokens (page_size=16)

    // Generate n_queries rays originating from origin along unit directions
    float* h_rays = (float*)malloc((size_t)n_queries * 8 * sizeof(float));
    for (uint32_t q = 0; q < n_queries; ++q) {
        float dx = rand_sym(), dy = rand_sym(), dz = rand_sym();
        float inv = 1.0f / (sqrtf(dx * dx + dy * dy + dz * dz) + 1e-6f);
        h_rays[q * 8 + 0] = 0.0f; h_rays[q * 8 + 1] = 0.0f; h_rays[q * 8 + 2] = 0.0f; h_rays[q * 8 + 3] = 0.0f;
        h_rays[q * 8 + 4] = dx * inv; h_rays[q * 8 + 5] = dy * inv; h_rays[q * 8 + 6] = dz * inv; h_rays[q * 8 + 7] = 0.0f;
    }
    Buf b_rays = make_buf(&f, dev, &mp, (size_t)n_queries * 8 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    upload_buf(&f, dev, queue, cmd, h_rays, &b_rays, &mp);
    free(h_rays);

    Buf b_cnt_bf = make_buf(&f, dev, &mp, n_queries * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    Buf b_hit_bf = make_buf(&f, dev, &mp, (size_t)n_queries * max_hits * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    Buf b_cnt_rq = make_buf(&f, dev, &mp, n_queries * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    Buf b_hit_rq = make_buf(&f, dev, &mp, (size_t)n_queries * max_hits * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);

    printf("\n=== Sparse KV Page Selection (%u queries, page_size=16 tokens) ===\n", n_queries);
    printf("%-14s | %10s | %10s | %10s | %8s | %11s\n",
           "Ctx (Pages)", "BVH Build", "SSBO BF", "RA Query", "Speedup", "Hits(BF/RA)");
    printf("---------------+------------+------------+------------+----------+------------\n");

    for (int pi = 0; pi < 5; ++pi) {
        uint32_t n_pages = page_counts[pi];
        // Generate n_pages 3D AABBs distributed on a shell of radius ~[5, 25], box half-extent ~0.35
        VkAabbPositionsKHR* h_aabb_rt = (VkAabbPositionsKHR*)malloc((size_t)n_pages * sizeof(VkAabbPositionsKHR));
        float* h_aabb_ssbo = (float*)malloc((size_t)n_pages * 8 * sizeof(float));
        for (uint32_t i = 0; i < n_pages; ++i) {
            float x = rand_sym(), y = rand_sym(), z = rand_sym();
            float inv = 1.0f / (sqrtf(x * x + y * y + z * z) + 1e-6f);
            float r = 5.0f + rand_u01() * 20.0f;
            float cx = x * inv * r, cy = y * inv * r, cz = z * inv * r;
            float e = 0.35f;
            h_aabb_rt[i].minX = cx - e; h_aabb_rt[i].minY = cy - e; h_aabb_rt[i].minZ = cz - e;
            h_aabb_rt[i].maxX = cx + e; h_aabb_rt[i].maxY = cy + e; h_aabb_rt[i].maxZ = cz + e;
            h_aabb_ssbo[i * 8 + 0] = cx - e; h_aabb_ssbo[i * 8 + 1] = cy - e; h_aabb_ssbo[i * 8 + 2] = cz - e; h_aabb_ssbo[i * 8 + 3] = 0.0f;
            h_aabb_ssbo[i * 8 + 4] = cx + e; h_aabb_ssbo[i * 8 + 5] = cy + e; h_aabb_ssbo[i * 8 + 6] = cz + e; h_aabb_ssbo[i * 8 + 7] = 0.0f;
        }

        Buf b_aabb_ssbo = make_buf(&f, dev, &mp, (size_t)n_pages * 8 * 4,
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        Buf b_aabb_rt = make_buf(&f, dev, &mp, (size_t)n_pages * sizeof(VkAabbPositionsKHR),
                                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1);
        upload_buf(&f, dev, queue, cmd, h_aabb_ssbo, &b_aabb_ssbo, &mp);
        upload_buf(&f, dev, queue, cmd, h_aabb_rt, &b_aabb_rt, &mp);

        // Build BLAS (AABBs)
        VkAccelerationStructureGeometryKHR blas_geom = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        blas_geom.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
        blas_geom.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
        blas_geom.geometry.aabbs.data.deviceAddress = b_aabb_rt.addr;
        blas_geom.geometry.aabbs.stride = sizeof(VkAabbPositionsKHR);

        VkAccelerationStructureBuildGeometryInfoKHR blas_bgi = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        blas_bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        blas_bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        blas_bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        blas_bgi.geometryCount = 1;
        blas_bgi.pGeometries = &blas_geom;

        VkAccelerationStructureBuildSizesInfoKHR blas_sz = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        f.getASBuildSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &blas_bgi, &n_pages, &blas_sz);

        Buf b_blas = make_buf(&f, dev, &mp, blas_sz.accelerationStructureSize,
                              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1);
        Buf b_scratch = make_buf(&f, dev, &mp, blas_sz.buildScratchSize + 4096,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1);

        VkAccelerationStructureCreateInfoKHR blas_ci = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        blas_ci.buffer = b_blas.buf;
        blas_ci.size = blas_sz.accelerationStructureSize;
        blas_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
        CHECK_VK(f.createAS(dev, &blas_ci, NULL, &blas));

        blas_bgi.dstAccelerationStructure = blas;
        blas_bgi.scratchData.deviceAddress = b_scratch.addr;
        VkAccelerationStructureBuildRangeInfoKHR blas_rng = {n_pages, 0, 0, 0};
        const VkAccelerationStructureBuildRangeInfoKHR* p_blas_rng = &blas_rng;

        // Time BLAS build
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        CHECK_VK(f.resetCmd(cmd, 0));
        CHECK_VK(f.beginCmd(cmd, &bi));
        f.cmdResetQuery(cmd, qp, 0, 2);
        f.cmdWriteTs(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        f.cmdBuildAS(cmd, 1, &blas_bgi, &p_blas_rng);
        f.cmdWriteTs(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        CHECK_VK(f.endCmd(cmd));
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        CHECK_VK(f.queueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        CHECK_VK(f.queueWaitIdle(queue));
        uint64_t ts_build[2] = {0, 0};
        CHECK_VK(f.getQueryResults(dev, qp, 0, 2, sizeof(ts_build), ts_build, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double build_us = (double)(ts_build[1] - ts_build[0]) * (double)props.limits.timestampPeriod / 1000.0;

        // Build TLAS (1 instance referencing BLAS)
        VkAccelerationStructureDeviceAddressInfoKHR adai = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        adai.accelerationStructure = blas;
        VkDeviceAddress blas_addr = f.getASDevAddr(dev, &adai);

        VkAccelerationStructureInstanceKHR inst_data = {0};
        inst_data.transform.matrix[0][0] = 1.0f;
        inst_data.transform.matrix[1][1] = 1.0f;
        inst_data.transform.matrix[2][2] = 1.0f;
        inst_data.mask = 0xFF;
        inst_data.flags = VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
        inst_data.accelerationStructureReference = blas_addr;

        Buf b_inst = make_buf(&f, dev, &mp, sizeof(inst_data),
                              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1);
        upload_buf(&f, dev, queue, cmd, &inst_data, &b_inst, &mp);

        VkAccelerationStructureGeometryKHR tlas_geom = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        tlas_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tlas_geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        tlas_geom.geometry.instances.data.deviceAddress = b_inst.addr;

        VkAccelerationStructureBuildGeometryInfoKHR tlas_bgi = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        tlas_bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tlas_bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        tlas_bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        tlas_bgi.geometryCount = 1;
        tlas_bgi.pGeometries = &tlas_geom;

        uint32_t one = 1;
        VkAccelerationStructureBuildSizesInfoKHR tlas_sz = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        f.getASBuildSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tlas_bgi, &one, &tlas_sz);

        Buf b_tlas = make_buf(&f, dev, &mp, tlas_sz.accelerationStructureSize,
                              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1);
        Buf b_tscratch = make_buf(&f, dev, &mp, tlas_sz.buildScratchSize + 4096,
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1);

        VkAccelerationStructureCreateInfoKHR tlas_ci = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        tlas_ci.buffer = b_tlas.buf;
        tlas_ci.size = tlas_sz.accelerationStructureSize;
        tlas_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
        CHECK_VK(f.createAS(dev, &tlas_ci, NULL, &tlas));

        tlas_bgi.dstAccelerationStructure = tlas;
        tlas_bgi.scratchData.deviceAddress = b_tscratch.addr;
        VkAccelerationStructureBuildRangeInfoKHR tlas_rng = {1, 0, 0, 0};
        const VkAccelerationStructureBuildRangeInfoKHR* p_tlas_rng = &tlas_rng;

        CHECK_VK(f.resetCmd(cmd, 0));
        CHECK_VK(f.beginCmd(cmd, &bi));
        f.cmdBuildAS(cmd, 1, &tlas_bgi, &p_tlas_rng);
        CHECK_VK(f.endCmd(cmd));
        CHECK_VK(f.queueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        CHECK_VK(f.queueWaitIdle(queue));

        // Update descriptors
        VkDescriptorBufferInfo d_aabb = {b_aabb_ssbo.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo d_rays = {b_rays.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo d_cbf  = {b_cnt_bf.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo d_hbf  = {b_hit_bf.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo d_crq  = {b_cnt_rq.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo d_hrq  = {b_hit_rq.buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSetAccelerationStructureKHR d_tlas = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        d_tlas.accelerationStructureCount = 1;
        d_tlas.pAccelerationStructures = &tlas;

        VkWriteDescriptorSet wbf[4] = {0};
        wbf[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wbf[0].dstSet = ds_bf; wbf[0].dstBinding = 0; wbf[0].descriptorCount = 1; wbf[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wbf[0].pBufferInfo = &d_aabb;
        wbf[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wbf[1].dstSet = ds_bf; wbf[1].dstBinding = 1; wbf[1].descriptorCount = 1; wbf[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wbf[1].pBufferInfo = &d_rays;
        wbf[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wbf[2].dstSet = ds_bf; wbf[2].dstBinding = 2; wbf[2].descriptorCount = 1; wbf[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wbf[2].pBufferInfo = &d_cbf;
        wbf[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wbf[3].dstSet = ds_bf; wbf[3].dstBinding = 3; wbf[3].descriptorCount = 1; wbf[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wbf[3].pBufferInfo = &d_hbf;
        f.updateDescSets(dev, 4, wbf, 0, NULL);

        VkWriteDescriptorSet wrq[4] = {0};
        wrq[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wrq[0].dstSet = ds_rq; wrq[0].dstBinding = 0; wrq[0].descriptorCount = 1; wrq[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR; wrq[0].pNext = &d_tlas;
        wrq[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wrq[1].dstSet = ds_rq; wrq[1].dstBinding = 1; wrq[1].descriptorCount = 1; wrq[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wrq[1].pBufferInfo = &d_rays;
        wrq[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wrq[2].dstSet = ds_rq; wrq[2].dstBinding = 2; wrq[2].descriptorCount = 1; wrq[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wrq[2].pBufferInfo = &d_crq;
        wrq[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wrq[3].dstSet = ds_rq; wrq[3].dstBinding = 3; wrq[3].descriptorCount = 1; wrq[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wrq[3].pBufferInfo = &d_hrq;
        f.updateDescSets(dev, 4, wrq, 0, NULL);

        struct { uint32_t np, nq, mh; float tmax; } pc = {n_pages, n_queries, max_hits, 30.0f};
        double t_bf[40], t_rq[40];
        for (int it = -5; it < 40; ++it) {
            // Brute-force
            CHECK_VK(f.resetCmd(cmd, 0));
            CHECK_VK(f.beginCmd(cmd, &bi));
            f.cmdFillBuf(cmd, b_cnt_bf.buf, 0, n_queries * 4, 0);
            VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            f.cmdBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            f.cmdResetQuery(cmd, qp, 0, 2);
            f.cmdBindPipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bf);
            f.cmdBindDS(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_bf, 0, 1, &ds_bf, 0, NULL);
            f.cmdPushConst(cmd, pl_bf, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
            f.cmdWriteTs(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            f.cmdDispatch(cmd, (n_pages + 63u) / 64u, n_queries, 1);
            f.cmdWriteTs(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            CHECK_VK(f.endCmd(cmd));
            CHECK_VK(f.queueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            CHECK_VK(f.queueWaitIdle(queue));
            if (it >= 0) {
                uint64_t ts[2]; CHECK_VK(f.getQueryResults(dev, qp, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                t_bf[it] = (double)(ts[1] - ts[0]) * (double)props.limits.timestampPeriod / 1000.0;
            }

            // Ray Query
            CHECK_VK(f.resetCmd(cmd, 0));
            CHECK_VK(f.beginCmd(cmd, &bi));
            f.cmdResetQuery(cmd, qp, 0, 2);
            f.cmdBindPipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rq);
            f.cmdBindDS(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_rq, 0, 1, &ds_rq, 0, NULL);
            f.cmdPushConst(cmd, pl_rq, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
            f.cmdWriteTs(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
            f.cmdDispatch(cmd, (n_queries + 31u) / 32u, 1, 1);
            f.cmdWriteTs(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
            CHECK_VK(f.endCmd(cmd));
            CHECK_VK(f.queueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            CHECK_VK(f.queueWaitIdle(queue));
            if (it >= 0) {
                uint64_t ts[2]; CHECK_VK(f.getQueryResults(dev, qp, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                t_rq[it] = (double)(ts[1] - ts[0]) * (double)props.limits.timestampPeriod / 1000.0;
            }
        }
        qsort(t_bf, 40, sizeof(double), cmp_double);
        qsort(t_rq, 40, sizeof(double), cmp_double);

        uint32_t* c_bf = (uint32_t*)malloc(n_queries * sizeof(uint32_t));
        uint32_t* c_rq = (uint32_t*)malloc(n_queries * sizeof(uint32_t));
        download_buf(&f, dev, queue, cmd, &b_cnt_bf, c_bf, &mp);
        download_buf(&f, dev, queue, cmd, &b_cnt_rq, c_rq, &mp);
        uint32_t sum_bf = 0, sum_rq = 0;
        for (uint32_t q = 0; q < n_queries; ++q) { sum_bf += c_bf[q]; sum_rq += c_rq[q]; }
        free(c_bf); free(c_rq);

        char lbl[32];
        snprintf(lbl, sizeof(lbl), "%uK (%u)", (n_pages * 16u) / 1024u, n_pages);
        printf("%-14s | %7.2f us | %7.2f us | %7.2f us | %6.2fx | %5u/%-5u\n",
               lbl, build_us, t_bf[20], t_rq[20], t_bf[20] / t_rq[20], sum_bf, sum_rq);

        f.destroyAS(dev, tlas, NULL);
        f.destroyAS(dev, blas, NULL);
        free_buf(&f, dev, &b_tlas); free_buf(&f, dev, &b_tscratch); free_buf(&f, dev, &b_inst);
        free_buf(&f, dev, &b_blas); free_buf(&f, dev, &b_scratch);
        free_buf(&f, dev, &b_aabb_ssbo); free_buf(&f, dev, &b_aabb_rt);
        free(h_aabb_rt); free(h_aabb_ssbo);
    }

    free_buf(&f, dev, &b_rays);
    free_buf(&f, dev, &b_cnt_bf); free_buf(&f, dev, &b_hit_bf);
    free_buf(&f, dev, &b_cnt_rq); free_buf(&f, dev, &b_hit_rq);
    f.destroyPipe(dev, pipe_bf, NULL); f.destroyPipe(dev, pipe_rq, NULL);
    f.destroyPipeLayout(dev, pl_bf, NULL); f.destroyPipeLayout(dev, pl_rq, NULL);
    f.destroyDSLayout(dev, dsl_bf, NULL); f.destroyDSLayout(dev, dsl_rq, NULL);
    f.destroyDescPool(dev, dpool, NULL);
    f.destroyQueryPool(dev, qp, NULL);
    f.destroyCmdPool(dev, cpool, NULL);
    f.destroyDevice(dev, NULL);
    f.destroyInstance(inst, NULL);
    return 0;
}
