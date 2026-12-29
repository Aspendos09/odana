// RX 6700 XT (RDNA2) Experiment 1:
// TMU Hardware Dequantization (BC4_SNORM 4-bit & RGBA8_SNORM 8-bit VkImage)
// vs SSBO (FP16, Q8_0-like, Q4_0-like) for KV-cache dot-product attention.
//
// Build (Windows exe from WSL for real RX 6700 XT):
//   zig cc -O2 -target x86_64-windows-gnu -I.zig-cache/vk_inc \
//     tools/rdna2_hw_bench/bench_tmu_kv.c -o /mnt/c/odana_tmp/bench_tmu_kv.exe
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

// Minimal Vulkan function table (loaded dynamically)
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
    PFN_vkCreateImage createImage;
    PFN_vkDestroyImage destroyImage;
    PFN_vkGetImageMemoryRequirements getImgMemReq;
    PFN_vkCreateImageView createImageView;
    PFN_vkDestroyImageView destroyImageView;
    PFN_vkCreateSampler createSampler;
    PFN_vkDestroySampler destroySampler;
    PFN_vkAllocateMemory allocMem;
    PFN_vkFreeMemory freeMem;
    PFN_vkBindBufferMemory bindBufMem;
    PFN_vkBindImageMemory bindImgMem;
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
    PFN_vkCmdCopyBufferToImage cmdCopyBufToImg;
    PFN_vkCmdBindPipeline cmdBindPipe;
    PFN_vkCmdBindDescriptorSets cmdBindDS;
    PFN_vkCmdPushConstants cmdPushConst;
    PFN_vkCmdDispatch cmdDispatch;
    PFN_vkCmdResetQueryPool cmdResetQuery;
    PFN_vkCmdWriteTimestamp cmdWriteTs;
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
    LD(createImage, vkCreateImage);
    LD(destroyImage, vkDestroyImage);
    LD(getImgMemReq, vkGetImageMemoryRequirements);
    LD(createImageView, vkCreateImageView);
    LD(destroyImageView, vkDestroyImageView);
    LD(createSampler, vkCreateSampler);
    LD(destroySampler, vkDestroySampler);
    LD(allocMem, vkAllocateMemory);
    LD(freeMem, vkFreeMemory);
    LD(bindBufMem, vkBindBufferMemory);
    LD(bindImgMem, vkBindImageMemory);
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
    LD(cmdCopyBufToImg, vkCmdCopyBufferToImage);
    LD(cmdBindPipe, vkCmdBindPipeline);
    LD(cmdBindDS, vkCmdBindDescriptorSets);
    LD(cmdPushConst, vkCmdPushConstants);
    LD(cmdDispatch, vkCmdDispatch);
    LD(cmdResetQuery, vkCmdResetQueryPool);
    LD(cmdWriteTs, vkCmdWriteTimestamp);
    #undef LD
}

// IEEE-754 float32 -> float16
static uint16_t f32_to_f16(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

// Deterministic PRNG (xorshift32) + Box-Muller Gaussian
static uint32_t g_rng = 0x12345678u;
static float rand_u01(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}
static float rand_normal(void) {
    float u1 = rand_u01(); if (u1 < 1e-6f) u1 = 1e-6f;
    float u2 = rand_u01();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

// Encode 16 normalized floats in [-1, 1] into one 64-bit BC4_SNORM block.
// If gather_layout == 0: row-major 4x4 (elem k at x=k%4, y=k/4).
// If gather_layout == 1: four 2x2 quads ordered to match textureGather(x=(0,1),y=(1,1),z=(1,0),w=(0,0)).
static uint64_t encode_bc4_snorm_block(const float vals[16], int gather_layout) {
    float arranged[16];
    if (!gather_layout) {
        memcpy(arranged, vals, sizeof(arranged));
    } else {
        // Lane quad q (0..3) at (qx=(q&1)*2, qy=(q>>1)*2):
        // textureGather returns vec4( (qx,qy+1), (qx+1,qy+1), (qx+1,qy), (qx,qy) )
        for (int q = 0; q < 4; ++q) {
            int qx = (q & 1) * 2;
            int qy = (q >> 1) * 2;
            arranged[(qy + 1) * 4 + (qx + 0)] = vals[q * 4 + 0]; // .x
            arranged[(qy + 1) * 4 + (qx + 1)] = vals[q * 4 + 1]; // .y
            arranged[(qy + 0) * 4 + (qx + 1)] = vals[q * 4 + 2]; // .z
            arranged[(qy + 0) * 4 + (qx + 0)] = vals[q * 4 + 3]; // .w
        }
    }

    float lo = arranged[0], hi = arranged[0];
    for (int i = 1; i < 16; ++i) {
        if (arranged[i] < lo) lo = arranged[i];
        if (arranged[i] > hi) hi = arranged[i];
    }
    int r0 = (int)lrintf(hi * 127.0f);
    int r1 = (int)lrintf(lo * 127.0f);
    if (r0 > 127) r0 = 127; if (r0 < -127) r0 = -127;
    if (r1 > 127) r1 = 127; if (r1 < -127) r1 = -127;
    // Force 8-level interpolation mode: r0 > r1
    if (r0 <= r1) {
        if (r0 < 127) r0 = r1 + 1;
        else r1 = r0 - 1;
    }

    float pal[8];
    pal[0] = (float)r0 / 127.0f;
    pal[1] = (float)r1 / 127.0f;
    for (int k = 2; k < 8; ++k) {
        pal[k] = ((float)(8 - k) * pal[0] + (float)(k - 1) * pal[1]) / 7.0f;
    }

    uint64_t block = ((uint64_t)(uint8_t)(int8_t)r0) | (((uint64_t)(uint8_t)(int8_t)r1) << 8);
    uint64_t indices = 0;
    for (int i = 0; i < 16; ++i) {
        int best = 0;
        float best_err = fabsf(arranged[i] - pal[0]);
        for (int k = 1; k < 8; ++k) {
            float err = fabsf(arranged[i] - pal[k]);
            if (err < best_err) { best_err = err; best = k; }
        }
        indices |= ((uint64_t)best) << (i * 3);
    }
    block |= (indices << 16);
    return block;
}

typedef struct Buf {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
    void* mapped;
} Buf;

typedef struct Img {
    VkImage img;
    VkImageView view;
    VkDeviceMemory mem;
    uint32_t w, h;
} Img;

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties* mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) return i;
    }
    fprintf(stderr, "No memory type found for req=0x%x\n", req);
    exit(1);
}

static Buf make_buf(VkFns* f, VkDevice dev, const VkPhysicalDeviceMemoryProperties* mp,
                    VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags mem_flags) {
    Buf b = {0};
    b.size = size;
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CHECK_VK(f->createBuffer(dev, &bci, NULL, &b.buf));
    VkMemoryRequirements mr = {0};
    f->getBufMemReq(dev, b.buf, &mr);
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, mem_flags);
    CHECK_VK(f->allocMem(dev, &mai, NULL, &b.mem));
    CHECK_VK(f->bindBufMem(dev, b.buf, b.mem, 0));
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

static Img make_img(VkFns* f, VkDevice dev, const VkPhysicalDeviceMemoryProperties* mp,
                    uint32_t w, uint32_t h, VkFormat fmt) {
    Img im = {0};
    im.w = w; im.h = h;
    VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent.width = w;
    ici.extent.height = h;
    ici.extent.depth = 1;
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    CHECK_VK(f->createImage(dev, &ici, NULL, &im.img));
    VkMemoryRequirements mr = {0};
    f->getImgMemReq(dev, im.img, &mr);
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    CHECK_VK(f->allocMem(dev, &mai, NULL, &im.mem));
    CHECK_VK(f->bindImgMem(dev, im.img, im.mem, 0));

    VkImageViewCreateInfo ivci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = im.img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = fmt;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.layerCount = 1;
    CHECK_VK(f->createImageView(dev, &ivci, NULL, &im.view));
    return im;
}

static void free_img(VkFns* f, VkDevice dev, Img* im) {
    if (im->view) f->destroyImageView(dev, im->view, NULL);
    if (im->img) f->destroyImage(dev, im->img, NULL);
    if (im->mem) f->freeMem(dev, im->mem, NULL);
    memset(im, 0, sizeof(*im));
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
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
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

static void upload_img(VkFns* f, VkDevice dev, VkQueue q, VkCommandBuffer cmd,
                       const void* src, size_t bytes, Img* dst, const VkPhysicalDeviceMemoryProperties* mp) {
    Buf stg = make_buf(f, dev, mp, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    memcpy(stg.mapped, src, bytes);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    CHECK_VK(f->resetCmd(cmd, 0));
    CHECK_VK(f->beginCmd(cmd, &bi));

    VkImageMemoryBarrier b1 = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b1.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b1.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b1.image = dst->img;
    b1.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b1.subresourceRange.levelCount = 1;
    b1.subresourceRange.layerCount = 1;
    b1.srcAccessMask = 0;
    b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    f->cmdBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                  0, 0, NULL, 0, NULL, 1, &b1);

    VkBufferImageCopy reg = {0};
    reg.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    reg.imageSubresource.layerCount = 1;
    reg.imageExtent.width = dst->w;
    reg.imageExtent.height = dst->h;
    reg.imageExtent.depth = 1;
    f->cmdCopyBufToImg(cmd, stg.buf, dst->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);

    VkImageMemoryBarrier b2 = b1;
    b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    f->cmdBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  0, 0, NULL, 0, NULL, 1, &b2);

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
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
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

typedef struct Metrics {
    double median_us;
    double p10_us;
    double p90_us;
    double gbps;
    double rmse;
    double max_err;
    double cos_sim;
    double attn_kl;
} Metrics;

static void compute_quality(const float* ref, const float* got, uint32_t n_heads, uint32_t seq_len, Metrics* m) {
    size_t total = (size_t)n_heads * seq_len;
    double mse = 0.0, max_e = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < total; ++i) {
        double r = ref[i], g = got[i];
        double d = fabs(r - g);
        mse += d * d;
        if (d > max_e) max_e = d;
        dot += r * g; nr += r * r; ng += g * g;
    }
    m->rmse = sqrt(mse / (double)total);
    m->max_err = max_e;
    m->cos_sim = dot / (sqrt(nr * ng) + 1e-12);

    // Attention softmax KL(P_ref || P_got) averaged across heads, scale = 1/sqrt(128)
    double scale = 1.0 / sqrt(128.0);
    double kl_sum = 0.0;
    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* rh = ref + (size_t)h * seq_len;
        const float* gh = got + (size_t)h * seq_len;
        double rmax = -1e30, gmax = -1e30;
        for (uint32_t t = 0; t < seq_len; ++t) {
            if (rh[t] * scale > rmax) rmax = rh[t] * scale;
            if (gh[t] * scale > gmax) gmax = gh[t] * scale;
        }
        double rsum = 0.0, gsum = 0.0;
        for (uint32_t t = 0; t < seq_len; ++t) {
            rsum += exp(rh[t] * scale - rmax);
            gsum += exp(gh[t] * scale - gmax);
        }
        double kl = 0.0;
        for (uint32_t t = 0; t < seq_len; ++t) {
            double pr = exp(rh[t] * scale - rmax) / rsum;
            double pg = exp(gh[t] * scale - gmax) / gsum;
            if (pr > 1e-12) kl += pr * log(pr / (pg + 1e-12));
        }
        kl_sum += kl;
    }
    m->attn_kl = kl_sum / (double)n_heads;
}

static void run_timed(VkFns* f, VkDevice dev, VkQueue q, VkCommandBuffer cmd, VkQueryPool qp,
                      double ts_ns, VkPipeline pipe, VkPipelineLayout layout, VkDescriptorSet ds,
                      const void* pc_data, uint32_t pc_size, uint32_t gx, uint32_t gy,
                      size_t bytes_moved, int warmup, int iters, Metrics* m) {
    double* times = (double*)calloc((size_t)iters, sizeof(double));
    for (int it = -warmup; it < iters; ++it) {
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        CHECK_VK(f->resetCmd(cmd, 0));
        CHECK_VK(f->beginCmd(cmd, &bi));
        f->cmdResetQuery(cmd, qp, 0, 2);
        f->cmdBindPipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        f->cmdBindDS(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, NULL);
        f->cmdPushConst(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc_data);
        f->cmdWriteTs(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        f->cmdDispatch(cmd, gx, gy, 1);
        f->cmdWriteTs(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        CHECK_VK(f->endCmd(cmd));
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        CHECK_VK(f->queueSubmit(q, 1, &si, VK_NULL_HANDLE));
        CHECK_VK(f->queueWaitIdle(q));
        if (it >= 0) {
            uint64_t ts[2] = {0, 0};
            CHECK_VK(f->getQueryResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            times[it] = (double)(ts[1] - ts[0]) * ts_ns / 1000.0; // us
        }
    }
    qsort(times, (size_t)iters, sizeof(double), cmp_double);
    m->median_us = times[iters / 2];
    m->p10_us = times[iters / 10];
    m->p90_us = times[(iters * 9) / 10];
    m->gbps = ((double)bytes_moved / 1e9) / (m->median_us / 1e6);
    free(times);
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
    for (uint32_t i = 0; i < qfc; ++i) {
        if (qfps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    }
    free(qfps);

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo dqci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqci.queueFamilyIndex = qfam;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &qprio;

    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderFloat16 = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_TRUE;
    VkPhysicalDevice16BitStorageFeatures f16s = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    f16s.storageBuffer16BitAccess = VK_TRUE;
    f16s.pNext = &f12;

    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f16s;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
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

    VkSamplerCreateInfo sci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    CHECK_VK(f.createSampler(dev, &sci, NULL, &sampler));

    // Descriptor pool
    VkDescriptorPoolSize dps[3] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 8},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
    };
    VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 16;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    CHECK_VK(f.createDescPool(dev, &dpci, NULL, &dpool));

    // Helper to create pipeline
    struct PipeWrap {
        VkDescriptorSetLayout dsl;
        VkPipelineLayout pl;
        VkPipeline pipe;
        VkDescriptorSet ds;
    };
    struct PipeWrap p_f16 = {0}, p_q8 = {0}, p_rgba8 = {0}, p_q4 = {0}, p_bc4 = {0}, p_bc4g = {0};

    // Build layouts + pipelines
    const char* names[6] = {
        "kv_dot_ssbo_f16.spv", "kv_dot_ssbo_q8.spv", "kv_dot_tmu_rgba8.spv",
        "kv_dot_ssbo_q4.spv",  "kv_dot_tmu_bc4.spv", "kv_dot_tmu_bc4_gather.spv"
    };
    struct PipeWrap* wraps[6] = {&p_f16, &p_q8, &p_rgba8, &p_q4, &p_bc4, &p_bc4g};
    for (int i = 0; i < 6; ++i) {
        VkDescriptorSetLayoutBinding b[4] = {0};
        uint32_t nb = (i == 0) ? 3u : 4u;
        b[0].binding = 0; b[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[0].descriptorCount = 1; b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        if (i == 0 || i == 1 || i == 3) {
            b[1].binding = 1; b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[1].descriptorCount = 1; b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        } else if (i == 2 || i == 4) {
            b[1].binding = 1; b[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; b[1].descriptorCount = 1; b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        } else {
            b[1].binding = 1; b[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; b[1].descriptorCount = 1; b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        b[2].binding = 2; b[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[2].descriptorCount = 1; b[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        if (nb == 4) {
            b[3].binding = 3; b[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[3].descriptorCount = 1; b[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = nb;
        dslci.pBindings = b;
        CHECK_VK(f.createDSLayout(dev, &dslci, NULL, &wraps[i]->dsl));

        VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, (i == 5) ? 16u : 8u};
        VkPipelineLayoutCreateInfo plci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &wraps[i]->dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        CHECK_VK(f.createPipeLayout(dev, &plci, NULL, &wraps[i]->pl));

        char path[512];
        snprintf(path, sizeof(path), "%s/%s", spv_dir, names[i]);
        VkShaderModule sm = load_spv(&f, dev, path);
        VkComputePipelineCreateInfo cp = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp.stage.module = sm;
        cp.stage.pName = "main";
        cp.layout = wraps[i]->pl;
        CHECK_VK(f.createComputePipes(dev, VK_NULL_HANDLE, 1, &cp, NULL, &wraps[i]->pipe));
        f.destroyShader(dev, sm, NULL);

        VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &wraps[i]->dsl;
        CHECK_VK(f.allocDescSets(dev, &dsai, &wraps[i]->ds));
    }

    const uint32_t n_heads = 8;
    const uint32_t head_dim = 128;
    const uint32_t seq_lens[3] = {4096, 16384, 32768};

    for (int s_idx = 0; s_idx < 3; ++s_idx) {
        uint32_t seq_len = seq_lens[s_idx];
        uint32_t total_toks = n_heads * seq_len; // multiple of 64
        printf("\n=== KV-Cache Dot Benchmark: n_heads=%u, head_dim=%u, seq_len=%u (total_toks=%u) ===\n",
               n_heads, head_dim, seq_len, total_toks);

        // Generate realistic LLM Q & K (Gaussian + 1% outlier channel x6.0)
        float* h_q = (float*)malloc((size_t)n_heads * head_dim * sizeof(float));
        float* h_k = (float*)malloc((size_t)total_toks * head_dim * sizeof(float));
        float* h_ref = (float*)malloc((size_t)total_toks * sizeof(float));
        float* h_out = (float*)malloc((size_t)total_toks * sizeof(float));
        for (uint32_t i = 0; i < n_heads * head_dim; ++i) h_q[i] = rand_normal() * 0.5f;
        for (uint32_t t = 0; t < total_toks; ++t) {
            for (uint32_t d = 0; d < head_dim; ++d) {
                float v = rand_normal();
                if ((d == 7 || d == 73) && (t & 3u) == 0) v *= 6.0f; // outlier channels
                h_k[(size_t)t * head_dim + d] = v;
            }
        }
        // CPU FP32 reference
        for (uint32_t h = 0; h < n_heads; ++h) {
            for (uint32_t t = 0; t < seq_len; ++t) {
                double acc = 0.0;
                const float* qh = h_q + (size_t)h * head_dim;
                const float* kt = h_k + ((size_t)h * seq_len + t) * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) acc += (double)qh[d] * (double)kt[d];
                h_ref[(size_t)h * seq_len + t] = (float)acc;
            }
        }

        // Encode all formats
        uint16_t* h_f16 = (uint16_t*)malloc((size_t)total_toks * head_dim * sizeof(uint16_t));
        uint16_t* h_sc  = (uint16_t*)malloc((size_t)total_toks * 8 * sizeof(uint16_t));
        uint32_t* h_q8  = (uint32_t*)malloc((size_t)total_toks * 32 * sizeof(uint32_t));
        uint32_t* h_q4  = (uint32_t*)malloc((size_t)total_toks * 16 * sizeof(uint32_t));

        uint32_t rows_tile = total_toks / 64u;
        // RGBA8 image: width=2048 (64 toks * 32 vec4), height=rows_tile
        uint32_t* h_img_rgba8 = (uint32_t*)malloc((size_t)2048 * rows_tile * sizeof(uint32_t));
        // BC4 image: width=2048 (64 toks * 32 texels = 512 blocks), height=rows_tile*4 (rows_tile block-rows)
        uint64_t* h_img_bc4   = (uint64_t*)malloc((size_t)512 * rows_tile * sizeof(uint64_t));
        uint64_t* h_img_bc4g  = (uint64_t*)malloc((size_t)512 * rows_tile * sizeof(uint64_t));

        for (uint32_t t = 0; t < total_toks; ++t) {
            const float* kt = h_k + (size_t)t * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) h_f16[(size_t)t * head_dim + d] = f32_to_f16(kt[d]);

            uint32_t col_tile = t & 63u;
            uint32_t row_tile = t >> 6u;

            for (uint32_t b = 0; b < 8; ++b) {
                const float* blk = kt + b * 16;
                float amax = 1e-6f;
                for (int i = 0; i < 16; ++i) if (fabsf(blk[i]) > amax) amax = fabsf(blk[i]);
                h_sc[(size_t)t * 8 + b] = f32_to_f16(amax);
                float inv = 1.0f / amax;
                float norm[16];
                for (int i = 0; i < 16; ++i) {
                    float v = blk[i] * inv;
                    if (v > 1.0f) v = 1.0f; if (v < -1.0f) v = -1.0f;
                    norm[i] = v;
                }
                // Q8 & RGBA8_SNORM
                for (int g = 0; g < 4; ++g) {
                    uint32_t packed = 0;
                    for (int j = 0; j < 4; ++j) {
                        int qv = (int)lrintf(norm[g * 4 + j] * 127.0f);
                        if (qv > 127) qv = 127; if (qv < -127) qv = -127;
                        packed |= ((uint32_t)(uint8_t)(int8_t)qv) << (j * 8);
                    }
                    h_q8[(size_t)t * 32 + b * 4 + g] = packed;
                    h_img_rgba8[(size_t)row_tile * 2048 + col_tile * 32 + b * 4 + g] = packed;
                }
                // Q4 (2 uint32 per 16 elements)
                for (int w = 0; w < 2; ++w) {
                    uint32_t packed = 0;
                    for (int j = 0; j < 8; ++j) {
                        int qv = (int)lrintf(norm[w * 8 + j] * 7.0f);
                        if (qv > 7) qv = 7; if (qv < -7) qv = -7;
                        packed |= ((uint32_t)(qv + 7) & 0xFu) << (j * 4);
                    }
                    h_q4[(size_t)t * 16 + b * 2 + w] = packed;
                }
                // BC4_SNORM (both texelFetch and textureGather layouts)
                size_t blk_idx = (size_t)row_tile * 512 + col_tile * 8 + b;
                h_img_bc4[blk_idx]  = encode_bc4_snorm_block(norm, 0);
                h_img_bc4g[blk_idx] = encode_bc4_snorm_block(norm, 1);
            }
        }

        // Create GPU buffers & images
        Buf b_q   = make_buf(&f, dev, &mp, (size_t)n_heads * head_dim * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buf b_out = make_buf(&f, dev, &mp, (size_t)total_toks * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buf b_f16 = make_buf(&f, dev, &mp, (size_t)total_toks * head_dim * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buf b_sc  = make_buf(&f, dev, &mp, (size_t)total_toks * 8 * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buf b_q8  = make_buf(&f, dev, &mp, (size_t)total_toks * 32 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        Buf b_q4  = make_buf(&f, dev, &mp, (size_t)total_toks * 16 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        Img im_rgba8 = make_img(&f, dev, &mp, 2048, rows_tile, VK_FORMAT_R8G8B8A8_SNORM);
        Img im_bc4   = make_img(&f, dev, &mp, 2048, rows_tile * 4, VK_FORMAT_BC4_SNORM_BLOCK);
        Img im_bc4g  = make_img(&f, dev, &mp, 2048, rows_tile * 4, VK_FORMAT_BC4_SNORM_BLOCK);

        upload_buf(&f, dev, queue, cmd, h_q, &b_q, &mp);
        upload_buf(&f, dev, queue, cmd, h_f16, &b_f16, &mp);
        upload_buf(&f, dev, queue, cmd, h_sc, &b_sc, &mp);
        upload_buf(&f, dev, queue, cmd, h_q8, &b_q8, &mp);
        upload_buf(&f, dev, queue, cmd, h_q4, &b_q4, &mp);
        upload_img(&f, dev, queue, cmd, h_img_rgba8, (size_t)2048 * rows_tile * 4, &im_rgba8, &mp);
        upload_img(&f, dev, queue, cmd, h_img_bc4,   (size_t)512 * rows_tile * 8,  &im_bc4,   &mp);
        upload_img(&f, dev, queue, cmd, h_img_bc4g,  (size_t)512 * rows_tile * 8,  &im_bc4g,  &mp);

        // Update descriptor sets
        VkDescriptorBufferInfo bi_q   = {b_q.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bi_out = {b_out.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bi_f16 = {b_f16.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bi_sc  = {b_sc.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bi_q8  = {b_q8.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo bi_q4  = {b_q4.buf, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo  ii_r8  = {VK_NULL_HANDLE, im_rgba8.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo  ii_bc4 = {VK_NULL_HANDLE, im_bc4.view,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo  ii_bc4g= {sampler,        im_bc4g.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

        // 0: f16
        {
            VkWriteDescriptorSet w[3] = {0};
            w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[0].dstSet = p_f16.ds; w[0].dstBinding = 0; w[0].descriptorCount = 1; w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo = &bi_q;
            w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[1].dstSet = p_f16.ds; w[1].dstBinding = 1; w[1].descriptorCount = 1; w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[1].pBufferInfo = &bi_f16;
            w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[2].dstSet = p_f16.ds; w[2].dstBinding = 2; w[2].descriptorCount = 1; w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[2].pBufferInfo = &bi_out;
            f.updateDescSets(dev, 3, w, 0, NULL);
        }
        // 1..5
        VkDescriptorBufferInfo* b1_arr[5] = {&bi_q8, NULL, &bi_q4, NULL, NULL};
        VkDescriptorImageInfo*  i1_arr[5] = {NULL, &ii_r8, NULL, &ii_bc4, &ii_bc4g};
        VkDescriptorType        t1_arr[5] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
        for (int k = 0; k < 5; ++k) {
            VkWriteDescriptorSet w[4] = {0};
            VkDescriptorSet ds = wraps[k + 1]->ds;
            w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[0].dstSet = ds; w[0].dstBinding = 0; w[0].descriptorCount = 1; w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo = &bi_q;
            w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[1].dstSet = ds; w[1].dstBinding = 1; w[1].descriptorCount = 1; w[1].descriptorType = t1_arr[k]; w[1].pBufferInfo = b1_arr[k]; w[1].pImageInfo = i1_arr[k];
            w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[2].dstSet = ds; w[2].dstBinding = 2; w[2].descriptorCount = 1; w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[2].pBufferInfo = &bi_sc;
            w[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[3].dstSet = ds; w[3].dstBinding = 3; w[3].descriptorCount = 1; w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[3].pBufferInfo = &bi_out;
            f.updateDescSets(dev, 4, w, 0, NULL);
        }

        const char* labels[6] = {
            "ssbo_f16 (16 bpw)",
            "ssbo_q8  ( 9 bpw)",
            "tmu_rgba8( 9 bpw)",
            "ssbo_q4  ( 5 bpw)",
            "tmu_bc4  ( 5 bpw)",
            "tmu_bc4_g( 5 bpw)"
        };
        size_t bytes_arr[6] = {
            (size_t)total_toks * (head_dim * 2 + 4),
            (size_t)total_toks * (head_dim * 1 + 16 + 4),
            (size_t)total_toks * (head_dim * 1 + 16 + 4),
            (size_t)total_toks * (head_dim / 2 + 16 + 4),
            (size_t)total_toks * (head_dim / 2 + 16 + 4),
            (size_t)total_toks * (head_dim / 2 + 16 + 4),
        };

        printf("%-18s | %8s | %8s | %7s | %8s | %8s | %9s | %10s\n",
               "Kernel", "med(us)", "p10-p90", "GB/s", "RMSE", "MaxErr", "CosSim", "Attn_KL");
        printf("-------------------+----------+----------+---------+----------+----------+-----------+-----------\n");

        struct { uint32_t s, h; float iw, ih; } pc = {seq_len, n_heads, 1.0f / 2048.0f, 1.0f / (float)(rows_tile * 4)};
        for (int i = 0; i < 6; ++i) {
            Metrics m = {0};
            run_timed(&f, dev, queue, cmd, qp, (double)props.limits.timestampPeriod,
                      wraps[i]->pipe, wraps[i]->pl, wraps[i]->ds,
                      &pc, (i == 5) ? 16u : 8u, (seq_len + 31u) / 32u, n_heads,
                      bytes_arr[i], 5, 30, &m);
            download_buf(&f, dev, queue, cmd, &b_out, h_out, &mp);
            compute_quality(h_ref, h_out, n_heads, seq_len, &m);
            printf("%-18s | %8.2f | %3.0f-%-4.0f | %7.1f | %8.4f | %8.3f | %9.6f | %10.6f\n",
                   labels[i], m.median_us, m.p10_us, m.p90_us, m.gbps,
                   m.rmse, m.max_err, m.cos_sim, m.attn_kl);
        }

        free_buf(&f, dev, &b_q); free_buf(&f, dev, &b_out); free_buf(&f, dev, &b_f16);
        free_buf(&f, dev, &b_sc); free_buf(&f, dev, &b_q8); free_buf(&f, dev, &b_q4);
        free_img(&f, dev, &im_rgba8); free_img(&f, dev, &im_bc4); free_img(&f, dev, &im_bc4g);
        free(h_q); free(h_k); free(h_ref); free(h_out);
        free(h_f16); free(h_sc); free(h_q8); free(h_q4);
        free(h_img_rgba8); free(h_img_bc4); free(h_img_bc4g);
    }

    for (int i = 0; i < 6; ++i) {
        f.destroyPipe(dev, wraps[i]->pipe, NULL);
        f.destroyPipeLayout(dev, wraps[i]->pl, NULL);
        f.destroyDSLayout(dev, wraps[i]->dsl, NULL);
    }
    f.destroyDescPool(dev, dpool, NULL);
    f.destroySampler(dev, sampler, NULL);
    f.destroyQueryPool(dev, qp, NULL);
    f.destroyCmdPool(dev, cpool, NULL);
    f.destroyDevice(dev, NULL);
    f.destroyInstance(inst, NULL);
    return 0;
}
