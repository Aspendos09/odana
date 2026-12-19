s = ""


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old)
    s = s.replace(old, new)


p = "native/vulkan/vk_backend.cpp"
s = open(p).read()
rep(
    """void VkBackend::Barrier() {
  VkMemoryBarrier mb{};""",
    """void VkBackend::Barrier() {
  // Compute to compute only: no transfer stage or access, so the driver need
  // not wait for or flush copy traffic (~300 of these per decoded token).
  VkMemoryBarrier mb{};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  g_vk.vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                            nullptr, 0, nullptr);
}

void VkBackend::TransferBarrier() {
  VkMemoryBarrier mb{};""",
)
# Upload: copy then barrier.
rep(
    """  g_vk.vkCmdCopyBuffer(cmd_, staging_.handle(), tensors_[t.id].buf.handle(), 1,
                       &region);
  Barrier();""",
    """  g_vk.vkCmdCopyBuffer(cmd_, staging_.handle(), tensors_[t.id].buf.handle(), 1,
                       &region);
  TransferBarrier();""",
)
# Read: barrier then copy out.
rep(
    """  BeginCmd();
  Barrier();
  const VkBufferCopy region{offset, 0, bytes};""",
    """  BeginCmd();
  TransferBarrier();
  const VkBufferCopy region{offset, 0, bytes};""",
)
# Embed: copy then barrier.
rep(
    """  g_vk.vkCmdCopyBuffer(cmd_, staging_.handle(), tensors_[out.id].buf.handle(),
                       1, &region);
  Barrier();""",
    """  g_vk.vkCmdCopyBuffer(cmd_, staging_.handle(), tensors_[out.id].buf.handle(),
                       1, &region);
  TransferBarrier();""",
)
# Fills.
rep(
    """                         VK_WHOLE_SIZE, 0u);
    Barrier();""",
    """                         VK_WHOLE_SIZE, 0u);
    TransferBarrier();""",
)
rep(
    """    g_vk.vkCmdFillBuffer(cmd_, src->handle(), 0, VK_WHOLE_SIZE, kOneFloatBits);
    Barrier();""",
    """    g_vk.vkCmdFillBuffer(cmd_, src->handle(), 0, VK_WHOLE_SIZE, kOneFloatBits);
    TransferBarrier();""",
)
open(p, "w").write(s)

p = "native/vulkan/vk_backend.h"
s = open(p).read()
import re

m = re.search(r"\n(  [^\n]*\n)*  void Barrier\(\);\n", s)
assert m, "Barrier decl"
decl = "  void Barrier();\n"
rep(
    decl,
    """  void Barrier();
  /// Barrier() plus the transfer stage: around buffer copies and fills.
  void TransferBarrier();
""",
)
open(p, "w").write(s)
print("ok")
