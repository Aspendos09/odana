// Heap() for both builds (see heap.h).
//
// WASM: bump allocation from __heap_base upward, growing linear memory with
// memory.grow; reset moves the top back. No libc.
// Native: every allocation is its own malloc block, linked into a list so
// ResetHeap() can free them all.
//
// Extending: keep both branches behind the same two functions; a third target
// (e.g. aarch64 with huge pages) gets its own #if branch.

#include "base/heap.h"

#if !defined(__wasm__)
#include <stdlib.h>
#endif

namespace odana {
namespace {

#if defined(__wasm__)

constexpr uint64_t kPageBytes = 65536;          // WASM memory page
constexpr uint64_t kAddressSpace = 1ull << 32;  // wasm32 limit

extern "C" unsigned char __heap_base;

/// Bump allocator over the module's linear memory.
class WasmHeap final : public Allocator {
 public:
  void* Allocate(uint64_t bytes, uint64_t alignment) override {
    if (top_ == 0) top_ = reinterpret_cast<uintptr_t>(&__heap_base);
    const uint64_t start = (uint64_t(top_) + alignment - 1) & ~(alignment - 1);
    if (bytes > kAddressSpace || start + bytes > kAddressSpace) return nullptr;
    const uint64_t end = start + bytes;
    const uint64_t have = uint64_t(__builtin_wasm_memory_size(0)) * kPageBytes;
    if (end > have) {
      const uint64_t pages = (end - have + kPageBytes - 1) / kPageBytes;
      if (__builtin_wasm_memory_grow(0, pages) == size_t(-1)) return nullptr;
    }
    top_ = uintptr_t(end);
    return reinterpret_cast<void*>(uintptr_t(start));
  }

  void Reset() { top_ = 0; }

 private:
  uintptr_t top_ = 0;
};

WasmHeap heap;

#else

/// malloc-backed allocator; every block is remembered for ResetHeap().
class NativeHeap final : public Allocator {
 public:
  void* Allocate(uint64_t bytes, uint64_t alignment) override {
    constexpr uint64_t kHeader = sizeof(Block);
    if (bytes > UINT64_MAX - kHeader - alignment) return nullptr;
    auto* block =
        static_cast<Block*>(malloc(size_t(kHeader + bytes + alignment)));
    if (block == nullptr) return nullptr;
    block->next = blocks_;
    blocks_ = block;
    const uintptr_t raw = reinterpret_cast<uintptr_t>(block) + kHeader;
    return reinterpret_cast<void*>((raw + alignment - 1) & ~(alignment - 1));
  }

  void Reset() {
    while (blocks_ != nullptr) {
      Block* next = blocks_->next;
      free(blocks_);
      blocks_ = next;
    }
  }

 private:
  struct Block {
    Block* next;
    uint64_t pad;  // keeps the payload 16-byte aligned before alignment
  };
  Block* blocks_ = nullptr;
};

NativeHeap heap;

#endif

}  // namespace

Allocator& Heap() { return heap; }

void ResetHeap() { heap.Reset(); }

}  // namespace odana
