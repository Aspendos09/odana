// ODANA_EXPORT: marks a C function as part of the core's public C API.
//
// WASM builds export it under its own name (export_name); native builds give
// it default visibility so the shared library exports it (ctypes, the local
// server). Use it on extern "C" functions only.
//
// Extending: a new target with other export rules gets an #elif branch.

#pragma once

#if defined(__wasm__)
#define ODANA_EXPORT(name) extern "C" __attribute__((export_name(#name)))
#else
#define ODANA_EXPORT(name) extern "C" __attribute__((visibility("default")))
#endif
