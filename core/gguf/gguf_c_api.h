// Access to the file parsed by the GGUF C API (gguf_c_api.cpp), for other
// C API modules in the same build (e.g. web/wasm/engine_api.cpp).
//
// ParsedFile() is valid after odana_gguf_parse returned kOk and until
// odana_reset(); IsParsed() says whether it is.
//
// Extending: more shared state belongs in its own accessor here, not in
// globals other files reach into.

#pragma once

#include "gguf/gguf.h"

namespace odana::gguf {

bool IsParsed();
const File& ParsedFile();

}  // namespace odana::gguf
