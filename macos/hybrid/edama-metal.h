#pragma once
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Only the two private GGML callbacks are Metal-capable.
bool edama_metal_op(const struct ggml_tensor * node);
void edama_metal_reserve(const struct ggml_tensor * node);
void edama_metal_encode(const struct ggml_tensor * node, void * command_buffer, void * buffer, size_t offset);

#ifdef __cplusplus
}
#endif
