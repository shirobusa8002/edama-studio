#pragma once
#include "ggml.h"
#include "ggml-backend.h"

struct edama_expert;
edama_expert * edama_layer(int layer, ggml_tensor * input, ggml_tensor * up, ggml_tensor * down);
void edama_start(ggml_tensor *, const ggml_tensor *, int, int, void *);
void edama_join(ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int, int, void *);

ggml_backend_t edama_backend(edama_expert *, ggml_backend_sched_t);
[[noreturn]] void edama_signal(ggml_tensor *, const ggml_tensor *, int, int, void *);
[[noreturn]] void edama_wait(ggml_tensor *, const ggml_tensor *, int, int, void *);
