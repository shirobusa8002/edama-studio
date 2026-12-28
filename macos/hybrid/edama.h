#pragma once
#include "ggml.h"

struct edama_expert;
edama_expert * edama_layer(int layer, ggml_tensor * input, ggml_tensor * up, ggml_tensor * down);
void edama_start(ggml_tensor *, const ggml_tensor *, int, int, void *);
void edama_join(ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int, int, void *);
