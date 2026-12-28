// Single model, single decode slot. Each launch and join are dependencies in
// the GGML graph. The worker owns its inputs even if the graph is cancelled.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "edama.h"
#include "edama-metal.h"
#include "ggml-impl.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

namespace {
constexpr int width = 2688, intermediate = 3712;
std::atomic<int> predictions{0}, fallbacks{0}, metal_handoffs{0};
int loaded = 0, greatest_layer = -1;
void report() {
    const char * path = getenv("EDAMA_ANE_STATS");
    if (!path) return;
    NSString *dest = [NSString stringWithUTF8String:path];
    NSData *data = [NSJSONSerialization dataWithJSONObject:@{
        @"loaded_layers": @(loaded), @"predictions": @(predictions.load()), @"fallbacks": @(fallbacks.load()),
        @"metal_handoffs": @(metal_handoffs.load())
    } options:0 error:nil];
    [data writeToFile:dest atomically:YES];
}

// Fault path only: re-evaluate the original Q8_0 projections on CPU.
void project(const ggml_tensor * w, const float * x, float * out) {
    std::vector<uint8_t> bytes(ggml_nbytes(w));
    ggml_backend_tensor_get(w, bytes.data(), 0, bytes.size());
    std::vector<float> row(w->ne[0]);
    auto decode = ggml_get_type_traits(w->type)->to_float;
    for (int i = 0; i < w->ne[1]; ++i) {
        decode(bytes.data() + i*w->nb[1], row.data(), row.size());
        float sum = 0;
        for (int j = 0; j < w->ne[0]; ++j) sum += x[j]*row[j];
        out[i] = sum;
    }
}
}

struct edama_expert {
    int layer;
    id<MTLSharedEvent> event = nil;
    id<MTLBuffer> staging = nil;
    MTLSharedEventListener *listener = nil;
    uint64_t ticket = 0;
    MLModel * model = nil;
    MLMultiArray * input = nil;
    id<MLFeatureProvider> features = nil;
    NSString * output = nil;
    dispatch_group_t group = dispatch_group_create();
    ggml_tensor * up;
    ggml_tensor * down;
    float x[width], result[width];
    bool ok = false, disabled = false;

    bool prepare(NSString *path) {
        MLModelConfiguration *config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError *error = nil;
        model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:path] configuration:config error:&error];
        if (!model) {
            NSLog(@"Edama Core ML: %@", error);
            return false;
        }
        output = model.modelDescription.outputDescriptionsByName.allKeys.firstObject;
        input = [[MLMultiArray alloc] initWithShape:@[@1, @(width), @1, @1]
                                         dataType:MLMultiArrayDataTypeFloat16 error:&error];
        if (!input || !output) return false;
        features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
            @"x": [MLFeatureValue featureValueWithMultiArray:input]
        } error:&error];
        const char *events = getenv("EDAMA_METAL_EVENTS");
        if (features && (!events || strcmp(events, "0") != 0) && !getenv("GGML_METAL_SHARED_BUFFERS_DISABLE")) {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (device.hasUnifiedMemory) {
                event = [device newSharedEvent];
                staging = [device newBufferWithLength:sizeof(x) options:MTLResourceStorageModeShared];
                listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:
                            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0)];
            }
        }
        return features != nil;
    }

    bool predict() {
        if (disabled) return false;
        float peak = 0;
        for (float v : x) peak = std::max(peak, std::abs(v));
        float scale = 1;
        while (peak > 0 && peak*scale <= 4 && scale < 64) scale *= 2;
        auto values = static_cast<__fp16 *>(input.dataPointer);
        for (int i = 0; i < width; ++i) values[i] = x[i]*scale;
        id<MLFeatureProvider> prediction = [model predictionFromFeatures:features error:nil];
        MLMultiArray *out = [prediction featureValueForName:output].multiArrayValue;
        if (!out || out.count != width || out.dataType != MLMultiArrayDataTypeFloat16 ||
            out.shape.count != 4 || out.shape[1].intValue != width) return false;
        auto ptr = static_cast<const __fp16 *>(out.dataPointer);
        int stride = out.strides[1].intValue;
        for (int i = 0; i < width; ++i) {
            result[i] = float(ptr[i*stride])/(scale*scale);
            if (!std::isfinite(result[i])) return false;
        }
        return true;
    }
};

edama_expert * edama_layer(int layer, ggml_tensor * input, ggml_tensor * up, ggml_tensor * down) {
    const char *dir = getenv("EDAMA_ANE_DIR");
    if (!dir || input->type != GGML_TYPE_F32 || ggml_nrows(input) != 1 || input->ne[0] != width ||
        !up || !down || up->type != GGML_TYPE_Q8_0 || down->type != GGML_TYPE_Q8_0 ||
        up->ne[0] != width || up->ne[1] != intermediate || down->ne[0] != intermediate ||
        down->ne[1] != width || !ggml_is_contiguous(up) || !ggml_is_contiguous(down)) return nullptr;
    static std::map<int, std::unique_ptr<edama_expert>> layers;
    auto found = layers.find(layer);
    if (found != layers.end()) {
        // llama.cpp's memory-fit probe can create a temporary model before the live one.
        if (auto e = found->second.get()) {
            e->up = up;
            e->down = down;
        }
        return found->second.get();
    }
    @autoreleasepool {
        auto & entry = layers[layer];
        entry = std::make_unique<edama_expert>();
        entry->layer = layer;
        entry->up = up;
        entry->down = down;
        if (!entry->prepare([NSString stringWithFormat:@"%s/%d.mlmodelc", dir, layer])) {
            entry.reset();
        } else {
            ++loaded;
            greatest_layer = std::max(greatest_layer, layer);
        }
        report();
        return entry.get();
    }
}

void edama_start(ggml_tensor *dst, const ggml_tensor *a, int, int, void *user) {
    auto e = static_cast<edama_expert *>(user);
    dispatch_group_wait(e->group, DISPATCH_TIME_FOREVER);
    memcpy(e->x, a->data, sizeof(e->x));
    memcpy(dst->data, e->x, sizeof(e->x));
    dispatch_group_async(e->group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool { e->ok = e->predict(); }
    });
}

static void finish(edama_expert *e) {
    if (e->ok) {
        ++predictions;
    } else {
        e->disabled = true;
        ++fallbacks;
        float h[intermediate];
        project(e->up, e->x, h);
        for (float &v : h) v = v > 0 ? v*v : 0;
        project(e->down, h, e->result);
    }
}

void edama_join(ggml_tensor *dst, const ggml_tensor *routed, const ggml_tensor *, int, int, void *user) {
    auto e = static_cast<edama_expert *>(user);
    dispatch_group_wait(e->group, DISPATCH_TIME_FOREVER);
    finish(e);
    const auto src = static_cast<const float *>(routed->data);
    auto out = static_cast<float *>(dst->data);
    for (int i = 0; i < width; ++i) out[i] = src[i] + e->result[i];
    if (e->layer == greatest_layer) { @autoreleasepool { report(); } }
}

// These markers must be placed together on the same Metal queue. Without a
// suitable device the graph builder keeps the original CPU launch/join pair.
ggml_backend_t edama_backend(edama_expert *e, ggml_backend_sched_t sched) {
    if (!e || !e->event || !e->staging || !e->listener || !sched) return nullptr;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        auto backend = ggml_backend_sched_get_backend(sched, i);
        if (strcmp(ggml_backend_name(backend), "MTL0") == 0) return backend;
    }
    return nullptr;
}

void edama_signal(ggml_tensor *, const ggml_tensor *, int, int, void *) { GGML_ABORT("expected Metal"); }
void edama_wait(ggml_tensor *, const ggml_tensor *, int, int, void *) { GGML_ABORT("expected Metal"); }

static ggml_map_custom1_op_params marker(const ggml_tensor *node) {
    ggml_map_custom1_op_params params{};
    if (node->op == GGML_OP_MAP_CUSTOM1) memcpy(&params, node->op_params, sizeof(params));
    return params;
}

bool edama_metal_op(const ggml_tensor *node) {
    const auto fun = marker(node).fun;
    return fun == edama_signal || fun == edama_wait;
}

// Command buffers may be encoded in parallel and out of order. Assign one
// timeline value per layer in submission order before the encoders start.
void edama_metal_reserve(const ggml_tensor *node) {
    const auto params = marker(node);
    if (params.fun == edama_signal) static_cast<edama_expert *>(params.userdata)->ticket += 2;
}

void edama_metal_encode(const ggml_tensor *node, void *raw, void *buffer, size_t offset) {
    const auto params = marker(node);
    auto e = static_cast<edama_expert *>(params.userdata);
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)raw;
    id<MTLBuffer> tensor = (__bridge id<MTLBuffer>)buffer;
    // Odd values signal input availability, even values publish the result.
    // The next use of this layer is ordered behind the wait on this queue.
    const uint64_t done = e->ticket;
    GGML_ASSERT(done && tensor && ggml_nbytes(node) == sizeof(e->x));
    if (params.fun == edama_signal) {
        // Give Core ML its own copy. The router keeps the original tensor on
        // Metal, and the allocator can recycle it without racing the listener.
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:tensor sourceOffset:offset toBuffer:e->staging destinationOffset:0 size:sizeof(e->x)];
        [blit endEncoding];
        const bool last = e->layer == greatest_layer;
        [e->event notifyListener:e->listener atValue:done-1 block:^(id<MTLSharedEvent> event, uint64_t value) {
            if (value != done-1) return; // Skip stale notifications for discarded command buffers.
            @autoreleasepool {
                memcpy(e->x, e->staging.contents, sizeof(e->x));
                @try {
                    e->ok = e->predict();
                } @catch (NSException *exception) {
                    NSLog(@"Edama Core ML prediction failed: %@", exception.reason);
                    e->ok = false;
                }
                finish(e);
                memcpy(e->staging.contents, e->result, sizeof(e->result));
                ++metal_handoffs;
                event.signaledValue = done;
                if (last) report();
            }
        }];
        [cb encodeSignalEvent:e->event value:done-1];
    } else {
        // Only the consumer waits. No GPU readback of the routed result.
        [cb encodeWaitForEvent:e->event value:done];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:e->staging sourceOffset:0 toBuffer:tensor destinationOffset:offset size:sizeof(e->result)];
        [blit endEncoding];
    }
}
