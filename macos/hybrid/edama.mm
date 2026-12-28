// Single model, single decode slot. Each launch and join are dependencies in
// the GGML graph. The worker owns its inputs even if the graph is cancelled.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include "edama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

namespace {
constexpr int width = 2688, intermediate = 3712;
int predictions = 0, fallbacks = 0, loaded = 0, greatest_layer = -1;
void report() {
    const char * path = getenv("EDAMA_ANE_STATS");
    if (!path) return;
    NSString *dest = [NSString stringWithUTF8String:path];
    NSData *data = [NSJSONSerialization dataWithJSONObject:@{
        @"loaded_layers": @(loaded), @"predictions": @(predictions), @"fallbacks": @(fallbacks)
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

void edama_join(ggml_tensor *dst, const ggml_tensor *routed, const ggml_tensor *, int, int, void *user) {
    auto e = static_cast<edama_expert *>(user);
    dispatch_group_wait(e->group, DISPATCH_TIME_FOREVER);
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
    const auto src = static_cast<const float *>(routed->data);
    auto out = static_cast<float *>(dst->data);
    for (int i = 0; i < width; ++i) out[i] = src[i] + e->result[i];
    if (e->layer == greatest_layer) { @autoreleasepool { report(); } }
}
