#pragma once

#include "llama-adapter.h"
#include "ggml-cpp.h"

#include <memory>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_cparams;

// staging buffers for the prefill expert prefetch: device mirrors of the host expert tensors,
// filled by ggml_internal_cache_fill nodes in the graph while the previous layer computes
// (see llm_graph_context::build_moe_ffn). Layer il reads the mirrors of slot il % 2, which the
// fill of layer il wrote and the fills of the layers il + 2, il + 4, ... write again in turn.
struct llama_expert_prefetch {
    ggml_backend_t backend = nullptr; // the device that computes the layers and reads the mirrors

    ggml_context_ptr        ctx; // the mirrors and the fill lists
    ggml_backend_buffer_ptr buf;

    struct layer {
        std::vector<ggml_tensor *> hosts;   // the host expert tensors of the layer, in role order
        std::vector<ggml_tensor *> mirrors; // the slot mirrors the fills write and the matmuls read
        std::vector<ggml_tensor *> lists;   // identity fill lists I32 [n_expert, 2], one per host
        bool prefilled = false;             // the fill of the layer before issued for this layer, false for the first MoE layer after a dense one
    };

    std::vector<layer> layers; // by il, empty for the layers without prefetched experts

    std::unordered_map<const ggml_tensor *, ggml_tensor *> map; // host tensor -> mirror
};

// the staging buffers if the model and the devices allow the prefetch, nullptr otherwise
std::unique_ptr<llama_expert_prefetch> llama_expert_prefetch_init(
        llama_model & model,
        const std::vector<ggml_backend_t> & backends,
        const llama_cparams & cparams,
        const llama_adapter_loras * loras);