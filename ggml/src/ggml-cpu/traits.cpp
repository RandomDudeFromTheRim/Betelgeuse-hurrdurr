#include "traits.h"

#include "ggml-backend-impl.h"
#include "ggml-backend.h"

namespace ggml::cpu {
tensor_traits::~tensor_traits() {}

extra_buffer_type::~extra_buffer_type() {}
}  // namespace ggml::cpu

bool ggml_cpu_extra_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) {
    for (auto extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra     = (ggml::cpu::extra_buffer_type *) extra->context;
            auto tensor_traits = buf_extra->get_tensor_traits(op);
            if (tensor_traits && tensor_traits->compute_forward(params, op)) {
                return true;
            }
        }
    }
    return false;
}

bool ggml_cpu_extra_work_size(int n_threads, const struct ggml_tensor * op, size_t * size) {
    for (auto extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra     = (ggml::cpu::extra_buffer_type *) extra->context;
            auto tensor_traits = buf_extra->get_tensor_traits(op);
            if (tensor_traits && tensor_traits->work_size(n_threads, op, *size)) {
                return true;
            }
        }
    }
    return false;
}

bool ggml_cpu_extra_mul_mat_id_swiglu(const struct ggml_compute_params * params,
                                      struct ggml_tensor * gate_op,
                                      struct ggml_tensor * up_op,
                                      struct ggml_tensor * glu_op) {
    for (auto extra : ggml_backend_cpu_get_extra_buffer_types()) {
        if (extra && extra->context) {
            auto buf_extra = (ggml::cpu::extra_buffer_type *) extra->context;
            auto t_gate    = buf_extra->get_tensor_traits(gate_op);
            auto t_up      = buf_extra->get_tensor_traits(up_op);
            if (t_gate && t_gate == t_up &&
                t_gate->compute_forward_mul_mat_id_swiglu(params, gate_op, up_op, glu_op)) {
                return true;
            }
        }
    }
    return false;
}
