// Thin C++ HIP Module launcher for ace_flash_kernels_gfx1030.hsaco
// Compiled with standard g++ against libamdhip64.so (no hipcc required).
// Every launch uses hipModuleLaunchKernel on the caller's PyTorch HIP stream
// -> zero Python overhead and 100% HIP-Graph capturable.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>

typedef void* hipModule_t;
typedef void* hipFunction_t;
typedef void* hipStream_t;
typedef void* hipGraph_t;
typedef void* hipGraphExec_t;
typedef int hipError_t;

typedef hipError_t (*pfn_hipModuleLoad)(hipModule_t*, const char*);
typedef hipError_t (*pfn_hipModuleGetFunction)(hipFunction_t*, hipModule_t, const char*);
typedef hipError_t (*pfn_hipModuleLaunchKernel)(
    hipFunction_t f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes, hipStream_t stream,
    void** kernelParams, void** extra
);
typedef hipError_t (*pfn_hipStreamBeginCapture)(hipStream_t, int);
typedef hipError_t (*pfn_hipStreamEndCapture)(hipStream_t, hipGraph_t*);
typedef hipError_t (*pfn_hipGraphInstantiate)(hipGraphExec_t*, hipGraph_t, void*, char*, size_t);
typedef hipError_t (*pfn_hipGraphLaunch)(hipGraphExec_t, hipStream_t);
typedef hipError_t (*pfn_hipGraphDestroy)(hipGraph_t);

static pfn_hipModuleLoad fn_hipModuleLoad = nullptr;
static pfn_hipModuleGetFunction fn_hipModuleGetFunction = nullptr;
static pfn_hipModuleLaunchKernel fn_hipModuleLaunchKernel = nullptr;
static pfn_hipStreamBeginCapture fn_hipStreamBeginCapture = nullptr;
static pfn_hipStreamEndCapture fn_hipStreamEndCapture = nullptr;
static pfn_hipGraphInstantiate fn_hipGraphInstantiate = nullptr;
static pfn_hipGraphLaunch fn_hipGraphLaunch = nullptr;
static pfn_hipGraphDestroy fn_hipGraphDestroy = nullptr;

static hipModule_t g_mod = nullptr;
static hipFunction_t f_gdn_conv1d_update = nullptr;
static hipFunction_t f_gdn_delta_decode = nullptr;
static hipFunction_t f_gdn_conv_delta_seq = nullptr;
static hipFunction_t f_gemv_w4a16_gated_rmsnorm_resid = nullptr;
static hipFunction_t f_gated_rmsnorm_batched = nullptr;
static hipFunction_t f_qwen35_decode_qkv_prep = nullptr;
static hipFunction_t f_qwen35_batched_qkv_prep = nullptr;
static hipFunction_t f_flash_decode_gqa4_d256_s1 = nullptr;
static hipFunction_t f_gemv_w4a16_gated_o_splits = nullptr;
static hipFunction_t f_loop_proj_scale = nullptr;
static hipFunction_t f_loop_orthoinj = nullptr;
static hipFunction_t f_snake_beta_1d = nullptr;
static hipFunction_t f_snake_beta_2d = nullptr;
static hipFunction_t f_window_rep_penalty = nullptr;

static int load_fn(hipFunction_t* out, const char* name) {
    hipError_t err = fn_hipModuleGetFunction(out, g_mod, name);
    if (err != 0) {
        fprintf(stderr, "[ace_flash] hipModuleGetFunction(%s) failed: %d\n", name, err);
        return -1;
    }
    return 0;
}

extern "C" {

int ace_flash_init(const char* libhip_path, const char* hsaco_path) {
    void* h = dlopen(libhip_path, RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        fprintf(stderr, "[ace_flash] dlopen(%s) failed: %s\n", libhip_path, dlerror());
        return -1;
    }
    fn_hipModuleLoad = (pfn_hipModuleLoad)dlsym(h, "hipModuleLoad");
    fn_hipModuleGetFunction = (pfn_hipModuleGetFunction)dlsym(h, "hipModuleGetFunction");
    fn_hipModuleLaunchKernel = (pfn_hipModuleLaunchKernel)dlsym(h, "hipModuleLaunchKernel");
    fn_hipStreamBeginCapture = (pfn_hipStreamBeginCapture)dlsym(h, "hipStreamBeginCapture");
    fn_hipStreamEndCapture = (pfn_hipStreamEndCapture)dlsym(h, "hipStreamEndCapture");
    fn_hipGraphInstantiate = (pfn_hipGraphInstantiate)dlsym(h, "hipGraphInstantiate");
    fn_hipGraphLaunch = (pfn_hipGraphLaunch)dlsym(h, "hipGraphLaunch");
    fn_hipGraphDestroy = (pfn_hipGraphDestroy)dlsym(h, "hipGraphDestroy");
    if (!fn_hipModuleLoad || !fn_hipModuleGetFunction || !fn_hipModuleLaunchKernel) {
        fprintf(stderr, "[ace_flash] failed to resolve HIP module symbols\n");
        return -2;
    }
    hipError_t err = fn_hipModuleLoad(&g_mod, hsaco_path);
    if (err != 0) {
        fprintf(stderr, "[ace_flash] hipModuleLoad(%s) failed: %d\n", hsaco_path, err);
        return -3;
    }
    int rc = 0;
    rc |= load_fn(&f_gdn_conv1d_update, "gdn_conv1d_update_fp16_kernel");
    rc |= load_fn(&f_gdn_delta_decode, "gdn_delta_decode_fp16_kernel");
    rc |= load_fn(&f_gdn_conv_delta_seq, "gdn_conv_delta_seq_fp16_kernel");
    rc |= load_fn(&f_gemv_w4a16_gated_rmsnorm_resid, "gemv_w4a16_gated_rmsnorm_resid_kernel");
    rc |= load_fn(&f_gated_rmsnorm_batched, "gated_rmsnorm_batched_fp16_kernel");
    rc |= load_fn(&f_qwen35_decode_qkv_prep, "qwen35_decode_qkv_prep_kernel");
    rc |= load_fn(&f_qwen35_batched_qkv_prep, "qwen35_batched_qkv_prep_kernel");
    rc |= load_fn(&f_flash_decode_gqa4_d256_s1, "flash_decode_gqa4_d256_stage1_kernel");
    rc |= load_fn(&f_gemv_w4a16_gated_o_splits, "gemv_w4a16_gated_o_from_splits_kernel");
    rc |= load_fn(&f_loop_proj_scale, "loop_proj_scale_fp16_kernel");
    rc |= load_fn(&f_loop_orthoinj, "loop_orthoinj_fp16_kernel");
    rc |= load_fn(&f_snake_beta_1d, "snake_beta_1d_fp16_kernel");
    rc |= load_fn(&f_snake_beta_2d, "snake_beta_2d_fp16_kernel");
    rc |= load_fn(&f_window_rep_penalty, "window_rep_penalty_fp32_kernel");
    return rc;
}

void launch_gdn_conv1d_update(
    void* raw_qkv, void* conv_state, void* conv_w, void* mixed_out,
    int conv_dim, void* stream
) {
    void* args[] = {&raw_qkv, &conv_state, &conv_w, &mixed_out, &conv_dim};
    unsigned int blocks = (conv_dim + 255) / 256;
    fn_hipModuleLaunchKernel(f_gdn_conv1d_update, blocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

void launch_gdn_delta_decode(
    void* mixed, void* raw_beta, void* raw_a, void* rec_state,
    void* A_log, void* dt_bias, void* y_out,
    int num_heads, int key_dim, int val_dim, void* stream
) {
    void* args[] = {&mixed, &raw_beta, &raw_a, &rec_state, &A_log, &dt_bias, &y_out,
                    &num_heads, &key_dim, &val_dim};
    fn_hipModuleLaunchKernel(f_gdn_delta_decode, num_heads, val_dim / 8, 1, key_dim, 1, 1, 0, stream, args, nullptr);
}

void launch_gdn_conv_delta_seq(
    void* raw_qkv, void* raw_beta, void* raw_a, void* conv_w,
    void* A_log, void* dt_bias, void* y_out,
    void* q_refiner_out, void* final_conv_state, void* final_rec_state,
    int S, int num_heads, int key_dim, int val_dim, int rev, void* stream
) {
    void* args[] = {&raw_qkv, &raw_beta, &raw_a, &conv_w, &A_log, &dt_bias, &y_out,
                    &q_refiner_out, &final_conv_state, &final_rec_state,
                    &S, &num_heads, &key_dim, &val_dim, &rev};
    fn_hipModuleLaunchKernel(f_gdn_conv_delta_seq, num_heads, val_dim / 8, 1, key_dim, 1, 1, 0, stream, args, nullptr);
}

void launch_gemv_w4a16_gated_rmsnorm_resid(
    void* W_q, void* scales, void* y_in, void* z_in, void* norm_w, void* residual,
    int N, int K, float eps, void* stream
) {
    void* args[] = {&W_q, &scales, &y_in, &z_in, &norm_w, &residual, &N, &K, &eps};
    unsigned int blocks = (N + 7) / 8;
    fn_hipModuleLaunchKernel(f_gemv_w4a16_gated_rmsnorm_resid, blocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

void launch_gated_rmsnorm_batched(
    void* y_in, void* z_in, void* norm_w, void* out,
    int total_heads, float eps, void* stream
) {
    void* args[] = {&y_in, &z_in, &norm_w, &out, &total_heads, &eps};
    fn_hipModuleLaunchKernel(f_gated_rmsnorm_batched, total_heads, 1, 1, 32, 1, 1, 0, stream, args, nullptr);
}

void launch_qwen35_decode_qkv_prep(
    void* qkv, void* q_norm_w, void* k_norm_w, void* cos_table, void* sin_table,
    void* pos_ptr, void* q_out, void* gate_out, void* k_cache, void* v_cache,
    int num_q_heads, int num_kv_heads, int head_dim, int half_rot, int max_seq, float eps, void* stream
) {
    void* args[] = {&qkv, &q_norm_w, &k_norm_w, &cos_table, &sin_table,
                    &pos_ptr, &q_out, &gate_out, &k_cache, &v_cache,
                    &num_q_heads, &num_kv_heads, &head_dim, &half_rot, &max_seq, &eps};
    fn_hipModuleLaunchKernel(f_qwen35_decode_qkv_prep, num_q_heads + num_kv_heads, 1, 1, 128, 1, 1, 0, stream, args, nullptr);
}

void launch_qwen35_batched_qkv_prep(
    void* q_gate, void* k_in, void* v_in, void* q_norm_w, void* k_norm_w,
    void* cos_table, void* sin_table, void* q_out, void* k_out, void* v_out, void* gate_out,
    int S, int num_q_heads, int num_kv_heads, int head_dim, int half_rot, float eps, void* stream
) {
    void* args[] = {&q_gate, &k_in, &v_in, &q_norm_w, &k_norm_w,
                    &cos_table, &sin_table, &q_out, &k_out, &v_out, &gate_out,
                    &S, &num_q_heads, &num_kv_heads, &head_dim, &half_rot, &eps};
    fn_hipModuleLaunchKernel(f_qwen35_batched_qkv_prep, num_q_heads + num_kv_heads, S, 1, 128, 1, 1, 0, stream, args, nullptr);
}

void launch_flash_decode_gqa4_d256_s1(
    void* Q, void* K_cache, void* V_cache, void* partial_O, void* partial_L, void* partial_M,
    void* pos_ptr, int max_seq, int num_splits, float scale, void* stream
) {
    void* args[] = {&Q, &K_cache, &V_cache, &partial_O, &partial_L, &partial_M,
                    &pos_ptr, &max_seq, &num_splits, &scale};
    fn_hipModuleLaunchKernel(f_flash_decode_gqa4_d256_s1, 2, num_splits, 1, 128, 1, 1, 0, stream, args, nullptr);
}

void launch_gemv_w4a16_gated_o_splits(
    void* W_q, void* scales, void* partial_O, void* partial_L, void* partial_M,
    void* gate_sig, void* residual, int N, int K, int num_splits, void* stream
) {
    void* args[] = {&W_q, &scales, &partial_O, &partial_L, &partial_M,
                    &gate_sig, &residual, &N, &K, &num_splits};
    unsigned int blocks = (N + 7) / 8;
    fn_hipModuleLaunchKernel(f_gemv_w4a16_gated_o_splits, blocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

void launch_loop_proj_scale(
    void* W, void* x, void* scale, void* write_out, int H, void* stream
) {
    void* args[] = {&W, &x, &scale, &write_out, &H};
    unsigned int blocks = (H + 7) / 8;
    fn_hipModuleLaunchKernel(f_loop_proj_scale, blocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

void launch_loop_orthoinj(
    void* state_base, void* decay, void* write, void* out, void* pos_ptr,
    int H, float eps, void* stream
) {
    void* args[] = {&state_base, &decay, &write, &out, &pos_ptr, &H, &eps};
    fn_hipModuleLaunchKernel(f_loop_orthoinj, 1, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

void launch_snake_beta_1d(
    void* x, void* alpha, void* inv_beta, void* out, int C, int T, int total, void* stream
) {
    void* args[] = {&x, &alpha, &inv_beta, &out, &C, &T, &total};
    unsigned int blocks = (total + 255) / 256;
    fn_hipModuleLaunchKernel(f_snake_beta_1d, blocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

void launch_snake_beta_2d(
    void* x, void* alpha, void* inv_beta, void* out, int F_bins, int total, void* stream
) {
    void* args[] = {&x, &alpha, &inv_beta, &out, &F_bins, &total};
    unsigned int blocks = (total + 255) / 256;
    fn_hipModuleLaunchKernel(f_snake_beta_2d, blocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

void launch_window_rep_penalty(
    void* logits, void* hist, int win_len, int vocab_offset, int vocab_size, float penalty, void* stream
) {
    void* args[] = {&logits, &hist, &win_len, &vocab_offset, &vocab_size, &penalty};
    fn_hipModuleLaunchKernel(f_window_rep_penalty, 1, 1, 1, 128, 1, 1, 0, stream, args, nullptr);
}

int ace_hip_graph_begin_capture(void* stream) {
    return fn_hipStreamBeginCapture(stream, 0); // hipStreamCaptureModeGlobal = 0
}

void* ace_hip_graph_end_capture(void* stream) {
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    if (fn_hipStreamEndCapture(stream, &graph) != 0 || !graph) return nullptr;
    if (fn_hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != 0) {
        fn_hipGraphDestroy(graph);
        return nullptr;
    }
    fn_hipGraphDestroy(graph);
    return exec;
}

int ace_hip_graph_launch(void* graph_exec, void* stream) {
    return fn_hipGraphLaunch(graph_exec, stream);
}

} // extern "C"
