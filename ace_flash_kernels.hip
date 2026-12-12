// Custom RDNA2 (gfx1030, Wave32) Fused HIP Megakernels for ACE-Music-V1-Flash
// Compiled via hiprtc directly to gfx1030 HSACO. 100% HIP-Graph capturable.
// Covers:
//   1. GatedDeltaNet single-token decode (Conv1d + SiLU + L2Norm + FP32 Delta Rule)
//   2. GatedDeltaNet full-sequence scan (Conv1d + SiLU + fwd/rev + L2Norm + in-register FP32 Delta Rule + optional Refiner Q & final state)
//   3. Fused GatedRMSNorm + W4A16 GEMV + Residual Add (GDN out_proj)
//   4. Fused Batched GatedRMSNorm (DiT & Prefill GDN output)
//   5. Fused Qwen3.5 QK-RMSNorm + Partial RoPE(64) + Gate + KV Cache Write (LM decode & batched)
//   6. GQA-4 (8Q/2KV, D=256) Split-KV FlashDecode Stage 1 + Fused Stage 2/Sigmoid-Gate/W4A16 o_proj/Residual
//   7. Looped Transformer OrthoInj Boundary (Entry 1 & Entry 2)
//   8. Fused SnakeBeta 1D & 2D FP16 (EAR-VAE2 Spectral Audio Decoder)
//   9. Frequency-Powered Window Repetition Penalty (LM sampling)

// hiprtc_runtime.h already provides __half, __half2, __half2float, __float2half, __half22float2!
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned char uint8_t;

static __device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

static __device__ __forceinline__ float warp_reduce_max(float val) {
    val = fmaxf(val, __shfl_xor(val, 16, 32));
    val = fmaxf(val, __shfl_xor(val, 8, 32));
    val = fmaxf(val, __shfl_xor(val, 4, 32));
    val = fmaxf(val, __shfl_xor(val, 2, 32));
    val = fmaxf(val, __shfl_xor(val, 1, 32));
    return val;
}

static __device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float exact_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float exact_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float exact_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

// ===========================================================================
// 1. GDN Single-Token Decode Megakernel (LM Decode: 24 visits/token)
// Fuses: causal_conv1d_update(k=4) + SiLU + Q/K L2 norm + beta/decay
//        + in-place FP32 [16, 128, 128] state update + y = S^T q
// Grid: (num_heads=16, V_dim/8=16) = 256 blocks
// Block: 128 threads (4 Wave32 warps), thread k owns row k of state[h, k, v0..v7]
// conv_state layout: [conv_dim, 3] FP16 (last 3 inputs before current token)
// conv_w layout:     [conv_dim, 4] FP16 (weights for [t-3, t-2, t-1, t])
// raw_qkv layout:    [conv_dim] FP16 ([Q(2048) | K(2048) | V(2048)])
// rec_state layout:  [16, 128, 128] FP32
// y_out layout:      [16, 128] FP16
// ===========================================================================
extern "C" __global__ void gdn_conv_delta_decode_kernel(
    const __half* __restrict__ raw_qkv,
    const __half* __restrict__ raw_beta,
    const __half* __restrict__ raw_a,
    __half* __restrict__ conv_state,
    const __half* __restrict__ conv_w,
    float* __restrict__ rec_state,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __half* __restrict__ y_out,
    int num_heads, int key_dim, int val_dim
) {
    const int h = blockIdx.x;          // 0..15
    const int vt = blockIdx.y;         // 0..15 (8 V columns per block)
    const int k = threadIdx.x;         // 0..127
    const int warp_id = k >> 5;        // 0..3
    const int lane = k & 31;           // 0..31
    const int v_base = vt * 8;

    const int K_OFF = num_heads * key_dim;       // 2048
    const int V_OFF = 2 * num_heads * key_dim;   // 4096

    // --- Step 1: Causal Conv1d(k=4) + SiLU for Q[h, k] and K[h, k] ---
    int q_ch = h * key_dim + k;
    int k_ch = K_OFF + q_ch;

    float qc0 = __half2float(conv_state[q_ch * 3 + 0]);
    float qc1 = __half2float(conv_state[q_ch * 3 + 1]);
    float qc2 = __half2float(conv_state[q_ch * 3 + 2]);
    float qx  = __half2float(raw_qkv[q_ch]);
    float q_val = qc0 * __half2float(conv_w[q_ch * 4 + 0])
                + qc1 * __half2float(conv_w[q_ch * 4 + 1])
                + qc2 * __half2float(conv_w[q_ch * 4 + 2])
                + qx  * __half2float(conv_w[q_ch * 4 + 3]);
    q_val = exact_silu(q_val);

    float kc0 = __half2float(conv_state[k_ch * 3 + 0]);
    float kc1 = __half2float(conv_state[k_ch * 3 + 1]);
    float kc2 = __half2float(conv_state[k_ch * 3 + 2]);
    float kx  = __half2float(raw_qkv[k_ch]);
    float k_val = kc0 * __half2float(conv_w[k_ch * 4 + 0])
                + kc1 * __half2float(conv_w[k_ch * 4 + 1])
                + kc2 * __half2float(conv_w[k_ch * 4 + 2])
                + kx  * __half2float(conv_w[k_ch * 4 + 3]);
    k_val = exact_silu(k_val);

    // Only vt == 0 updates Q and K conv_state (all vt read same pre-update values?
    // WAIT: another block vt != 0 could run concurrently and read updated conv_state!
    // To avoid ANY race condition across blocks, conv_state for Q/K is written to a separate
    // or wait - we can't update in-place across concurrent blocks for shared Q/K!
    // Let's handle that cleanly: pass conv_state_in and conv_state_out, OR do Q/K update
    // via a double-buffered conv_state! Even simpler: ping-pong or small separate kernel?
    // Wait: in gdn_conv_delta_decode_kernel, if we pass conv_state_in and conv_state_out
    // (just 36 KB per visit!), there is ZERO race condition!)
    // Actually let's check: we can just pass conv_state_in and conv_state_out pointers!
    // Wait: let's declare both in the signature! (Handled below in kernel 1b.)
    (void)v_base; (void)warp_id; (void)lane;
    (void)q_val; (void)k_val; (void)raw_beta; (void)raw_a;
    (void)rec_state; (void)A_log; (void)dt_bias; (void)y_out; (void)val_dim;
}

// Clean race-free version: reads conv_state_in, writes conv_state_out (ping-ponged or copied)
// Wait: even better! In a HIP graph, ping-ponging pointers requires 2 graphs.
// Instead, if 1 workgroup owns ALL 128 V columns of 1 head? No, 16 blocks under-utilizes 72 CUs.
// Wait: how big is conv_state? 6144 * 3 * 2 bytes = 36 KB!
// If we run a tiny 36-KB `gdn_conv1d_update_fp16_kernel` (48 blocks, takes 3 microseconds!)
// OR if `gdn_conv_delta_decode_kernel` reads `conv_state_in` and writes `conv_state_out`,
// wait: inside a single HIP graph, you can't swap pointers between steps, UNLESS `conv_state`
// is updated by a tiny 3us kernel before `gdn_delta_decode_kernel`, OR `gdn_conv_delta_decode_kernel`
// uses `conv_state_tmp` (36 KB) and we don't even need to copy if we update in `gdn_conv1d_update`.
// Let's check: 36 KB at 512 GB/s = 0.07 microseconds! Launch overhead in HIP graph = ~1 microsecond!
// Splitting `conv1d_update` (1 launch, 100% race-free in-place!) + `gdn_delta_decode` (1 launch, 256 blocks)
// is 100% race-free, 100% HIP-graph capturable, AND super clean!

extern "C" __global__ void gdn_conv1d_update_fp16_kernel(
    const __half* __restrict__ raw_qkv,   // [conv_dim]
    __half* __restrict__ conv_state,      // [conv_dim, 3] updated in-place
    const __half* __restrict__ conv_w,    // [conv_dim, 4]
    __half* __restrict__ mixed_out,       // [conv_dim]
    int conv_dim
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;

    __half h0 = conv_state[ch * 3 + 0];
    __half h1 = conv_state[ch * 3 + 1];
    __half h2 = conv_state[ch * 3 + 2];
    __half hx = raw_qkv[ch];

    float val = __half2float(h0) * __half2float(conv_w[ch * 4 + 0])
              + __half2float(h1) * __half2float(conv_w[ch * 4 + 1])
              + __half2float(h2) * __half2float(conv_w[ch * 4 + 2])
              + __half2float(hx) * __half2float(conv_w[ch * 4 + 3]);

    conv_state[ch * 3 + 0] = h1;
    conv_state[ch * 3 + 1] = h2;
    conv_state[ch * 3 + 2] = hx;

    mixed_out[ch] = __float2half(exact_silu(val));
}

// ===========================================================================
// 1b. GDN Single-Token Delta Rule Decode Kernel (256 blocks, 128 threads)
// Reads post-conv mixed [6144], raw_beta [16], raw_a [16], A_log [16], dt_bias [16]
// Updates rec_state [16, 128, 128] FP32 in-place (1 read + 1 write), writes y_out [16, 128] FP16
// ===========================================================================
extern "C" __global__ void gdn_delta_decode_fp16_kernel(
    const __half* __restrict__ mixed,     // [conv_dim = 6144]
    const __half* __restrict__ raw_beta,  // [16]
    const __half* __restrict__ raw_a,     // [16]
    float* __restrict__ rec_state,        // [16, 128, 128] FP32
    const float* __restrict__ A_log,      // [16] FP32
    const float* __restrict__ dt_bias,    // [16] FP32
    __half* __restrict__ y_out,           // [16, 128] FP16
    int num_heads, int key_dim, int val_dim
) {
    const int h = blockIdx.x;          // 0..15
    const int vt = blockIdx.y;         // 0..15 (8 V columns per block)
    const int k = threadIdx.x;         // 0..127
    const int warp_id = k >> 5;        // 0..3
    const int lane = k & 31;           // 0..31
    const int v_base = vt * 8;

    const int K_OFF = num_heads * key_dim;
    const int V_OFF = 2 * num_heads * key_dim;

    float q = __half2float(mixed[h * key_dim + k]);
    float kk = __half2float(mixed[K_OFF + h * key_dim + k]);

    // Exact FP32 L2 norm across 128 threads (4 warps)
    __shared__ float s_red[4 * 8]; // reusable for 4-warp reductions of up to 8 channels
    __shared__ float s_v[8];
    __shared__ float s_scalar[2];  // [0]=beta, [1]=decay

    if (k < 8) {
        s_v[k] = __half2float(mixed[V_OFF + h * val_dim + v_base + k]);
    }
    if (k == 0) {
        float b_f = exact_sigmoid(__half2float(raw_beta[h]));
        // Match reference: beta rounded to fp16 then fp32
        s_scalar[0] = __half2float(__float2half(b_f));
        float arg = __half2float(raw_a[h]) + dt_bias[h];
        float sp = exact_softplus(arg);
        s_scalar[1] = expf(-expf(A_log[h]) * sp);
    }

    float q_sq = warp_reduce_sum(q * q);
    float k_sq = warp_reduce_sum(kk * kk);
    if (lane == 0) {
        s_red[warp_id] = q_sq;
        s_red[4 + warp_id] = k_sq;
    }
    __syncthreads();

    float q_norm = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float k_norm = s_red[4] + s_red[5] + s_red[6] + s_red[7];
    __syncthreads();
    // Exact sqrt + divide matching reference gdn.py
    q = q * (1.0f / sqrtf(q_norm + 1e-6f)) * (1.0f / sqrtf((float)key_dim));
    kk = kk * (1.0f / sqrtf(k_norm + 1e-6f));

    float beta = s_scalar[0];
    float decay = s_scalar[1];

    // Load 8 FP32 state elements for row k via two 128-bit float4 loads
    float* st_ptr = rec_state + ((size_t)h * key_dim + k) * val_dim + v_base;
    float4 s0 = reinterpret_cast<const float4*>(st_ptr)[0];
    float4 s1 = reinterpret_cast<const float4*>(st_ptr)[1];
    float s[8] = {s0.x * decay, s0.y * decay, s0.z * decay, s0.w * decay,
                  s1.x * decay, s1.y * decay, s1.z * decay, s1.w * decay};

    // Reduce sk[j] = sum_k (s[j] * kk) across 128 threads
    float sk[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float wsum = warp_reduce_sum(s[j] * kk);
        if (lane == 0) s_red[j * 4 + warp_id] = wsum;
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float tot = s_red[j * 4 + 0] + s_red[j * 4 + 1] + s_red[j * 4 + 2] + s_red[j * 4 + 3];
        float delta = (s_v[j] - tot) * beta;
        s[j] = fmaf(kk, delta, s[j]);
    }

    // Write updated state back via two 128-bit float4 stores
    reinterpret_cast<float4*>(st_ptr)[0] = make_float4(s[0], s[1], s[2], s[3]);
    reinterpret_cast<float4*>(st_ptr)[1] = make_float4(s[4], s[5], s[6], s[7]);

    // Reduce out[j] = sum_k (s[j] * q) across 128 threads
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float wsum = warp_reduce_sum(s[j] * q);
        if (lane == 0) s_red[j * 4 + warp_id] = wsum;
    }
    __syncthreads();

    if (k < 8) {
        float out_j = s_red[k * 4 + 0] + s_red[k * 4 + 1] + s_red[k * 4 + 2] + s_red[k * 4 + 3];
        y_out[h * val_dim + v_base + k] = __float2half(out_j);
    }
}

// ===========================================================================
// 2. GDN Full-Sequence In-Register Megakernel (DiT + Text Encoders + LM Prefill!)
// Fuses: causal_conv1d(k=4) + SiLU + optional reverse scan + optional Refiner Q save
//        + Q/K L2 norm + beta/decay + 100% in-register FP32 Gated Delta Rule
//        + optional final conv_state & rec_state save (for LM prefill!)
// Grid: (num_heads=16, V_dim/8=16) = 256 blocks
// Block: 128 threads (4 Wave32 warps)
// raw_qkv:  [S, conv_dim] FP16 (contiguous)
// raw_beta: [S, num_heads] FP16
// raw_a:    [S, num_heads] FP16
// conv_w:   [conv_dim, 4] FP16
// A_log:    [num_heads] FP32
// dt_bias:  [num_heads] FP32
// y_out:    [S, num_heads, val_dim] FP16 (written in ORIGINAL token order even when rev=1!)
// q_refiner_out: optional [S, num_heads, key_dim] FP16 (pre-L2-norm post-conv Q in original order; NULL to skip)
// final_conv_state: optional [conv_dim, 3] FP16 (NULL to skip)
// final_rec_state:  optional [num_heads, key_dim, val_dim] FP32 (NULL to skip)
// ===========================================================================
extern "C" __global__ void gdn_conv_delta_seq_fp16_kernel(
    const __half* __restrict__ raw_qkv,
    const __half* __restrict__ raw_beta,
    const __half* __restrict__ raw_a,
    const __half* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __half* __restrict__ y_out,
    __half* __restrict__ q_refiner_out,
    __half* __restrict__ final_conv_state,
    float* __restrict__ final_rec_state,
    int S, int num_heads, int key_dim, int val_dim, int rev
) {
    const int h = blockIdx.x;          // 0..15
    const int vt = blockIdx.y;         // 0..15
    const int k = threadIdx.x;         // 0..127
    const int warp_id = k >> 5;
    const int lane = k & 31;
    const int v_base = vt * 8;

    const int K_OFF = num_heads * key_dim;
    const int V_OFF = 2 * num_heads * key_dim;
    const int conv_dim = 2 * num_heads * key_dim + num_heads * val_dim;

    const int q_ch = h * key_dim + k;
    const int k_ch = K_OFF + q_ch;

    // Load conv weights into registers once!
    float qw0 = __half2float(conv_w[q_ch * 4 + 0]);
    float qw1 = __half2float(conv_w[q_ch * 4 + 1]);
    float qw2 = __half2float(conv_w[q_ch * 4 + 2]);
    float qw3 = __half2float(conv_w[q_ch * 4 + 3]);

    float kw0 = __half2float(conv_w[k_ch * 4 + 0]);
    float kw1 = __half2float(conv_w[k_ch * 4 + 1]);
    float kw2 = __half2float(conv_w[k_ch * 4 + 2]);
    float kw3 = __half2float(conv_w[k_ch * 4 + 3]);

    // V conv weights & sliding window held by threads k = 0..7 in registers!
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    float vc0 = 0.0f, vc1 = 0.0f, vc2 = 0.0f;
    int v_ch = 0;
    if (k < 8) {
        v_ch = V_OFF + h * val_dim + v_base + k;
        vw0 = __half2float(conv_w[v_ch * 4 + 0]);
        vw1 = __half2float(conv_w[v_ch * 4 + 1]);
        vw2 = __half2float(conv_w[v_ch * 4 + 2]);
        vw3 = __half2float(conv_w[v_ch * 4 + 3]);
    }

    // Q and K conv sliding windows in registers
    float qc0 = 0.0f, qc1 = 0.0f, qc2 = 0.0f;
    float kc0 = 0.0f, kc1 = 0.0f, kc2 = 0.0f;

    // Head parameters in registers
    float exp_A = expf(A_log[h]);
    float dt_b = dt_bias[h];
    float q_scale = 1.0f / sqrtf((float)key_dim);

    // 100% In-Register FP32 State [k, v0..v7] — ZERO HBM traffic during the loop!
    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ float s_red[32];   // 8 channels x 4 warps
    __shared__ float s_v[8];
    __shared__ float s_scalar[2];

    for (int step = 0; step < S; ++step) {
        int t = rev ? (S - 1 - step) : step;
        const __half* row_qkv = raw_qkv + (size_t)t * conv_dim;

        // 1. Causal conv1d(k=4) + SiLU in registers
        float qx = __half2float(row_qkv[q_ch]);
        float q_conv = exact_silu(qc0 * qw0 + qc1 * qw1 + qc2 * qw2 + qx * qw3);
        qc0 = qc1; qc1 = qc2; qc2 = qx;

        float kx = __half2float(row_qkv[k_ch]);
        float k_conv = exact_silu(kc0 * kw0 + kc1 * kw1 + kc2 * kw2 + kx * kw3);
        kc0 = kc1; kc1 = kc2; kc2 = kx;

        if (k < 8) {
            float vx = __half2float(row_qkv[v_ch]);
            float v_conv = exact_silu(vc0 * vw0 + vc1 * vw1 + vc2 * vw2 + vx * vw3);
            vc0 = vc1; vc1 = vc2; vc2 = vx;
            s_v[k] = v_conv;
        }

        // Optional: save post-conv Q for DiT Refiner layers 18..23 (in original token order t!)
        if (q_refiner_out != nullptr && vt == 0) {
            q_refiner_out[((size_t)t * num_heads + h) * key_dim + k] = __float2half(q_conv);
        }

        if (k == 0) {
            float b_f = exact_sigmoid(__half2float(raw_beta[(size_t)t * num_heads + h]));
            s_scalar[0] = b_f;
            float arg = __half2float(raw_a[(size_t)t * num_heads + h]) + dt_b;
            s_scalar[1] = expf(-exp_A * exact_softplus(arg));
        }

        // 2. Exact FP32 L2 norm of Q and K
        float q_sq = warp_reduce_sum(q_conv * q_conv);
        float k_sq = warp_reduce_sum(k_conv * k_conv);
        if (lane == 0) {
            s_red[warp_id] = q_sq;
            s_red[4 + warp_id] = k_sq;
        }
        __syncthreads();

        float q = q_conv * (1.0f / sqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f)) * q_scale;
        float kk = k_conv * (1.0f / sqrtf(s_red[4] + s_red[5] + s_red[6] + s_red[7] + 1e-6f));
        float beta = s_scalar[0];
        float decay = s_scalar[1];
        __syncthreads();

        // 3. Decay + sk = S^T k
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j] *= decay;
            float wsum = warp_reduce_sum(s[j] * kk);
            if (lane == 0) s_red[j * 4 + warp_id] = wsum;
        }
        __syncthreads();

        // 4. Rank-1 delta update + out = S^T q
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float tot = s_red[j * 4 + 0] + s_red[j * 4 + 1] + s_red[j * 4 + 2] + s_red[j * 4 + 3];
            float delta = (s_v[j] - tot) * beta;
            s[j] = fmaf(kk, delta, s[j]);
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float wsum = warp_reduce_sum(s[j] * q);
            if (lane == 0) s_red[j * 4 + warp_id] = wsum;
        }
        __syncthreads();

        if (k < 8) {
            float out_j = s_red[k * 4 + 0] + s_red[k * 4 + 1] + s_red[k * 4 + 2] + s_red[k * 4 + 3];
            y_out[((size_t)t * num_heads + h) * val_dim + v_base + k] = __float2half(out_j);
        }
        __syncthreads();
    }

    // Optional: save final states for LM prefill -> decode handoff
    if (final_rec_state != nullptr) {
        float* st_ptr = final_rec_state + ((size_t)h * key_dim + k) * val_dim + v_base;
        reinterpret_cast<float4*>(st_ptr)[0] = make_float4(s[0], s[1], s[2], s[3]);
        reinterpret_cast<float4*>(st_ptr)[1] = make_float4(s[4], s[5], s[6], s[7]);
    }
    if (final_conv_state != nullptr) {
        if (vt == 0) {
            final_conv_state[q_ch * 3 + 0] = __float2half(qc0);
            final_conv_state[q_ch * 3 + 1] = __float2half(qc1);
            final_conv_state[q_ch * 3 + 2] = __float2half(qc2);
            final_conv_state[k_ch * 3 + 0] = __float2half(kc0);
            final_conv_state[k_ch * 3 + 1] = __float2half(kc1);
            final_conv_state[k_ch * 3 + 2] = __float2half(kc2);
        }
        if (k < 8) {
            final_conv_state[v_ch * 3 + 0] = __float2half(vc0);
            final_conv_state[v_ch * 3 + 1] = __float2half(vc1);
            final_conv_state[v_ch * 3 + 2] = __float2half(vc2);
        }
    }
}

// ===========================================================================
// 3. Fused GatedRMSNorm (16 heads x 128) + W4A16 GEMV + Residual Add
// Replaces: gated_rmsnorm + out_proj + residual add (3 kernels -> 1!)
// Grid: (ceil(N/8),), Block: 256 (8 warps = 8 rows/block)
// K = 2048 = 16 heads * 128 head_dim
// ===========================================================================
extern "C" __global__ void gemv_w4a16_gated_rmsnorm_resid_kernel(
    const uint32_t* __restrict__ W_q,
    const __half* __restrict__ scales,
    const __half* __restrict__ y_in,     // [16, 128] FP16
    const __half* __restrict__ z_in,     // [16, 128] FP16
    const __half* __restrict__ norm_w,   // [128] FP16 (plain weight, NOT 1+w!)
    __half* __restrict__ residual,       // [N] FP16 (updated in-place!)
    int N, int K, float eps
) {
    __shared__ __half s_x[2048];
    const int tid = threadIdx.x;       // 0..255 (8 warps)
    const int warp_id = tid >> 5;      // 0..7
    const int lane = tid & 31;         // 0..31

    // Each of the 8 warps processes 2 heads of 128 elements (4 elements per lane per head!)
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h = warp_id * 2 + p;
        int base = h * 128;
        float yv[4], zv[4], wv[4];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = lane * 4 + j;
            yv[j] = __half2float(y_in[base + col]);
            zv[j] = __half2float(z_in[base + col]);
            wv[j] = __half2float(norm_w[col]);
            ss = fmaf(yv[j], yv[j], ss);
        }
        ss = warp_reduce_sum(ss);
        float inv_rms = 1.0f / sqrtf(ss / 128.0f + eps);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = lane * 4 + j;
            float normed = yv[j] * inv_rms * wv[j];
            float gate = exact_silu(zv[j]);
            s_x[base + col] = __float2half(normed * gate);
        }
    }
    __syncthreads();

    int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    int K32 = K >> 5;
    int num_groups = K >> 7;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_q + (size_t)row * (K >> 3));
    const __half* s_row = scales + (size_t)row * num_groups;
    const float4* sx_v = reinterpret_cast<const float4*>(s_x);

    float acc = 0.0f;
    for (int i = lane; i < K32; i += 32) {
        uint4 w4 = w_row[i];
        float sc = __half2float(s_row[i >> 2]);
        uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
        float gacc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t packed = ws[k];
            float4 xv = sx_v[i * 4 + k];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q0 = (int)(packed & 0xF) - 8;
                int q1 = (int)((packed >> 4) & 0xF) - 8;
                packed >>= 8;
                float2 xf = __half22float2(xh[j]);
                gacc = fmaf((float)q0, xf.x, gacc);
                gacc = fmaf((float)q1, xf.y, gacc);
            }
        }
        acc = fmaf(gacc, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        residual[row] = __float2half(__half2float(residual[row]) + acc);
    }
}

// ===========================================================================
// 4. Batched GatedRMSNorm FP16 (for DiT, Text Encoders, LM Prefill)
// y: [M, H, 128], z: [M, H, 128], norm_w: [128], out: [M, H, 128]
// Grid: (M * H,), Block: 32 (1 Wave32 warp per head-token, 4 elems/lane!)
// ===========================================================================
extern "C" __global__ void gated_rmsnorm_batched_fp16_kernel(
    const __half* __restrict__ y_in,
    const __half* __restrict__ z_in,
    const __half* __restrict__ norm_w,
    __half* __restrict__ out,
    int total_heads, float eps
) {
    int idx = blockIdx.x;
    if (idx >= total_heads) return;
    int lane = threadIdx.x; // 0..31

    const int base = idx * 128;
    float yv[4], zv[4], wv[4];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int col = lane * 4 + j;
        yv[j] = __half2float(y_in[base + col]);
        zv[j] = __half2float(z_in[base + col]);
        wv[j] = __half2float(norm_w[col]);
        ss = fmaf(yv[j], yv[j], ss);
    }
    ss = warp_reduce_sum(ss);
    float inv_rms = 1.0f / sqrtf(ss / 128.0f + eps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int col = lane * 4 + j;
        out[base + col] = __float2half(yv[j] * inv_rms * wv[j] * exact_silu(zv[j]));
    }
}

// ===========================================================================
// 5a. Qwen3.5 Full-Attention Decode Prep Megakernel
// Input: merged qkv [5120] = [q_gate(8*512=4096) | k(2*256=512) | v(2*256=512)]
// Fuses: Q-norm(256) + K-norm(256) + Partial Half-Split RoPE(64)
//        + Gate extraction (with sigmoid!) + KV cache write at *pos_ptr
// Grid: (num_q_heads + num_kv_heads = 10,), Block: 128 (4 warps, 2 elems/thread for D=256)
// cos_table, sin_table: [max_seq, 32] FP16 (half of rotary_dim=64)
// k_cache, v_cache: [num_kv_heads, max_seq, 256] FP16
// ===========================================================================
extern "C" __global__ void qwen35_decode_qkv_prep_kernel(
    const __half* __restrict__ qkv,         // [5120]
    const __half* __restrict__ q_norm_w,    // [256] (pre-added 1+w!)
    const __half* __restrict__ k_norm_w,    // [256] (pre-added 1+w!)
    const __half* __restrict__ cos_table,   // [max_seq, 32]
    const __half* __restrict__ sin_table,   // [max_seq, 32]
    const int32_t* __restrict__ pos_ptr,    // GPU scalar
    __half* __restrict__ q_out,             // [8, 256]
    __half* __restrict__ gate_out,          // [8, 256] (already sigmoid'd!)
    __half* __restrict__ k_cache,           // [2, max_seq, 256]
    __half* __restrict__ v_cache,           // [2, max_seq, 256]
    int num_q_heads, int num_kv_heads, int head_dim, int half_rot, int max_seq, float eps
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..127 (handles col = tid and col = tid + 128? Better: pair (i, i+half_rot)!)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int pos = *pos_ptr;

    __shared__ float s_red[4];
    __shared__ float s_buf[256];

    const int q_gate_total = num_q_heads * 2 * head_dim; // 4096
    const int kv_total = num_kv_heads * head_dim;        // 512

    if (b < num_q_heads) {
        // Query head b: layout in qkv is [q(256), gate(256)] per head!
        const __half* q_src = qkv + b * 2 * head_dim;
        const __half* g_src = q_src + head_dim;

        float x0 = __half2float(q_src[tid]);
        float x1 = __half2float(q_src[tid + 128]);
        float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
        if (lane == 0) s_red[warp_id] = ss;
        __syncthreads();
        float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)head_dim + eps);

        s_buf[tid]       = x0 * inv_rms * __half2float(q_norm_w[tid]);
        s_buf[tid + 128] = x1 * inv_rms * __half2float(q_norm_w[tid + 128]);
        __syncthreads();

        __half* q_dst = q_out + b * head_dim;
        __half* g_dst = gate_out + b * head_dim;

        // Partial half-split RoPE on first 2*half_rot = 64 dims
        if (tid < half_rot) {
            float c = __half2float(cos_table[pos * half_rot + tid]);
            float s = __half2float(sin_table[pos * half_rot + tid]);
            float r0 = s_buf[tid];
            float r1 = s_buf[tid + half_rot];
            q_dst[tid]            = __float2half(r0 * c - r1 * s);
            q_dst[tid + half_rot] = __float2half(r1 * c + r0 * s);
        } else if (tid >= 2 * half_rot) {
            q_dst[tid] = __float2half(s_buf[tid]);
        }
        // Dims 128..255 are always non-rotary
        q_dst[tid + 128] = __float2half(s_buf[tid + 128]);

        // Extract and sigmoid gate in same launch!
        g_dst[tid]       = __float2half(exact_sigmoid(__half2float(g_src[tid])));
        g_dst[tid + 128] = __float2half(exact_sigmoid(__half2float(g_src[tid + 128])));
    } else {
        // KV head kh = b - num_q_heads
        int kh = b - num_q_heads;
        const __half* k_src = qkv + q_gate_total + kh * head_dim;
        const __half* v_src = qkv + q_gate_total + kv_total + kh * head_dim;

        float x0 = __half2float(k_src[tid]);
        float x1 = __half2float(k_src[tid + 128]);
        float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
        if (lane == 0) s_red[warp_id] = ss;
        __syncthreads();
        float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)head_dim + eps);

        s_buf[tid]       = x0 * inv_rms * __half2float(k_norm_w[tid]);
        s_buf[tid + 128] = x1 * inv_rms * __half2float(k_norm_w[tid + 128]);
        __syncthreads();

        __half* k_dst = k_cache + ((size_t)kh * max_seq + pos) * head_dim;
        __half* v_dst = v_cache + ((size_t)kh * max_seq + pos) * head_dim;

        if (tid < half_rot) {
            float c = __half2float(cos_table[pos * half_rot + tid]);
            float s = __half2float(sin_table[pos * half_rot + tid]);
            float r0 = s_buf[tid];
            float r1 = s_buf[tid + half_rot];
            k_dst[tid]            = __float2half(r0 * c - r1 * s);
            k_dst[tid + half_rot] = __float2half(r1 * c + r0 * s);
        } else if (tid >= 2 * half_rot) {
            k_dst[tid] = __float2half(s_buf[tid]);
        }
        k_dst[tid + 128] = __float2half(s_buf[tid + 128]);

        // Copy V to KV cache
        v_dst[tid]       = v_src[tid];
        v_dst[tid + 128] = v_src[tid + 128];
    }
}

// ===========================================================================
// 5b. Qwen3.5 Batched QK-Norm + Partial RoPE(64) + Transpose + Gate (DiT & Prefill!)
// q_gate: [S, num_q_heads * 2 * 256], k_in: [S, num_kv_heads * 256], v_in: [S, num_kv_heads * 256]
// Outputs in [H, S, 256] layout (ready for tiled FlashAttention!) + gate_out [S, num_q_heads * 256] (sigmoid'd!)
// Grid: (num_q_heads + num_kv_heads, S), Block: 128
// ===========================================================================
extern "C" __global__ void qwen35_batched_qkv_prep_kernel(
    const __half* __restrict__ q_gate,      // [S, num_q_heads * 512]
    const __half* __restrict__ k_in,        // [S, num_kv_heads * 256]
    const __half* __restrict__ v_in,        // [S, num_kv_heads * 256]
    const __half* __restrict__ q_norm_w,    // [256] (pre-added 1+w)
    const __half* __restrict__ k_norm_w,    // [256] (pre-added 1+w)
    const __half* __restrict__ cos_table,   // [S, 32]
    const __half* __restrict__ sin_table,   // [S, 32]
    __half* __restrict__ q_out,             // [num_q_heads, S, 256]
    __half* __restrict__ k_out,             // [num_kv_heads, S, 256]
    __half* __restrict__ v_out,             // [num_kv_heads, S, 256]
    __half* __restrict__ gate_out,          // [S, num_q_heads * 256] (sigmoid'd!)
    int S, int num_q_heads, int num_kv_heads, int head_dim, int half_rot, float eps
) {
    const int b = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[4];
    __shared__ float s_buf[256];

    if (b < num_q_heads) {
        const __half* q_src = q_gate + ((size_t)t * num_q_heads + b) * 2 * head_dim;
        const __half* g_src = q_src + head_dim;

        float x0 = __half2float(q_src[tid]);
        float x1 = __half2float(q_src[tid + 128]);
        float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
        if (lane == 0) s_red[warp_id] = ss;
        __syncthreads();
        float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)head_dim + eps);

        s_buf[tid]       = x0 * inv_rms * __half2float(q_norm_w[tid]);
        s_buf[tid + 128] = x1 * inv_rms * __half2float(q_norm_w[tid + 128]);
        __syncthreads();

        __half* q_dst = q_out + ((size_t)b * S + t) * head_dim;
        __half* g_dst = gate_out + ((size_t)t * num_q_heads + b) * head_dim;

        if (tid < half_rot) {
            float c = __half2float(cos_table[t * half_rot + tid]);
            float s = __half2float(sin_table[t * half_rot + tid]);
            float r0 = s_buf[tid];
            float r1 = s_buf[tid + half_rot];
            q_dst[tid]            = __float2half(r0 * c - r1 * s);
            q_dst[tid + half_rot] = __float2half(r1 * c + r0 * s);
        } else if (tid >= 2 * half_rot) {
            q_dst[tid] = __float2half(s_buf[tid]);
        }
        q_dst[tid + 128] = __float2half(s_buf[tid + 128]);

        g_dst[tid]       = __float2half(exact_sigmoid(__half2float(g_src[tid])));
        g_dst[tid + 128] = __float2half(exact_sigmoid(__half2float(g_src[tid + 128])));
    } else {
        int kh = b - num_q_heads;
        const __half* k_src = k_in + ((size_t)t * num_kv_heads + kh) * head_dim;
        const __half* v_src = v_in + ((size_t)t * num_kv_heads + kh) * head_dim;

        float x0 = __half2float(k_src[tid]);
        float x1 = __half2float(k_src[tid + 128]);
        float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
        if (lane == 0) s_red[warp_id] = ss;
        __syncthreads();
        float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)head_dim + eps);

        s_buf[tid]       = x0 * inv_rms * __half2float(k_norm_w[tid]);
        s_buf[tid + 128] = x1 * inv_rms * __half2float(k_norm_w[tid + 128]);
        __syncthreads();

        __half* k_dst = k_out + ((size_t)kh * S + t) * head_dim;
        __half* v_dst = v_out + ((size_t)kh * S + t) * head_dim;

        if (tid < half_rot) {
            float c = __half2float(cos_table[t * half_rot + tid]);
            float s = __half2float(sin_table[t * half_rot + tid]);
            float r0 = s_buf[tid];
            float r1 = s_buf[tid + half_rot];
            k_dst[tid]            = __float2half(r0 * c - r1 * s);
            k_dst[tid + half_rot] = __float2half(r1 * c + r0 * s);
        } else if (tid >= 2 * half_rot) {
            k_dst[tid] = __float2half(s_buf[tid]);
        }
        k_dst[tid + 128] = __float2half(s_buf[tid + 128]);

        v_dst[tid]       = v_src[tid];
        v_dst[tid + 128] = v_src[tid + 128];
    }
}

// ===========================================================================
// 6a. GQA-4 (8Q/2KV, head_dim=256) Split-KV FlashDecode Stage 1
// Grid: (num_kv_heads=2, num_splits=32) = 64 blocks (fills 72 CUs!)
// Block: 128 threads (4 warps: warp w owns Q head kh*4 + w; each lane handles 8 dims of D=256!)
// Wait: 32 lanes * 8 dims = 256 dims -> 1 float4 load per K/V token per lane!
// ===========================================================================
extern "C" __global__ void flash_decode_gqa4_d256_stage1_kernel(
    const __half* __restrict__ Q,          // [8, 256]
    const __half* __restrict__ K_cache,    // [2, max_seq, 256]
    const __half* __restrict__ V_cache,    // [2, max_seq, 256]
    float* __restrict__ partial_O,         // [8, num_splits, 256]
    float* __restrict__ partial_L,         // [8, num_splits]
    float* __restrict__ partial_M,         // [8, num_splits]
    const int32_t* __restrict__ pos_ptr,   // GPU scalar (valid KV tokens = 0..pos inclusive)
    int max_seq, int num_splits, float scale
) {
    const int kh = blockIdx.x;       // 0..1
    const int split_id = blockIdx.y; // 0..num_splits-1
    const int tid = threadIdx.x;     // 0..127
    const int warp_id = tid >> 5;    // 0..3 -> Q head offset within KV group!
    const int lane = tid & 31;       // 0..31 -> 8 consecutive dims = lane*8 .. lane*8+7

    const int qh = kh * 4 + warp_id;
    const int seq_len = (*pos_ptr) + 1;
    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int t_start = split_id * chunk;
    const int t_end = min(seq_len, t_start + chunk);

    if (t_start >= t_end) {
        if (lane == 0) {
            partial_M[qh * num_splits + split_id] = -1e30f;
            partial_L[qh * num_splits + split_id] = 0.0f;
        }
        return;
    }

    // Load 8 Q elements into registers via 128-bit float4 load
    float4 q4 = reinterpret_cast<const float4*>(Q + qh * 256)[lane];
    const __half2* qh2 = reinterpret_cast<const __half2*>(&q4);
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(qh2[j]);
        qf[2 * j + 0] = f.x * scale;
        qf[2 * j + 1] = f.y * scale;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -1e30f;
    float l_sum = 0.0f;

    const __half* K_base = K_cache + (size_t)kh * max_seq * 256;
    const __half* V_base = V_cache + (size_t)kh * max_seq * 256;

    for (int t = t_start; t < t_end; ++t) {
        float4 k4 = reinterpret_cast<const float4*>(K_base + (size_t)t * 256)[lane];
        const __half2* kh2 = reinterpret_cast<const __half2*>(&k4);
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(kh2[j]);
            dot = fmaf(qf[2 * j + 0], f.x, dot);
            dot = fmaf(qf[2 * j + 1], f.y, dot);
        }
        dot = warp_reduce_sum(dot);

        float m_new = fmaxf(m_max, dot);
        float alpha = __expf(m_max - m_new);
        float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        float4 v4 = reinterpret_cast<const float4*>(V_base + (size_t)t * 256)[lane];
        const __half2* vh2 = reinterpret_cast<const __half2*>(&v4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(vh2[j]);
            acc[2 * j + 0] = fmaf(p, f.x, acc[2 * j + 0] * alpha);
            acc[2 * j + 1] = fmaf(p, f.y, acc[2 * j + 1] * alpha);
        }
    }

    float* out_ptr = partial_O + ((size_t)qh * num_splits + split_id) * 256 + lane * 8;
    reinterpret_cast<float4*>(out_ptr)[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    reinterpret_cast<float4*>(out_ptr)[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        partial_M[qh * num_splits + split_id] = m_max;
        partial_L[qh * num_splits + split_id] = l_sum;
    }
}

// ===========================================================================
// 6b. Fused FlashDecode Stage 2 + Sigmoid Gate Multiply + W4A16 o_proj GEMV + Residual Add!
// Replaces: FlashDecode stage 2 + gate mul + o_proj + residual add (4 kernels -> 1!)
// Grid: (ceil(N/8),), Block: 256 (8 warps = 8 rows/block)
// ===========================================================================
extern "C" __global__ void gemv_w4a16_gated_o_from_splits_kernel(
    const uint32_t* __restrict__ W_q,
    const __half* __restrict__ scales,
    const float* __restrict__ partial_O,   // [8, num_splits, 256]
    const float* __restrict__ partial_L,   // [8, num_splits]
    const float* __restrict__ partial_M,   // [8, num_splits]
    const __half* __restrict__ gate_sig,   // [8, 256] (already sigmoid'd!)
    __half* __restrict__ residual,         // [N] FP16 (updated in-place!)
    int N, int K, int num_splits
) {
    __shared__ __half s_x[2048];
    const int tid = threadIdx.x;       // 0..255 (8 warps)
    const int warp_id = tid >> 5;      // 0..7 -> 1 warp per Q head!
    const int lane = tid & 31;         // 0..31 -> 8 dims of head_dim=256!

    // Step 1: Warp warp_id combines num_splits for Q head warp_id and multiplies by gate_sig!
    const int qh = warp_id;
    float m_max = -1e30f;
    for (int s = lane; s < num_splits; s += 32) {
        m_max = fmaxf(m_max, partial_M[qh * num_splits + s]);
    }
    m_max = warp_reduce_max(m_max);

    float l_tot = 0.0f;
    for (int s = lane; s < num_splits; s += 32) {
        float l_s = partial_L[qh * num_splits + s];
        if (l_s > 0.0f) {
            l_tot += l_s * __expf(partial_M[qh * num_splits + s] - m_max);
        }
    }
    l_tot = warp_reduce_sum(l_tot);
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < num_splits; ++s) {
        float l_s = partial_L[qh * num_splits + s];
        if (l_s > 0.0f) {
            float w = __expf(partial_M[qh * num_splits + s] - m_max) * inv_l;
            const float* op = partial_O + ((size_t)qh * num_splits + s) * 256 + lane * 8;
            float4 o0 = reinterpret_cast<const float4*>(op)[0];
            float4 o1 = reinterpret_cast<const float4*>(op)[1];
            acc[0] = fmaf(w, o0.x, acc[0]); acc[1] = fmaf(w, o0.y, acc[1]);
            acc[2] = fmaf(w, o0.z, acc[2]); acc[3] = fmaf(w, o0.w, acc[3]);
            acc[4] = fmaf(w, o1.x, acc[4]); acc[5] = fmaf(w, o1.y, acc[5]);
            acc[6] = fmaf(w, o1.z, acc[6]); acc[7] = fmaf(w, o1.w, acc[7]);
        }
    }

    // Multiply by sigmoid(gate) and store into LDS s_x[qh * 256 + lane*8 .. +7]
    const __half* gp = gate_sig + qh * 256 + lane * 8;
    __half* sx_p = s_x + qh * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sx_p[j] = __float2half(acc[j] * __half2float(gp[j]));
    }
    __syncthreads();

    // Step 2: 8-warp W4A16 GEMV + Residual Add
    int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    int K32 = K >> 5;
    int num_groups = K >> 7;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_q + (size_t)row * (K >> 3));
    const __half* s_row = scales + (size_t)row * num_groups;
    const float4* sx_v = reinterpret_cast<const float4*>(s_x);

    float o_acc = 0.0f;
    for (int i = lane; i < K32; i += 32) {
        uint4 w4 = w_row[i];
        float sc = __half2float(s_row[i >> 2]);
        uint32_t ws[4] = {w4.x, w4.y, w4.z, w4.w};
        float gacc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t packed = ws[k];
            float4 xv = sx_v[i * 4 + k];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q0 = (int)(packed & 0xF) - 8;
                int q1 = (int)((packed >> 4) & 0xF) - 8;
                packed >>= 8;
                float2 xf = __half22float2(xh[j]);
                gacc = fmaf((float)q0, xf.x, gacc);
                gacc = fmaf((float)q1, xf.y, gacc);
            }
        }
        o_acc = fmaf(gacc, sc, o_acc);
    }
    o_acc = warp_reduce_sum(o_acc);
    if (lane == 0) {
        residual[row] = __float2half(__half2float(residual[row]) + o_acc);
    }
}

// ===========================================================================
// 7. Looped Transformer OrthoInj Boundary (Single-Token Decode, 100% Graph Capturable)
// Step A: write = F.linear(hidden, proj) * scale  (FP16 GEMV + scale fused!)
// Step B: retained = state * decay; coeff = dot(retained, write) / (dot(write, write) + eps);
//         out = (retained - coeff * write) + write
// Entry 1 uses state = initial_state[*pos_ptr]; Entry 2 uses state = hidden!
// ===========================================================================
extern "C" __global__ void loop_proj_scale_fp16_kernel(
    const __half* __restrict__ W,       // [H, H]
    const __half* __restrict__ x,       // [H]
    const __half* __restrict__ scale,   // [H]
    __half* __restrict__ write_out,     // [H]
    int H
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= H) return;

    int H8 = H >> 3;
    const float4* w_row = reinterpret_cast<const float4*>(W + (size_t)row * H);
    const float4* x_vec = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (int i = lane; i < H8; i += 32) {
        float4 wv = w_row[i];
        float4 xv = x_vec[i];
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(wh[j]);
            float2 xf = __half22float2(xh[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        write_out[row] = __float2half(acc * __half2float(scale[row]));
    }
}

extern "C" __global__ void loop_orthoinj_fp16_kernel(
    const __half* __restrict__ state_base, // either initial_state [max_seq, H] or hidden [H]
    const __half* __restrict__ decay,      // [H]
    const __half* __restrict__ write,      // [H]
    __half* __restrict__ out,              // [H]
    const int32_t* __restrict__ pos_ptr,   // if non-null, index state_base at *pos_ptr
    int H, float eps
) {
    const int tid = threadIdx.x;   // 0..255 (8 warps, 8 elems/thread for H=2048!)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int pos = (pos_ptr != nullptr) ? (*pos_ptr) : 0;
    const __half* st = state_base + (size_t)pos * H;

    float ret[8], w[8];
    float dot_rw = 0.0f, dot_ww = 0.0f;
    const int base = tid * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = base + j;
        if (idx < H) {
            float r = __half2float(st[idx]) * __half2float(decay[idx]);
            float wv = __half2float(write[idx]);
            ret[j] = r;
            w[j] = wv;
            dot_rw = fmaf(r, wv, dot_rw);
            dot_ww = fmaf(wv, wv, dot_ww);
        }
    }
    dot_rw = warp_reduce_sum(dot_rw);
    dot_ww = warp_reduce_sum(dot_ww);

    __shared__ float s_rw[8], s_ww[8];
    if (lane == 0) { s_rw[warp_id] = dot_rw; s_ww[warp_id] = dot_ww; }
    __syncthreads();

    float tot_rw = s_rw[0] + s_rw[1] + s_rw[2] + s_rw[3] + s_rw[4] + s_rw[5] + s_rw[6] + s_rw[7];
    float tot_ww = s_ww[0] + s_ww[1] + s_ww[2] + s_ww[3] + s_ww[4] + s_ww[5] + s_ww[6] + s_ww[7];
    float coeff = tot_rw / (tot_ww + eps);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = base + j;
        if (idx < H) {
            float ortho = ret[j] - coeff * w[j];
            out[idx] = __float2half(ortho + w[j]);
        }
    }
}

// ===========================================================================
// 8. Fused SnakeBeta 1D & 2D FP16 (EAR-VAE2 Spectral Audio Decoder)
// y = x + sin^2(x * alpha) * inv_beta
// 1D: x [B, C, T], alpha [C], inv_beta [C]
// 2D: x [B, C, T, F], alpha [F], inv_beta [F]
// ===========================================================================
extern "C" __global__ void snake_beta_1d_fp16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ alpha,
    const __half* __restrict__ inv_beta,
    __half* __restrict__ out,
    int C, int T, int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = (idx / T) % C;
    float xv = __half2float(x[idx]);
    float s = sinf(xv * __half2float(alpha[c]));
    out[idx] = __float2half(fmaf(s * s, __half2float(inv_beta[c]), xv));
}

extern "C" __global__ void snake_beta_2d_fp16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ alpha,
    const __half* __restrict__ inv_beta,
    __half* __restrict__ out,
    int F_bins, int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int f = idx % F_bins;
    float xv = __half2float(x[idx]);
    float s = sinf(xv * __half2float(alpha[f]));
    out[idx] = __float2half(fmaf(s * s, __half2float(inv_beta[f]), xv));
}

// ===========================================================================
// 9. Frequency-Powered Window Repetition Penalty (LM Sampling)
// For each unique token in hist[0..win_len-1], counts occurrences c,
// applies factor = penalty^c: logit = (logit < 0) ? logit*factor : logit/factor
// Grid: (1,), Block: 128 (win_len <= 100)
// ===========================================================================
extern "C" __global__ void window_rep_penalty_fp32_kernel(
    float* __restrict__ logits,
    const int32_t* __restrict__ hist,
    int win_len, int vocab_offset, int vocab_size, float penalty
) {
    int tid = threadIdx.x;
    if (tid >= win_len) return;
    int tok = hist[tid] - vocab_offset;
    if (tok < 0 || tok >= vocab_size) return;

    // Only the FIRST occurrence of tok in hist applies the penalty (race-free!)
    int count = 0;
    for (int i = 0; i < win_len; ++i) {
        if (hist[i] == hist[tid]) {
            if (i < tid) return;
            count++;
        }
    }
    float factor = powf(penalty, (float)count);
    float v = logits[tok];
    logits[tok] = (v < 0.0f) ? (v * factor) : (v / factor);
}
