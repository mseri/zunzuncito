/* gpu.h — Metal backend interface (Apple silicon / Intel Mac with a Metal GPU).
 *
 * Only the quantised matvec/matmul is offloaded -- q4_0, q8_0, tq2 and q4a, one
 * kernel each -- which is ~95% of the arithmetic: the attention projections, the
 * dense MLP, and the expert GEMMs. (gemma4 is q4_0 throughout; lfm25's apex gradient
 * makes its always-on tensors q8_0, hence the second kernel; maple is ternary
 * throughout with a 4-bit affine embedding/head, hence the other two.)
 *
 * Attention, routing, the KV codec and the expert cache stay on the CPU on purpose:
 * they are small, branchy, or I/O-bound, and at a 4-8 GB budget this engine is
 * disk-bound anyway (~800 MB of expert reads per token against 7.6 GFLOP of compute),
 * so moving arithmetic to the GPU does not help you wait on NVMe.
 *
 * Metal pays for itself in two places:
 *   * prefill, which is batched and genuinely compute-bound;
 *   * a 16 GB machine, where the whole container is resident, there is no disk in
 *     the loop, and the ~400 GB/s of unified memory bandwidth beats the CPU's ~100.
 * Expect little from it during 4 GB decode.
 *
 * Expert slots and the dense blob are aligned to the runtime page size and wrapped
 * with newBufferWithBytesNoCopy, so the GPU reads the same pages the streaming cache
 * filled. There is no host->device copy anywhere in the hot path; one would cost more
 * than the matmul saves.
 *
 * The Metal kernel consumes f32 activations and decodes q4_0 weights on the fly, so
 * it is numerically equivalent to the CPU's q40_dot_f32: it matches the COLI_F32ACT
 * reference path and is more accurate than the default int8 activation path.
 * `--check-gpu` diffs the two and prints the max relative error; run it once on your
 * machine before trusting any output.
 *
 * Every entry point is fallible. No Metal device, a shader compile failure or a
 * buffer allocation failure all leave gpu_init returning 0 and the engine running
 * entirely on the CPU, so correctness never depends on Metal.
 */
#ifndef COLI_GPU_H
#define COLI_GPU_H

#include <stdint.h>
#include <stddef.h>

/* Weight formats the kernels speak. The values match lfm25.c's and maple.c's FMT_*
 * on purpose so either engine can pass its tensor format straight through.
 *
 * TQ2 and Q4A are maple's, and unlike the q4_0/q8_0 pair they are not two tiers of
 * one idea: tq2 is the ternary body of the model (one f32 scale per output ROW, so
 * the kernel's inner loop is a pure accumulation with no per-block scale to decode),
 * q4a the 4-bit affine format holding its embedding table, lm_head and FlashHead
 * centroids. See tq2.h for both layouts. */
#define GPU_FMT_Q40 1
#define GPU_FMT_Q80 2
#define GPU_FMT_TQ2 3
#define GPU_FMT_Q4A 4

typedef struct {
    unsigned long long dispatches, commits, waits, activation_bytes, fallbacks;
} GpuCounts;

#ifdef COLI_METAL

#ifdef __cplusplus
extern "C" {
#endif

/* 1 if a Metal device exists and the shaders compiled. Safe to call always. */
int  gpu_init(void);
void gpu_shutdown(void);
int  gpu_ready(void);
const char *gpu_name(void);

/* Only mapped weights need a page-multiple allocation. n stays logical. */
size_t gpu_capacity(size_t n);
void *gpu_alloc(size_t n, size_t *capacity);
int gpu_map(const void *p, size_t n, size_t capacity);
void gpu_unmap(const void *p);
int gpu_check_bounds(void);
GpuCounts gpu_counts(void);
void gpu_report(GpuCounts start, GpuCounts split, int generated, int enabled);

/* y[S,O] = W[O,I] (q4_0) * x[S,I] (f32), row-major, I % 32 == 0.
 * W must lie inside a previously gpu_map'd region. Returns 0 if it could not run,
 * and the caller falls back to the CPU. */
int  gpu_q40_matmul(float *y, const uint8_t *W, const float *x, int O, int I, int S);

/* Same, for any GPU_FMT_* above. Returns 0 (caller falls back to the CPU) for any
 * other format, if that kernel failed to compile, or if the shape does not divide
 * the format's group (32 for q4_0/q8_0, 64 for tq2/q4a).
 *
 * For GPU_FMT_TQ2, `W` is the whole tensor -- the O row scales first, then the code
 * rows -- because that is how tq2.h lays it out and how maple binds it; the kernel
 * derives both halves from O. */
int  gpu_matmul(int fmt, float *y, const uint8_t *W, const float *x,
                int O, int I, int S);

#ifdef __cplusplus
}
#endif

#else
/* Non-Apple builds, or Metal explicitly disabled: every entry point becomes a no-op
 * that declines. gemma4.c then needs no #ifdefs in its hot path -- it asks the GPU,
 * is told no, and runs on the CPU. */
static inline int  gpu_init(void)        { return 0; }
static inline void gpu_shutdown(void)    { }
static inline int  gpu_ready(void)       { return 0; }
static inline const char *gpu_name(void) { return "none"; }
static inline size_t gpu_capacity(size_t n) { return n; }
static inline void *gpu_alloc(size_t n, size_t *capacity) { (void)n; *capacity = 0; return NULL; }
static inline int gpu_map(const void *p, size_t n, size_t c) { (void)p; (void)n; (void)c; return 0; }
static inline void gpu_unmap(const void *p) { (void)p; }
static inline int gpu_check_bounds(void) { return 0; }
static inline GpuCounts gpu_counts(void) { GpuCounts c = {0}; return c; }
static inline void gpu_report(GpuCounts a, GpuCounts b, int n, int enabled) {
    (void)a; (void)b; (void)n; (void)enabled;
}
static inline int  gpu_q40_matmul(float *y, const uint8_t *W, const float *x,
                                  int O, int I, int S) {
    (void)y; (void)W; (void)x; (void)O; (void)I; (void)S; return 0;
}
static inline int  gpu_matmul(int fmt, float *y, const uint8_t *W, const float *x,
                              int O, int I, int S) {
    (void)fmt; (void)y; (void)W; (void)x; (void)O; (void)I; (void)S; return 0;
}
#endif /* COLI_METAL */

/* If page allocation fails, preserve the normal CPU allocation; capacity zero
 * tells gpu_map not to expose those bytes to Metal. */
static inline void *gpu_weight_alloc(size_t n, size_t *cap, int enabled,
                                     void *(*cpu_alloc)(size_t)) {
    *cap = 0;
    void *p = enabled ? gpu_alloc(n, cap) : NULL;
    return p ? p : cpu_alloc(n);
}

#endif /* COLI_GPU_H */
