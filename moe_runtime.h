/* Helpers shared by the streaming MoE engines. */
#ifndef MOE_RUNTIME_H
#define MOE_RUNTIME_H
#include "q40.h"
#include <stdio.h>
#include <inttypes.h>

/* The normalized expert input is identical for all top-k experts; their gate
 * outputs are not. Cache by original token row (not row within one expert).
 * pending is reset to the actual chunk length for EVERY layer forward. Prepare
 * lazily so all-GPU execution pays nothing, and a declined dispatch still has
 * a valid CPU input. Called by the generation thread, outside worker loops. */
static inline void moe_prepare_q8(const float *x, int *pending, int d,
                                  int8_t *q, float *scales) {
    int n = *pending;
    if (!n) return;
    if (n == 1) q40_quant_act(x, q, scales, d);
    else {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < n; r++)
            q40_quant_act(x + (size_t)r*d, q + (size_t)r*d,
                          scales + (size_t)r*(d/Q40_BLK), d);
    }
    *pending = 0;
}

typedef struct { int64_t hit, miss; } MoeCounts;
/* Snapshot under the generation lock in server mode. A miss is a slot fill,
 * not a token/expert pair: prefill can reuse one read across many tokens. */
static inline void moe_log_cache(FILE *out, MoeCounts start, MoeCounts split, MoeCounts end) {
    fprintf(out, "expert cache: prefill %" PRId64 " hits, %" PRId64 " misses; "
                 "decode %" PRId64 " hits, %" PRId64 " misses\n",
            split.hit-start.hit, split.miss-start.miss, end.hit-split.hit, end.miss-split.miss);
}
#endif
