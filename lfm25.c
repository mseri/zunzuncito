/* lfm25.c — LiquidAI LFM2.5-8B-A1B on a small-RAM machine, by streaming experts.
 *
 * The sibling of gemma4.c, sharing its streaming machinery: an expert-granular
 * per-layer LRU instead of the OS page cache, batch-union prefill, a learned pin
 * set in usage.bin, and I/O threads. What differs is the model.
 *
 * The bet is different from gemma4's. 8.3 B params, 1.5 B active, and the experts
 * are tiny: 32 per layer at moe_intermediate_size 1792, ~5.9 MiB each at q4_0, 4
 * firing per token. A miss is cheap and a layer's whole expert set is only 32 of
 * them, so a modest cache holds a large fraction of the model. (Gemma-4, for
 * contrast: 25 GB, 3.19 MiB experts, 128 per layer.)
 *
 * Being hybrid costs the engine two things. Only 6 of the 24 layers are attention and
 * the rest hold no KV, so the KV costs a quarter of what the layer count suggests.
 * And those layers carry a recurrent conv state which, unlike a position-addressed KV
 * cache, can only be advanced forwards: prefix reuse is allowed only when the new
 * prompt strictly extends what was already absorbed (see conv_fwd, m->conv_pos).
 * Getting that wrong does not crash, it silently corrupts the state.
 *
 * Mixed precision, after apex-quant: every tensor carries its own format and matvec
 * dispatches per tensor. tools/convert_lfm25.py decides the gradient.
 *
 * No MTP. DSpark speculation is optional (--dspark): a 328 M-param block-parallel
 * drafter that conditions on hidden states pulled out of five of this model's own
 * layers. It is the one place the conv recurrence has to be undone, and the only way
 * to undo it is to have kept a copy -- see conv_snap.
 *
 * Build:  cc -O3 -march=native -fopenmp lfm25.c -lm -lpthread -o lfm25
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include <limits.h>
#include <errno.h>
#include <stdatomic.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "moe_runtime.h"
#include "lfmtok.h"
#include "kvarn.h"
#include "gpu.h"
#include "openai_json.h"
#include "openai_http.h"

#ifndef MODEL_BOS
#define MODEL_BOS "<|startoftext|>"
#define MODEL_EOS "<|endoftext|>"
#define MODEL_ID "lfm2.5-8b-a1b"
#endif

#define MAXL 64
#define MAXTOPK 16
#define MAXEXPERTS 256
/* Upper bound on a DSpark block. The shipped drafter uses 9; this bounds the KVarN
 * ring widening and the verify batch without either having to know the real number. */
#define DS_MAXBLOCK 64

/* tensor formats, as written by tools/convert_lfm25.py */
#define FMT_F32 0
#define FMT_Q40 1
#define FMT_Q80 2

/* config */
typedef struct {
    int hidden, n_layers, n_heads, head_dim, n_kv_heads;
    int n_experts, topk, moe_inter, dense_inter, n_dense_layers, conv_L;
    int vocab, ctx, slots_per_layer;
    int layer_types[MAXL];                 /* 1 = attention, 0 = short conv */
    int norm_topk_prob, use_expert_bias;
    /* FlashHead; n_clusters == 0 means the container was built without one */
    int flash_n_clusters, flash_cluster_size, flash_n_probes;
    int flash_scaled_centroids, flash_n_force;
    float eps, rope_theta, routed_scaling;
} Cfg;

/* a weight: q4_0 / q8_0 blob or f32 vector, all views into the resident dense blob */
typedef struct { int fmt; int O, I; const uint8_t *q; const float *f; } W;

typedef struct {
    W operator_norm, ffn_norm;
    W q_proj, k_proj, v_proj, o_proj, q_norm, k_norm;   /* attention layers */
#ifdef MINICPM5
    W attn_gate;
#endif
    W conv_in, conv_w, conv_out;                        /* conv layers */
    W mlp_gate, mlp_up, mlp_down;                       /* dense layers (0..ND-1) */
    W router, expert_bias;                              /* MoE layers */
} Layer;

typedef struct { int eid; uint64_t used; uint8_t *buf; int pinned, busy; } Slot;

typedef struct {
    Cfg c;
    Layer L[MAXL];
    W lm_head;
    const uint8_t *dense;   size_t dense_len;
    int efd;                                /* experts.bin */
    /* Per layer, because the apex gradient gives different layers different expert
     * formats and therefore different expert sizes. Zero on conv/dense layers. */
    int64_t esz[MAXL], gate_b[MAXL], down_b[MAXL];
    int expert_fmt[MAXL];
    int64_t *eoff;                          /* [layer*n_experts + eid] -> file offset */

    Slot *slots;                            /* [n_layers][slots_per_layer] */
    uint64_t tick;
    int64_t hit, miss;

    /* Learned hot-expert pin set. Expert usage is heavily skewed and the hot set is
     * stable across prompts, so routing is counted per (layer, expert), persisted to
     * usage.bin, and on the next run the top-N per layer are pinned into slots the
     * LRU may never evict -- a policy the OS page cache cannot express. */
    int64_t *ucount;                        /* [n_layers * n_experts] routing counts */
    int npin;                               /* pinned slots per layer */
    char usage_path[4096];

    /* KV, attention layers only (NULL on conv layers). Every attention layer is
     * full-context, LFM2.5 having no sliding window, so position t lives at index
     * t and there is no ring aliasing. With --kv the older positions are
     * KVarN-compressed a tile at a time and the most recent `rwin` stay f32. */
    float **kv_k, **kv_v;
    int **ring_pos;
    uint8_t **pk, **pv;
    Kvarn *qk, *qv;
    int rwin;                               /* f32 ring, in positions: a whole number of tiles */
    int tile;                               /* KVarN tile width, in tokens */

    /* Highest position whose KV is confirmed. Speculation writes KV for positions
     * that may be rejected, and a sealed KVarN tile is write-once: a rejected draft
     * baked into one cannot be taken back out. INT_MAX = not speculating. */
    int kv_conf;

    /* Conv recurrent state, [n_layers][(conv_L-1) * hidden], oldest position first.
     * conv_pos is how many positions have been absorbed; it is why prefix reuse is
     * restricted (see forward()). */
    float **conv_state;
    int conv_pos;

    /* Per-position snapshots of that state, [n_layers][snap_cap * (conv_L-1) * hidden],
     * written by conv_fwd while snap_on.
     *
     * Speculation is the only caller. A verify forward advances the recurrence over
     * the whole proposed block, but only an accepted prefix of it is real, and a
     * recurrence cannot be rewound -- unlike the KV cache, which is addressed by
     * absolute position and simply gets overwritten. So the state after each position
     * of the block is kept, and rejection restores the one at the accepted prefix.
     * At block 10 and 18 conv layers this is 2.9 MiB, paid once. */
    float **conv_snap;
    int snap_cap, snap_on;

    /* FlashHead: an approximate lm_head, see flash_logits(). Bound only when the
     * container carries one; use_flash is what the decode path tests. */
    W flash_centroids, flash_token_map, flash_cluster_scale, flash_force;
    int use_flash;
    /* --flash-check: run the exact head alongside and count how often the two agree.
     * The clustering is built post-hoc from the embedding table, so "does it pick the
     * same token" has to be measured on the real model rather than inferred from the
     * recall of the clustering objective. */
    int flash_check;
    long long flash_steps, flash_agree, flash_probed;
    double flash_worst;              /* max |probed logit - exact logit| */
    float *flash_exact;

    /* RoPE inverse frequencies, [head_dim/2]: they depend only on the dimension, so
     * computing them in the rotation loop cost a powf per (head, dim, pos, layer). */
    float *inv_freq;

    /* DSpark block-parallel drafter (Lfm2DSparkDraftModel), --dspark.
     *
     * Not a second model in any operational sense: it has no embedding table and no
     * lm_head of its own, borrowing both from the container, and its attention reads
     * a context built out of THIS model's intermediate hidden states. What it owns is
     * 5 Qwen3-style layers, a bigram markov head and a confidence head. */
    int dspark;                             /* drafter loaded */
    int ds_L, ds_D, ds_nh, ds_hd, ds_nkv, ds_inter, ds_vocab;
    int ds_block, ds_mask_id, ds_rank, ds_has_conf, ds_neox;
    float ds_eps, ds_theta;
    int ds_ntl, ds_tids[MAXL];              /* which of our layers it reads */
    const uint8_t *ds_blob;
    Layer ds_layers[MAXL];
    W ds_fc, ds_hidden_norm, ds_norm, ds_mk1, ds_mk2, ds_conf_w, ds_conf_b;
    float *ds_invf;
    /* Hidden states captured at ds_tids during the last forward, [ntl * cap * D].
     * The drafter conditions on the whole absorbed prefix, so prefill fills this too
     * and it is sized by the prefill batch, not by the block. */
    float *ds_th;
    int ds_th_cap;                          /* capacity, in rows */
    /* The drafter's own context cache, one entry per absolute position per draft
     * layer: [ctx * nkv * hd]. Every confirmed position's projected target hidden
     * (fc, hidden_norm, k/v_proj, k_norm, rope) is computed once here and reused by
     * every later draft block, which is what makes a draft step cheap. */
    float *ds_ck[MAXL], *ds_cv[MAXL];
    int ds_ctx_len;                         /* positions [0, len) are absorbed */
    float *dsa_cat, *dsa_h, *dsa_sx;
    int8_t *dsa_xq;
    /* Acceptance statistics, per block position as well as in total: how fast
     * acceptance decays across the block is the thing worth tuning against, and it
     * separates a weak drafter from a badly-conditioned one. */
    long long ds_steps, ds_proposed, ds_accepted;
    long long ds_pos_prop[DS_MAXBLOCK + 1], ds_pos_acc[DS_MAXBLOCK + 1];

    /* I/O threads */
    pthread_t *io;
    int n_io;
    pthread_mutex_t mu;
    pthread_cond_t cv, done;
    struct { int layer, eid, slot; } *q;
    int qcap, qhead, qtail, qcount, inflight, stop;
} M;

/* Metal is off by default here, as in gemma4: this model is 1.5 B active params over
 * ~5.9 MiB experts, so a decode step is a stream of small matvecs, and per-dispatch
 * latency plus the activation copy usually costs more than the arithmetic saved.
 * --metal turns it on. It is worth trying on prefill, where the batch is large
 * enough to amortise a dispatch, and on a machine whose whole container is resident.
 * Every GPU call can decline (returning 0) and the CPU path runs instead. */
static int g_use_gpu = 0;

/* DSpark iterative refinement. The reference drafts a block in one greedy pass;
 * since the drafter is ~25x smaller than the target, extra denoising passes are
 * nearly free relative to the verify. After a pass, positions whose drafted token
 * clears g_ds_freeze confidence are fed back as real embeddings and the rest are
 * re-masked. 0 = off, i.e. reference behaviour. */
static int g_ds_refine = 0;
static float g_ds_freeze = 0.9f;
/* Stop proposing at the first position the confidence head puts below this. 0 = off,
 * i.e. always propose the whole block, which is what the reference does. */
static float g_ds_conf = 0.0f;
/* --no-markov: drop the bigram head, to measure what it is worth. */
static int g_ds_markov = 1;

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
static void *xmalloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 4096, n ? n : 1)) { fprintf(stderr, "OOM %zu\n", n); exit(1); }
    return p;
}

/* format dispatch */
static inline int64_t fmt_row_bytes(int fmt, int I) {
    return fmt == FMT_Q40 ? q40_row_bytes(I)
         : fmt == FMT_Q80 ? q80_row_bytes(I)
         : (int64_t)I * 4;
}
/* COLI_F32ACT picks one of the two wdots below; the other is legitimately unused. */
#define MAYBE_UNUSED __attribute__((unused))

/* one weight row . int8-quantised activations */
MAYBE_UNUSED static inline float wdot(int fmt, const uint8_t *w, const int8_t *xq,
                                      const float *sx, int I) {
    return fmt == FMT_Q40 ? q40_dot(w, xq, sx, I) : q80_dot(w, xq, sx, I);
}
/* one weight row . f32 activations (COLI_F32ACT, and f32 tensors in either build) */
MAYBE_UNUSED static inline float wdot_f32(int fmt, const uint8_t *w, const float *x, int I) {
    if (fmt == FMT_Q40) return q40_dot_f32(w, x, I);
    if (fmt == FMT_Q80) return q80_dot_f32(w, x, I);
    const float *f = (const float *)w;
    double s = 0;
    for (int i = 0; i < I; i++) s += (double)f[i] * x[i];
    return (float)s;
}

/* manifest */
typedef struct { char name[96]; int64_t off, len; int fmt, O, I; } DEnt;

static W dense_bind(const DEnt *dd, int ndense, const uint8_t *blob, const char *want) {
    for (int i = 0; i < ndense; i++) {
        if (!strcmp(dd[i].name, want)) {
            W w;
            w.fmt = dd[i].fmt; w.O = dd[i].O; w.I = dd[i].I;
            w.q = blob + dd[i].off;
            w.f = (const float *)(blob + dd[i].off);
            return w;
        }
    }
    fprintf(stderr, "missing dense tensor %s\n", want);
    exit(1);
}

static void manifest(M *m, const char *dir) {
    char p[4096];
    snprintf(p, sizeof p, "%s/manifest.txt", dir);
    FILE *f = fopen(p, "r");
    if (!f) { perror(p); exit(1); }

    Cfg *c = &m->c;
    char line[1024];
    int ndense = 0, di = 0;
    DEnt *dd = NULL;

    while (fgets(line, sizeof line, f)) {
        char k[64];
        if (sscanf(line, "cfg %63s", k) == 1) {
            char *v = line + 4 + strlen(k) + 1;
            if (!strcmp(k, "layer_types")) {
                int n = 0;
                for (char *t = strtok(v, " \n"); t && n < MAXL; t = strtok(NULL, " \n"))
                    c->layer_types[n++] = atoi(t);
            }
            else if (!strcmp(k, "hidden"))          c->hidden = atoi(v);
            else if (!strcmp(k, "n_layers"))        c->n_layers = atoi(v);
            else if (!strcmp(k, "n_heads"))         c->n_heads = atoi(v);
            else if (!strcmp(k, "head_dim"))        c->head_dim = atoi(v);
            else if (!strcmp(k, "n_kv_heads"))      c->n_kv_heads = atoi(v);
            else if (!strcmp(k, "n_experts"))       c->n_experts = atoi(v);
            else if (!strcmp(k, "topk"))            c->topk = atoi(v);
            else if (!strcmp(k, "moe_inter"))       c->moe_inter = atoi(v);
            else if (!strcmp(k, "dense_inter"))     c->dense_inter = atoi(v);
            else if (!strcmp(k, "n_dense_layers"))  c->n_dense_layers = atoi(v);
            else if (!strcmp(k, "conv_L"))          c->conv_L = atoi(v);
            else if (!strcmp(k, "vocab"))           c->vocab = atoi(v);
            else if (!strcmp(k, "ctx"))             c->ctx = atoi(v);
            else if (!strcmp(k, "slots_per_layer")) c->slots_per_layer = atoi(v);
            else if (!strcmp(k, "norm_topk_prob"))  c->norm_topk_prob = atoi(v);
            else if (!strcmp(k, "use_expert_bias")) c->use_expert_bias = atoi(v);
            else if (!strcmp(k, "eps"))             c->eps = atof(v);
            else if (!strcmp(k, "rope_theta"))      c->rope_theta = atof(v);
            else if (!strcmp(k, "routed_scaling"))  c->routed_scaling = atof(v);
            else if (!strcmp(k, "flash_n_clusters"))   c->flash_n_clusters = atoi(v);
            else if (!strcmp(k, "flash_cluster_size")) c->flash_cluster_size = atoi(v);
            else if (!strcmp(k, "flash_n_probes"))     c->flash_n_probes = atoi(v);
            else if (!strcmp(k, "flash_scaled_centroids")) c->flash_scaled_centroids = atoi(v);
            else if (!strcmp(k, "flash_n_force"))      c->flash_n_force = atoi(v);
            continue;
        }
        int li, e, fm, nexp;
        long long a, bb, cc, eo;
        if (sscanf(line, "eszl %d %lld %lld %lld %d", &li, &a, &bb, &cc, &fm) == 5) {
            m->esz[li] = a; m->gate_b[li] = bb; m->down_b[li] = cc;
            m->expert_fmt[li] = fm;
            continue;
        }
        if (sscanf(line, "ndense %d", &ndense) == 1) {
            dd = calloc(ndense, sizeof *dd); continue;
        }
        if (sscanf(line, "nexpert %d", &nexp) == 1) {
            m->eoff = calloc((size_t)c->n_layers * c->n_experts, sizeof(int64_t));
            continue;
        }
        char nm[96];
        long long off, len; int fmt, O, I;
        if (sscanf(line, "dense %95s %lld %lld %d %d %d", nm, &off, &len, &fmt, &O, &I) == 6) {
            snprintf(dd[di].name, sizeof dd[di].name, "%s", nm);
            dd[di].off = off; dd[di].len = len; dd[di].fmt = fmt;
            dd[di].O = O; dd[di].I = I; di++; continue;
        }
        if (sscanf(line, "expert %d %d %lld", &li, &e, &eo) == 3) {
            m->eoff[(int64_t)li * c->n_experts + e] = eo; continue;
        }
    }
    fclose(f);

    if (c->n_experts > MAXEXPERTS) {
        fprintf(stderr, "n_experts=%d exceeds MAXEXPERTS=%d\n", c->n_experts, MAXEXPERTS);
        exit(1);
    }
    if (c->n_layers > MAXL) {
        fprintf(stderr, "n_layers=%d exceeds MAXL=%d\n", c->n_layers, MAXL);
        exit(1);
    }

    /* dense.bin: read whole -- it is the resident set */
    snprintf(p, sizeof p, "%s/dense.bin", dir);
    int fd = open(p, O_RDONLY);
    if (fd < 0) { perror(p); exit(1); }
    off_t sz = lseek(fd, 0, SEEK_END);
    size_t cap;
    uint8_t *blob = gpu_weight_alloc(sz, &cap, g_use_gpu, xmalloc);
    lseek(fd, 0, SEEK_SET);
    for (off_t o = 0; o < sz;) {
        ssize_t r = pread(fd, blob + o, sz - o, o);
        if (r <= 0) { perror("read dense"); exit(1); }
        o += r;
    }
    close(fd);
    m->dense = blob; m->dense_len = sz;
    if (g_use_gpu && !gpu_map(blob, (size_t)sz, cap)) {
        fprintf(stderr, "metal: could not map the dense blob; using CPU\n");
        g_use_gpu = 0;
    }

    /* Embedding and final norm -- stashed in a spare slot. */
    m->L[MAXL - 1].q_proj = dense_bind(dd, ndense, blob, "embed_tokens");
    m->L[MAXL - 1].o_proj = dense_bind(dd, ndense, blob, "embedding_norm");
#ifdef MINICPM5
    m->lm_head = dense_bind(dd, ndense, blob, "lm_head");
#else
    m->lm_head = m->L[MAXL - 1].q_proj;
#endif

    if (c->flash_n_clusters) {
        m->flash_centroids     = dense_bind(dd, ndense, blob, "flash_centroids");
        m->flash_token_map     = dense_bind(dd, ndense, blob, "flash_token_map");
        m->flash_cluster_scale = dense_bind(dd, ndense, blob, "flash_cluster_scale");
        m->flash_force         = dense_bind(dd, ndense, blob, "flash_force");
    }

    char nm[128];
    for (int l = 0; l < c->n_layers; l++) {
        Layer *L = &m->L[l];
        #define B(f, s) do { snprintf(nm, sizeof nm, "layers.%d." s, l); \
                             L->f = dense_bind(dd, ndense, blob, nm); } while (0)
        B(operator_norm, "operator_norm");
        B(ffn_norm, "ffn_norm");
        if (c->layer_types[l]) {
            B(q_proj, "q_proj"); B(k_proj, "k_proj"); B(v_proj, "v_proj");
            B(o_proj, "o_proj");
#ifdef MINICPM5
            B(attn_gate, "attn_gate");
#else
            B(q_norm, "q_norm"); B(k_norm, "k_norm");
#endif
        } else {
            B(conv_in, "conv_in"); B(conv_w, "conv_w"); B(conv_out, "conv_out");
        }
        if (l < c->n_dense_layers) {
            B(mlp_gate, "mlp_gate"); B(mlp_up, "mlp_up"); B(mlp_down, "mlp_down");
        } else {
            B(router, "router"); B(expert_bias, "expert_bias");
#ifdef MINICPM5
            B(mlp_gate, "mlp_gate"); B(mlp_up, "mlp_up"); B(mlp_down, "mlp_down");
#endif
        }
        #undef B
    }
    free(dd);

    snprintf(p, sizeof p, "%s/experts.bin", dir);
    m->efd = open(p, O_RDONLY);
    if (m->efd < 0) { perror(p); exit(1); }

    /* We keep our own expert cache, so page-caching the same bytes double-buffers
     * them. F_NOCACHE is macOS's O_DIRECT analogue; POSIX_FADV_RANDOM stops Linux
     * doing readahead around multi-MiB random reads. */
#if defined(__APPLE__)
    fcntl(m->efd, F_NOCACHE, 1);
    fcntl(m->efd, F_RDAHEAD, 0);
#elif defined(POSIX_FADV_RANDOM)
    posix_fadvise(m->efd, 0, 0, POSIX_FADV_RANDOM);
#endif
}

/* kernels */
/* q . k over one head.
 *
 * Eight accumulators rather than one. A single running sum makes this a serial
 * chain of float adds, four cycles of latency each, which bounds the loop at four
 * cycles an element however wide the vector unit is: 561 ns at head_dim 512 against
 * 52 with the chain split. There is one of these per cached position per head, so
 * at long context it is the largest single cost in a decode. Eight is an AVX
 * vector's width and enough chains to cover the latency, and the compiler folds the
 * inner loop into one FMA. Reordering the sum moves the result by about 1e-6
 * relative, well under both the q4_0 weight error and the KV quantiser's. */
static inline float head_dot(const float *a, const float *b, int n) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++) s[k] += a[i + k] * b[i + k];
    for (; i < n; i++) s[0] += a[i] * b[i];
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

static void rmsnorm(float *o, const float *x, const float *w, int D, float eps) {
    double s = 0;
    for (int i = 0; i < D; i++) s += (double)x[i] * x[i];
    float r = 1.0f / sqrtf((float)(s / D) + eps);
    if (w) for (int i = 0; i < D; i++) o[i] = x[i] * r * w[i];
    else   for (int i = 0; i < D; i++) o[i] = x[i] * r;
}
static inline float silu(float x) {
    return x / (1.0f + expf(-x));
}

/* y = W x. COLI_F32ACT keeps activations in f32 (weights stay quantised) so --check
 * can separate the int8-activation approximation from an actual bug. */
static void matvec(float *y, const W *w, const float *x, int8_t *xq, float *sx) {
    int64_t rb = fmt_row_bytes(w->fmt, w->I);
    /* The Metal kernels consume f32 activations, so they reproduce the wdot_f32
     * path, more accurate than the int8 default rather than less. They decline for
     * f32 tensors and for weights that are not GPU-mapped. */
    if (g_use_gpu && gpu_matmul(w->fmt, y, w->q, x, w->O, w->I, 1)) return;
    if (w->fmt == FMT_F32) {
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < w->O; o++)
            y[o] = wdot_f32(FMT_F32, w->q + (size_t)o * rb, x, w->I);
        return;
    }
#ifdef COLI_F32ACT
    (void)xq; (void)sx;
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < w->O; o++)
        y[o] = wdot_f32(w->fmt, w->q + (size_t)o * rb, x, w->I);
#else
    q40_quant_act(x, xq, sx, w->I);
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < w->O; o++)
        y[o] = wdot(w->fmt, w->q + (size_t)o * rb, xq, sx, w->I);
#endif
}

/* The dimension loop is outside the head loop on purpose: cos/sin do not depend on
 * the head, so this is head_dim/2 transcendentals per call, not n_heads times that. */
static void rope(float *x, int H, int D, int pos, const float *invf) {
    int half = D / 2;
    for (int i = 0; i < half; i++) {
        float a = pos * invf[i], co = cosf(a), si = sinf(a);
        for (int h = 0; h < H; h++) {
            float *v = x + (size_t)h * D;
            float x1 = v[i], x2 = v[i + half];
            v[i]        = x1 * co - x2 * si;
            v[i + half] = x2 * co + x1 * si;
        }
    }
}

/* Y[S,O] = X[S,I] * W^T.
 *
 * For weight reuse, not arithmetic: a matvec streams the whole [O,I] matrix per
 * output vector, and at ~453 M dense params per position the engine is squarely
 * bandwidth-bound. Here each row is loaded once and dotted against all S
 * activations while it is still in cache. */
static void matmul(float *Y, const W *w, const float *X, int S,
                   int8_t *xq, float *sx) {
    if (S == 1) { matvec(Y, w, X, xq, sx); return; }
    /* One dispatch fills the whole O*S grid, which is where Metal has a chance:
     * prefill is batched and genuinely compute-bound. */
    if (g_use_gpu && gpu_matmul(w->fmt, Y, w->q, X, w->O, w->I, S)) return;
    int I = w->I, O = w->O, nb = I / Q40_BLK;
    int64_t rb = fmt_row_bytes(w->fmt, I);
#ifdef COLI_F32ACT
    (void)xq; (void)sx; (void)nb;
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const uint8_t *row = w->q + (size_t)o * rb;
        for (int s = 0; s < S; s++)
            Y[(size_t)s * O + o] = wdot_f32(w->fmt, row, X + (size_t)s * I, I);
    }
#else
    if (w->fmt == FMT_F32) {
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const uint8_t *row = w->q + (size_t)o * rb;
            for (int s = 0; s < S; s++)
                Y[(size_t)s * O + o] = wdot_f32(FMT_F32, row, X + (size_t)s * I, I);
        }
        return;
    }
    for (int s = 0; s < S; s++)
        q40_quant_act(X + (size_t)s * I, xq + (size_t)s * I, sx + (size_t)s * nb, I);
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const uint8_t *row = w->q + (size_t)o * rb;
        for (int s = 0; s < S; s++)
            Y[(size_t)s * O + o] = wdot(w->fmt, row, xq + (size_t)s * I,
                                        sx + (size_t)s * nb, I);
    }
#endif
}

/* expert I/O */
static void slot_read(M *m, int layer, int eid, uint8_t *buf) {
    int64_t off = m->eoff[(int64_t)layer * m->c.n_experts + eid];
    int64_t sz = m->esz[layer];
    for (int64_t o = 0; o < sz;) {
        ssize_t r = pread(m->efd, buf + o, sz - o, off + o);
        if (r <= 0) { fprintf(stderr, "pread expert %d.%d\n", layer, eid); exit(1); }
        o += r;
    }
}
static void *io_worker(void *arg) {
    M *m = arg;
    for (;;) {
        pthread_mutex_lock(&m->mu);
        while (m->qcount == 0 && !m->stop) pthread_cond_wait(&m->cv, &m->mu);
        if (m->stop) { pthread_mutex_unlock(&m->mu); return NULL; }
        int i = m->qhead;
        int layer = m->q[i].layer, eid = m->q[i].eid, slot = m->q[i].slot;
        m->qhead = (m->qhead + 1) % m->qcap;
        m->qcount--;
        Slot *sl = &m->slots[(size_t)layer * m->c.slots_per_layer + slot];
        pthread_mutex_unlock(&m->mu);

        slot_read(m, layer, eid, sl->buf);

        pthread_mutex_lock(&m->mu);
        sl->eid = eid;
        if (--m->inflight == 0) pthread_cond_broadcast(&m->done);
        pthread_mutex_unlock(&m->mu);
    }
}
/* Find or evict a slot for (layer,eid). The LRU is per layer, so an expert only
 * competes with the other experts of its own layer -- under a global page LRU a hot
 * early-layer expert can be evicted by a cold late-layer one. Slots reserved by an
 * in-flight chunk are `busy` and never eligible. */
static int slot_for(M *m, int layer, int eid, int *need_io) {
    int S = m->c.slots_per_layer;
    Slot *base = &m->slots[(size_t)layer * S];
    m->ucount[(size_t)layer * m->c.n_experts + eid]++;      /* learn the hot set */
    for (int i = 0; i < S; i++)
        if (base[i].eid == eid) { base[i].used = ++m->tick; *need_io = 0; m->hit++; return i; }
    int lru = -1;
    for (int i = 0; i < S; i++)
        if (!base[i].pinned && !base[i].busy &&
            (lru < 0 || base[i].used < base[lru].used)) lru = i;
    if (lru < 0) {
        fprintf(stderr, "expert cache exhausted on layer %d: raise --ram or lower --pin\n",
                layer);
        exit(1);
    }
    /* Do not publish the eid yet: the buffer holds the evicted expert until the I/O
     * completes, and the worker sets s->eid once the bytes are actually there. */
    base[lru].eid = -1;
    base[lru].used = ++m->tick;
    *need_io = 1;
    m->miss++;
    return lru;
}

/* forward */
typedef struct {
    float *x, *xn, *q, *k, *v, *o, *tmp, *mlp;
#ifdef MINICPM5
    float *attn_gate;
#endif
    float *gate, *up, *eout, *h2, *bcx, *cy;
    int8_t *mxq; float *msx;         /* batched-activation scratch for matmul */
    int moe_nu, moe_chunk_n, moe_prefetch, moe_slots[MAXEXPERTS];
    /* Per-row CPU prefill scratch: avoids OpenMP fork/join for every row. */
    int pending_input_rows;
    float *egate, *esx, *ehs;
    int8_t *exq, *ehq;
    int8_t *xq, *hq;
    float *sx, *hs;
    int *eidx;        /* [S * topk] chosen expert per (row, slot) */
    float *ewt;       /* [S * topk] weight */
    float *rwt;       /* [n_experts] sigmoid scores of one row */
    int *rows;        /* scratch: rows routed to one expert */
    float *roww;      /* scratch: their weights */
    int *uniq;        /* distinct experts in the batch */
    /* FlashHead scratch */
    float *fsim;      /* [n_clusters] centroid scores */
    int *fsel;        /* [n_clusters] index scratch for the top-probe selection */
    int *fids;        /* [n_probes*cluster_size + n_force] candidate token ids */
    /* GPU expert scratch: the rows routed to one expert are scattered through X, and
     * the kernel wants them contiguous, so they are gathered here and scattered back. */
    float *gx, *gg, *gu, *gd;
    int S;
} Buf;

/* expert_bias picks the experts but never weights them: topk sees sigmoid + bias,
 * while the weight applied is the unbiased sigmoid. The bias is a load-balancing
 * nudge, and letting it leak into the weight would rescale every expert's
 * contribution by an amount unrelated to the input. */
static void route_row(M *m, int li, const float *xn, int *idx, float *wts, Buf *b) {
    Cfg *c = &m->c;
    Layer *L = &m->L[li];
    int D = c->hidden, E = c->n_experts, K = c->topk;
    if (K <= 0 || K > E || K > MAXTOPK) {
        fprintf(stderr, "invalid router topk=%d for %d experts (MAXTOPK=%d)\n",
                K, E, MAXTOPK);
        exit(1);
    }
    const float *RP = L->router.f;
    const float *BI = L->expert_bias.f;

    float topv[MAXTOPK];
    for (int j = 0; j < K; j++) { idx[j] = -1; topv[j] = -INFINITY; }
    for (int e = 0; e < E; e++) {
        const float *r = RP + (size_t)e * D;
        double v = 0;
        for (int i = 0; i < D; i++) v += (double)r[i] * xn[i];
        float s = 1.0f / (1.0f + expf(-(float)v));
        b->rwt[e] = s;
        float sel = c->use_expert_bias ? s + BI[e] : s;  /* selection score only */
        int j = K;
        while (j > 0 && sel > topv[j - 1]) j--;
        if (j == K) continue;
        for (int t = K - 1; t > j; t--) { topv[t] = topv[t - 1]; idx[t] = idx[t - 1]; }
        topv[j] = sel; idx[j] = e;
    }
    float sum = 0.0f;
    for (int j = 0; j < K; j++) { wts[j] = b->rwt[idx[j]]; sum += wts[j]; }
#ifdef MINICPM5
    const float router_eps = 1e-20f;
#else
    const float router_eps = 1e-6f;
#endif
    if (c->norm_topk_prob)
        for (int j = 0; j < K; j++) wts[j] /= sum + router_eps;
    for (int j = 0; j < K; j++) wts[j] *= c->routed_scaling;
}

/* Apply one loaded expert to every row that routed to it.
 *
 * The loop order matters. Parallelising over token rows -- one thread per token --
 * walks the whole expert per thread, streaming its ~5.9 MiB once per row (~16x
 * redundant traffic at a 128-token batch). Parallelising over output rows instead
 * loads a weight row once and dots it against every activation while it is still in
 * L1: same flops, nrows-fold less bandwidth. */
static void expert_apply_batch_cpu(M *m, int fmt, const uint8_t *G, const uint8_t *U,
        const uint8_t *Dn, size_t grb, size_t drb, const float *X, float *OUT,
        const int *rows, int nrows, const float *w, Buf *b) {
    Cfg *c = &m->c; int D = c->hidden, MI = c->moe_inter;
    size_t gst = (size_t)MI + 64;                    /* per-row stride of egate/ehq */
#ifdef COLI_F32ACT
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < MI; o++) {
        const uint8_t *g = G + (size_t)o * grb, *u = U + (size_t)o * grb;
        for (int r = 0; r < nrows; r++) {
            const float *x = X + (size_t)rows[r] * D;
            b->egate[(size_t)r * gst + o] = silu(wdot_f32(fmt, g, x, D)) *
                                                 wdot_f32(fmt, u, x, D);
        }
    }
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < D; o++) {
        const uint8_t *d = Dn + (size_t)o * drb;
        for (int r = 0; r < nrows; r++)
            OUT[(size_t)rows[r] * D + o] +=
                w[r] * wdot_f32(fmt, d, b->egate + (size_t)r * gst, MI);
    }
#else

    #pragma omp parallel for schedule(static)
    for (int o = 0; o < MI; o++) {
        const uint8_t *g = G + (size_t)o * grb, *u = U + (size_t)o * grb;
        for (int r = 0; r < nrows; r++) {
            const int8_t *xq = b->exq + (size_t)rows[r] * D;
            const float *sx = b->esx + (size_t)rows[r] * (D / Q40_BLK);
            b->egate[(size_t)r * gst + o] = silu(wdot(fmt, g, xq, sx, D)) *
                                                 wdot(fmt, u, xq, sx, D);
        }
    }
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nrows; r++)
        q40_quant_act(b->egate + (size_t)r * gst, b->ehq + (size_t)r * gst,
                      b->ehs + (size_t)r * (MI / Q40_BLK + 8), MI);

    #pragma omp parallel for schedule(static)
    for (int o = 0; o < D; o++) {
        const uint8_t *d = Dn + (size_t)o * drb;
        for (int r = 0; r < nrows; r++)
            OUT[(size_t)rows[r] * D + o] +=
                w[r] * wdot(fmt, d, b->ehq + (size_t)r * gst,
                            b->ehs + (size_t)r * (MI / Q40_BLK + 8), MI);
    }
#endif
}

static void expert_apply(M *m, int li, const uint8_t *blob, const float *X, float *OUT,
                         const int *rows, int nrows, const float *w, Buf *b) {
    Cfg *c = &m->c;
    int D = c->hidden, MI = c->moe_inter, fmt = m->expert_fmt[li];
    const uint8_t *G = blob, *U = blob + m->gate_b[li], *Dn = blob + 2 * m->gate_b[li];
    size_t grb = fmt_row_bytes(fmt, D), drb = fmt_row_bytes(fmt, MI);
    /* GPU path. The expert slot was gpu_map'd at allocation, so the weights are read
     * in place; only the participating activation rows move, and they are scattered
     * through X, hence the gather into b->gx and the scatter back out of b->gd. */
    if (g_use_gpu) {
        for (int r = 0; r < nrows; r++)
            memcpy(b->gx + (size_t)r * D, X + (size_t)rows[r] * D, sizeof(float) * D);
        if (gpu_matmul(fmt, b->gg, G, b->gx, MI, D, nrows) &&
            gpu_matmul(fmt, b->gu, U, b->gx, MI, D, nrows)) {
            for (size_t i = 0; i < (size_t)nrows * MI; i++)
                b->gg[i] = silu(b->gg[i]) * b->gu[i];
            if (gpu_matmul(fmt, b->gd, Dn, b->gg, D, MI, nrows)) {
                for (int r = 0; r < nrows; r++) {
                    float *out = OUT + (size_t)rows[r] * D;
                    const float *dr = b->gd + (size_t)r * D;
                    for (int o = 0; o < D; o++) out[o] += w[r] * dr[o];
                }
                return;
            }
        }
        /* any decline above and we simply fall through to the CPU */
    }
#ifndef COLI_F32ACT
    moe_prepare_q8(X, &b->pending_input_rows, D, b->exq, b->esx);
#endif
    if (nrows > 1) {
        expert_apply_batch_cpu(m, fmt, G, U, Dn, grb, drb, X, OUT, rows, nrows, w, b);
        return;
    }
    for (int r = 0; r < nrows; r++) {
        float *out = OUT + (size_t)rows[r] * D;
#ifdef COLI_F32ACT
        const float *x = X + (size_t)rows[r] * D;
#else
        const int8_t *xq = b->exq + (size_t)rows[r] * D;
        const float *sx = b->esx + (size_t)rows[r] * (D / Q40_BLK);
#endif
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < MI; o++) {
#ifdef COLI_F32ACT
            float g = wdot_f32(fmt, G + (size_t)o * grb, x, D);
            float u = wdot_f32(fmt, U + (size_t)o * grb, x, D);
#else
            float g = wdot(fmt, G + (size_t)o * grb, xq, sx, D);
            float u = wdot(fmt, U + (size_t)o * grb, xq, sx, D);
#endif
            b->gate[o] = silu(g) * u;
        }
        float ww = w[r];
#ifdef COLI_F32ACT
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < D; o++)
            out[o] += ww * wdot_f32(fmt, Dn + (size_t)o * drb, b->gate, MI);
#else
        q40_quant_act(b->gate, b->hq, b->hs, MI);
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < D; o++)
            out[o] += ww * wdot(fmt, Dn + (size_t)o * drb, b->hq, b->hs, MI);
#endif
    }
}

/* Batch-union MoE. Token-at-a-time prefill reads topk experts per layer per token,
 * but the S rows of a batch collectively route to at most min(n_experts, topk*S)
 * distinct experts, so the loop is inverted: gather expert -> {rows that chose it},
 * read each once, apply it to all of them. A prompt of any length then reads at
 * most n_experts per layer.
 *
 * Chunking bounds that against slots_per_layer. Acquiring a slot bumps it to
 * most-recently-used and marks it busy, so nothing acquired within a chunk can be
 * evicted by a later acquisition in the same chunk. */
static void moe_wait(M *m) {
    pthread_mutex_lock(&m->mu);
    while (m->inflight) pthread_cond_wait(&m->done, &m->mu);
    pthread_mutex_unlock(&m->mu);
}

static void moe_submit_chunk(M *m, int li, Buf *b, int c0, int cn) {
    pthread_mutex_lock(&m->mu);
    for (int u = 0; u < cn; u++) {
        int need, slot = slot_for(m, li, b->uniq[c0 + u], &need);
        b->moe_slots[c0 + u] = slot;
        m->slots[(size_t)li * m->c.slots_per_layer + slot].busy = 1;
        if (need) {
            if (m->qcount == m->qcap) { fprintf(stderr, "expert I/O queue overflow\n"); exit(1); }
            m->q[m->qtail].layer = li;
            m->q[m->qtail].eid = b->uniq[c0 + u];
            m->q[m->qtail].slot = slot;
            m->qtail = (m->qtail + 1) % m->qcap;
            m->qcount++; m->inflight++;
        }
    }
    if (m->qcount) pthread_cond_broadcast(&m->cv);
    pthread_mutex_unlock(&m->mu);
}

static void moe_release_chunk(M *m, int li, Buf *b, int c0, int cn) {
    pthread_mutex_lock(&m->mu);
    for (int u = 0; u < cn; u++)
        m->slots[(size_t)li * m->c.slots_per_layer + b->moe_slots[c0 + u]].busy = 0;
    pthread_mutex_unlock(&m->mu);
}

/* The router reads the ffn-normed hidden, which is also the experts' input (unlike
 * Gemma-4, whose router reads the raw residual). */
static void moe_start(M *m, int li, const float *X, float *out, int S, Buf *b) {
    Cfg *c = &m->c;
    int D = c->hidden, K = c->topk;
    for (int s = 0; s < S; s++)
        route_row(m, li, X + (size_t)s * D, b->eidx + s * K, b->ewt + s * K, b);
    b->pending_input_rows = S;
    b->moe_nu = 0;
    for (int s = 0; s < S; s++) for (int j = 0; j < K; j++) {
        int e = b->eidx[s * K + j], seen = 0;
        for (int u = 0; u < b->moe_nu; u++) if (b->uniq[u] == e) { seen = 1; break; }
        if (!seen) b->uniq[b->moe_nu++] = e;
    }
    memset(out, 0, sizeof(float) * (size_t)S * D);
    /* moe_finish submits chunk n+1 before applying chunk n, so two chunks are
     * resident at once and need disjoint unpinned slots. Below 2 free slots there is
     * no room for the second chunk, so the overlap is dropped rather than evicting a
     * slot still in use. That is slower, but --pin near the slot count is the user's
     * call.
     *
     * free_slots/2 bounds a chunk from above; it is not the target. Taking it
     * whenever the union is small makes the overlap disappear: at decode S is 1, so
     * moe_nu is at most topk (4) against ~14 free slots, the whole union goes out as
     * one chunk, moe_finish finds nothing left to submit, and the layer stalls on the
     * read with nothing computing over it. This model can least afford that. Its
     * router reads the same normed hidden the experts consume, so there is no early
     * routing signal to prefetch from, and no dense branch sits beside the MoE
     * either: chunk pipelining is its only latency hiding. So aim for two chunks, and
     * fall back to the bound only where the bound actually binds. */
    int free_slots = c->slots_per_layer - m->npin;
    b->moe_prefetch = free_slots >= 2;
    if (b->moe_prefetch) {
        int cap = free_slots / 2, half = (b->moe_nu + 1) / 2;
        b->moe_chunk_n = half < cap ? half : cap;
        if (b->moe_chunk_n < 1) b->moe_chunk_n = 1;
    } else {
        b->moe_chunk_n = 1;
    }
    if (b->moe_chunk_n > b->moe_nu) b->moe_chunk_n = b->moe_nu;
    if (b->moe_chunk_n) moe_submit_chunk(m, li, b, 0, b->moe_chunk_n);
}

static void moe_apply_chunk(M *m, int li, const float *X, float *out, int S,
                            Buf *b, int c0, int cn) {
    Cfg *c = &m->c; int K = c->topk, SL = c->slots_per_layer;
    for (int u = 0; u < cn; u++) {
        int e = b->uniq[c0 + u], n = 0;
        for (int s = 0; s < S; s++) for (int j = 0; j < K; j++) if (b->eidx[s*K+j] == e) {
            b->rows[n] = s; b->roww[n] = b->ewt[s*K+j]; n++;
        }
        expert_apply(m, li, m->slots[(size_t)li * SL + b->moe_slots[c0 + u]].buf,
                     X, out, b->rows, n, b->roww, b);
    }
    moe_release_chunk(m, li, b, c0, cn);
}

static void moe_finish(M *m, int li, const float *X, float *out, int S, Buf *b) {
    int c0 = 0, cn = b->moe_chunk_n;
    while (c0 < b->moe_nu) {
        /* Submit the next chunk before applying this one, so its I/O overlaps the
         * CPU expert_apply. */
        moe_wait(m);
        int n0 = c0 + cn;
        int nn = b->moe_nu - n0;
        if (nn > b->moe_chunk_n) nn = b->moe_chunk_n;
        if (nn > 0 && b->moe_prefetch) moe_submit_chunk(m, li, b, n0, nn);
        moe_apply_chunk(m, li, X, out, S, b, c0, cn);
        if (nn > 0 && !b->moe_prefetch) moe_submit_chunk(m, li, b, n0, nn);
        c0 = n0; cn = nn;
    }
}

/* KV
 * With --kv the f32 ring holds at least the most recent `rwin` positions and older
 * ones are KVarN-encoded on their way out, so recent tokens always attend at full
 * precision -- 3-4 bit compression without a residual window produces garbage.
 * Without --kv the ring IS the whole cache.
 *
 * KVarN quantises a whole tile of `tile` consecutive tokens at once, so eviction is
 * not per position. The ring is a whole number of tiles (see kvarn_window), tiles
 * are aligned to absolute position, and the tile whose first slot is about to be
 * overwritten is sealed just before that write: exactly once, at the last moment
 * all of its tokens are still resident. */
static void kv_write(M *m, int li, int pos, int nkv, int hd, int cap,
                     const float *k, const float *v) {
    int quant = m->pk[li] != NULL;
    int W = quant ? (m->rwin < cap ? m->rwin : cap) : cap;
    int g = m->tile;
    size_t vec = (size_t)nkv * hd;
    int slot = pos % W;

    /* W == cap means the ring is the whole cache and nothing ever falls out of it.
     * That is the only case where W need not be a multiple of the tile, so it is
     * also the case where no sealing may be attempted. */
    if (quant && W < cap && pos >= W && pos % g == 0) {
        int base = pos - W;                  /* first position of the tile going out */
        int ready = 1;
        /* Seal only a tile that is complete, holds the positions it should, and is
         * entirely confirmed. A rewritten position (prefix reuse, or a redone
         * forward) would otherwise bake the wrong vector into the store,
         * unrecoverably -- and so would a drafted position the target then rejects.
         * main() widens the ring by a tile plus the block whenever --dspark is on, so
         * the margin always clears the draft and this bails only if something has
         * gone genuinely wrong. */
        for (int i = 0; i < g; i++) {
            int p = base + i;
            if (m->ring_pos[li][p % W] != p || p > m->kv_conf) { ready = 0; break; }
        }
        if (ready) {
            /* base is a multiple of both W and the tile, so the tile's g positions
             * sit in g contiguous ring slots and each head is a strided walk. */
            int ts = (base / g) % kvarn_ntiles(cap, g);
            size_t off = (size_t)(base % W) * vec;
            for (int h = 0; h < nkv; h++) {
                size_t idx = (size_t)ts * nkv + h;
                kvarn_encode_tile(&m->qk[li], m->kv_k[li] + off + (size_t)h * hd,
                                  vec, g, m->pk[li] + idx * m->qk[li].bytes);
                kvarn_encode_tile(&m->qv[li], m->kv_v[li] + off + (size_t)h * hd,
                                  vec, g, m->pv[li] + idx * m->qv[li].bytes);
            }
        }
    }
    if (quant) m->ring_pos[li][slot] = pos;
    memcpy(m->kv_k[li] + (size_t)slot * vec, k, sizeof(float) * vec);
    memcpy(m->kv_v[li] + (size_t)slot * vec, v, sizeof(float) * vec);
}

/* There is deliberately no kv_read: attn_fwd reads the cache in place, decoding a
 * compressed key only when the residual ring does not hold the position. */

/* the two mixers */

/* Short causal convolution (Lfm2MoeShortConv), one position at a time.
 *
 * Depthwise with kernel conv_L along the sequence, so per channel it is a dot of
 * conv_L taps against the last conv_L values of (B*x). `state` holds the previous
 * conv_L-1 of those, oldest first, so tap k pairs with state[k] and the last tap
 * with the current value. Positions must be fed in order: this is a recurrence, not
 * a cache, and it cannot be rewound. */
static void conv_fwd(M *m, int li, const float *Xn, float *OUT, int S, Buf *b) {
    Cfg *c = &m->c;
    Layer *L = &m->L[li];
    int D = c->hidden, CL = c->conv_L;
    float *st = m->conv_state[li];                  /* [(CL-1) * D] */

    /* Both projections are batched; only the recurrence between them is sequential,
     * and that part is elementwise. */
    matmul(b->bcx, &L->conv_in, Xn, S, b->mxq, b->msx);      /* [S, 3D] = B | C | x */

    for (int s = 0; s < S; s++) {
        const float *row = b->bcx + (size_t)s * 3 * D;
        const float *Bg = row, *Cg = row + D, *xv = row + 2 * D;
        float *cy = b->cy + (size_t)s * D;
        for (int i = 0; i < D; i++) {
            float cur = Bg[i] * xv[i];
            const float *w = L->conv_w.f + (size_t)i * CL;
            float acc = w[CL - 1] * cur;
            for (int k = 0; k < CL - 1; k++) acc += w[k] * st[(size_t)k * D + i];
            cy[i] = Cg[i] * acc;
            for (int k = 0; k + 2 < CL; k++)
                st[(size_t)k * D + i] = st[(size_t)(k + 1) * D + i];
            if (CL > 1) st[(size_t)(CL - 2) * D + i] = cur;
        }
        /* The state as of this position, for a later rejection to rewind to. */
        if (m->snap_on && s < m->snap_cap)
            memcpy(m->conv_snap[li] + (size_t)s * (CL - 1) * D, st,
                   sizeof(float) * (size_t)(CL - 1) * D);
    }
    matmul(OUT, &L->conv_out, b->cy, S, b->mxq, b->msx);
}

static void attn_fwd(M *m, int li, const float *Xn, float *OUT, int S,
                     int pos_base, Buf *b) {
    Cfg *c = &m->c;
    Layer *L = &m->L[li];
    int hd = c->head_dim, nkv = c->n_kv_heads, nh = c->n_heads, rep = nh / nkv;
    int cap = c->ctx;
    int quant = m->pk[li] != NULL;
    int Wr = quant ? (m->rwin < cap ? m->rwin : cap) : cap;
    int g = m->tile, ntile = kvarn_ntiles(cap, g);
    size_t vec = (size_t)nkv * hd;
    float scale = 1.0f / sqrtf((float)hd);

    if (hd > 512 || rep > 64) { fprintf(stderr, "attention head geometry too large\n"); exit(1); }

#ifdef MINICPM5
    matmul(b->attn_gate, &L->attn_gate, Xn, S, b->mxq, b->msx);
#endif
    matmul(b->q, &L->q_proj, Xn, S, b->mxq, b->msx);
    matmul(b->k, &L->k_proj, Xn, S, b->mxq, b->msx);
    matmul(b->v, &L->v_proj, Xn, S, b->mxq, b->msx);   /* V is neither normed nor roped */

    /* Norm + rope + publish KV for the whole batch first. Safe because the causal
     * loop below only ever reads t <= pos, so a position never sees a future key. */
    for (int s = 0; s < S; s++) {
        int pos = pos_base + s;
        float *q = b->q + (size_t)s * nh * hd;
        float *k = b->k + (size_t)s * vec;
        float *v = b->v + (size_t)s * vec;
#ifndef MINICPM5
        for (int i = 0; i < nh; i++)
            rmsnorm(q + (size_t)i * hd, q + (size_t)i * hd, L->q_norm.f, hd, c->eps);
        for (int i = 0; i < nkv; i++)
            rmsnorm(k + (size_t)i * hd, k + (size_t)i * hd, L->k_norm.f, hd, c->eps);
#endif
        rope(q, nh, hd, pos, m->inv_freq);
        rope(k, nkv, hd, pos, m->inv_freq);
        /* fold the attention scale into q once rather than into every score */
        for (int i = 0; i < nh * hd; i++) q[i] *= scale;
        /* Meet the cache in its own frame: on a compressed layer everything the
         * attention loop below reads is Hadamard-rotated, so rotating q once here
         * and the output once at the end replaces a transform per cached position.
         * K and V still go into the ring unrotated, which is the model's frame and
         * what the encoder expects. */
        if (quant)
            for (int i = 0; i < nh; i++) kvarn_rot(q + (size_t)i * hd, hd);
        kv_write(m, li, pos, nkv, hd, cap, k, v);
    }

    /* One parallel region per position, over KV heads -- not one per KV position
     * over q heads, which forks a team per t to cover ~4 K flops each. A kv head
     * serves `rep` q heads, so owning it lets a thread decode a compressed key once
     * and reuse it, or read the cache in place when uncompressed. */
    for (int s = 0; s < S; s++) {
        int pos = pos_base + s;
        const float *qrow = b->q + (size_t)s * nh * hd;
        float *orow = b->o + (size_t)s * nh * hd;
        #pragma omp parallel for schedule(static)
        for (int kh = 0; kh < nkv; kh++) {
            float kbuf[512], vbuf[512];
            float mx[64], z[64];
            KvarnPlanes pk, pv;
            pk.rec = pv.rec = NULL;
            for (int r = 0; r < rep; r++) {
                mx[r] = -INFINITY; z[r] = 0.0f;
                memset(orow + (size_t)(kh * rep + r) * hd, 0, sizeof(float) * hd);
            }
            for (int t = 0; t <= pos; t++) {
                const float *kk, *vv;
                if (!quant) {
                    kk = m->kv_k[li] + (size_t)(t % Wr) * vec + (size_t)kh * hd;
                    vv = m->kv_v[li] + (size_t)(t % Wr) * vec + (size_t)kh * hd;
                } else if (m->ring_pos[li][t % Wr] == t) {
                    /* the ring's few positions join the rotated frame */
                    memcpy(kbuf, m->kv_k[li] + (size_t)(t % Wr) * vec + (size_t)kh * hd,
                           sizeof(float) * hd);
                    memcpy(vbuf, m->kv_v[li] + (size_t)(t % Wr) * vec + (size_t)kh * hd,
                           sizeof(float) * hd);
                    kvarn_rot(kbuf, hd);
                    kvarn_rot(vbuf, hd);
                    kk = kbuf; vv = vbuf;
                } else {
                    size_t idx = (size_t)((t / g) % ntile) * nkv + kh;
                    kvarn_decode_raw(&m->qk[li], m->pk[li] + idx * m->qk[li].bytes,
                                     t % g, &pk, kbuf);
                    kvarn_decode_raw(&m->qv[li], m->pv[li] + idx * m->qv[li].bytes,
                                     t % g, &pv, vbuf);
                    kk = kbuf; vv = vbuf;
                }
                for (int r = 0; r < rep; r++) {
                    const float *qq = qrow + (size_t)(kh * rep + r) * hd;
                    float *ov = orow + (size_t)(kh * rep + r) * hd;
                    float score = head_dot(qq, kk, hd);
                    float nm = score > mx[r] ? score : mx[r];
                    float a = expf(mx[r] - nm), w = expf(score - nm), nz = a * z[r] + w;
                    float old = z[r] ? a * z[r] / nz : 0.0f, add = w / nz;
                    for (int d = 0; d < hd; d++) ov[d] = old * ov[d] + add * vv[d];
                    mx[r] = nm; z[r] = nz;
                }
            }
            /* one transform per head brings the whole weighted sum back */
            if (quant)
                for (int r = 0; r < rep; r++)
                    kvarn_rot(orow + (size_t)(kh * rep + r) * hd, hd);
        }
    }
#ifdef MINICPM5
    for (size_t i = 0; i < (size_t)S * nh * hd; i++)
        b->o[i] *= 1.0f / (1.0f + expf(-b->attn_gate[i]));
#endif
    matmul(OUT, &L->o_proj, b->o, S, b->mxq, b->msx);
}

/* layer
 *
 *     h = h + operator(operator_norm(h))      operator = attention | short conv
 *     h = h + feed_forward(ffn_norm(h))       ffn      = dense SwiGLU | MoE
 *
 * Note what is absent: no dense branch alongside the MoE, so unlike gemma4 there is
 * no dense-MLP arithmetic to hide the expert reads behind. What remains is chunk
 * n+1's I/O overlapping chunk n's compute, plus batch-union. */
static void add_resident_mlp(const Layer *L, const float *X, float *H, int S, int D, Buf *b) {
    int width = L->mlp_gate.O;
    matmul(b->gate, &L->mlp_gate, X, S, b->mxq, b->msx);
    matmul(b->up, &L->mlp_up, X, S, b->mxq, b->msx);
    for (int i = 0; i < S * width; i++) b->mlp[i] = silu(b->gate[i]) * b->up[i];
    matmul(b->tmp, &L->mlp_down, b->mlp, S, b->mxq, b->msx);
    for (int i = 0; i < S * D; i++) H[i] += b->tmp[i];
}

static void layer_fwd(M *m, int li, float *H, int S, int pos_base, Buf *b) {
    Cfg *c = &m->c;
    Layer *L = &m->L[li];
    int D = c->hidden;

    float *Xn = b->xn;
    for (int s = 0; s < S; s++)
        rmsnorm(Xn + (size_t)s * D, H + (size_t)s * D, L->operator_norm.f, D, c->eps);
    if (c->layer_types[li]) attn_fwd(m, li, Xn, b->tmp, S, pos_base, b);
    else                    conv_fwd(m, li, Xn, b->tmp, S, b);
    for (int i = 0; i < S * D; i++) H[i] += b->tmp[i];

    float *X = b->eout;
    for (int s = 0; s < S; s++)
        rmsnorm(X + (size_t)s * D, H + (size_t)s * D, L->ffn_norm.f, D, c->eps);

    if (li < c->n_dense_layers) {
        add_resident_mlp(L, X, H, S, D, b);
    } else {
        moe_start(m, li, X, b->h2, S, b);
#ifdef MINICPM5
        /* Compute the resident shared expert while routed reads are in flight. */
        add_resident_mlp(L, X, H, S, D, b);
#endif
        moe_finish(m, li, X, b->h2, S, b);
        for (int s = 0; s < S; s++) {
            float *h = H + (size_t)s * D;
            const float *o = b->h2 + (size_t)s * D;
            for (int i = 0; i < D; i++) h[i] += o[i];
        }
    }
}

/* embed one token row (the quantised embedding table is also the tied lm_head).
 * LFM2.5 uses a plain nn.Embedding: no embed_scale, unlike Gemma-4. */
static void embed_row(M *m, int tok, float *h) {
    int D = m->c.hidden;
    const W *e = &m->L[MAXL - 1].q_proj;
    const uint8_t *row = e->q + (size_t)tok * fmt_row_bytes(e->fmt, D);
    if (e->fmt == FMT_Q40)      q40_dequant_row(row, h, D);
    else if (e->fmt == FMT_Q80) q80_dequant_row(row, h, D);
    else memcpy(h, (const float *)row, sizeof(float) * D);
}

/* FlashHead
 *
 * Two phases. Score the `n_clusters` quantised centroids against the final hidden,
 * take the best `n_probes`, and compute exact lm_head logits only for the tokens
 * those clusters contain (plus a fixed set of forced control tokens such as EOS).
 * Every other logit is -inf, so greedy decoding is exact whenever the true argmax
 * lies in a probed cluster, and sampling is exact on the same condition.
 *
 * The win is bandwidth, not flops. The head is tied to the embedding table here,
 * 128000 x 2048, which at q4_0 is 140 MiB read per decode step (265 MiB with
 * --embed-q8) for one matvec -- comparable to everything the routed experts of that
 * step move. Probing 431 of 4000 clusters reads the 7 MiB of centroids plus 13792
 * rows, about 22 MiB.
 *
 * Unlike Maple's, this clustering is not the checkpoint's: tools/flashhead.py builds
 * it from the embedding table at conversion time. See there for what that costs. */
static int flash_partition(float *v, int *idx, int n, int k);

static void flash_logits(M *m, const float *hn, float *logits, Buf *b) {
    Cfg *c = &m->c;
    int NC = c->flash_n_clusters, CS = c->flash_cluster_size, NP = c->flash_n_probes;
    int V = c->vocab, D = c->hidden;
    const W *e = &m->L[MAXL - 1].q_proj;              /* tied lm_head */
    int64_t rb = fmt_row_bytes(e->fmt, D);

    matvec(b->fsim, &m->flash_centroids, hn, b->xq, b->sx);
    /* The converter folds the per-cluster scale into the centroid rows; the flag
     * exists because a container that has not can still be read. The scale matters:
     * centroids are directions, and scaling by the largest member norm keeps a
     * cluster holding one big embedding from being ranked on cosine alone. */
    if (!c->flash_scaled_centroids) {
        const float *cs = m->flash_cluster_scale.f;
        for (int i = 0; i < NC; i++) b->fsim[i] *= cs[i];
    }

    for (int i = 0; i < NC; i++) b->fsel[i] = i;
    flash_partition(b->fsim, b->fsel, NC, NP);

    const int32_t *tm = (const int32_t *)m->flash_token_map.q;
    int n = 0;
    for (int i = 0; i < NP; i++) {
        const int32_t *row = tm + (size_t)b->fsel[i] * CS;
        for (int j = 0; j < CS; j++) b->fids[n++] = row[j];   /* -1 = padding slot */
    }
    if (c->flash_n_force) {
        const int32_t *fo = (const int32_t *)m->flash_force.q;
        for (int j = 0; j < c->flash_n_force; j++) b->fids[n++] = fo[j];
    }

    for (int i = 0; i < V; i++) logits[i] = -INFINITY;
#ifdef COLI_F32ACT
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        int id = b->fids[i];
        if (id >= 0 && id < V) logits[id] = wdot_f32(e->fmt, e->q + (size_t)id * rb, hn, D);
    }
#else
    q40_quant_act(hn, b->xq, b->sx, D);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        int id = b->fids[i];
        if (id >= 0 && id < V)
            logits[id] = wdot(e->fmt, e->q + (size_t)id * rb, b->xq, b->sx, D);
    }
#endif
}

/* Move the k largest of v[] to the front of idx[] (order within the k is not
 * defined). Quickselect on the index array: at 4000 clusters and k = 431 a full sort
 * would cost more than the centroid matvec it is selecting from. */
static int flash_partition(float *v, int *idx, int n, int k) {
    int lo = 0, hi = n - 1;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    while (lo < hi) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int p = lo + (int)((rng >> 33) % (uint64_t)(hi - lo + 1));
        float pivot = v[idx[p]];
        int t = idx[p]; idx[p] = idx[hi]; idx[hi] = t;
        int store = lo;
        for (int i = lo; i < hi; i++)
            if (v[idx[i]] > pivot) { t = idx[i]; idx[i] = idx[store]; idx[store] = t; store++; }
        t = idx[store]; idx[store] = idx[hi]; idx[hi] = t;
        if (store == k) break;
        if (store < k) lo = store + 1; else hi = store - 1;
    }
    return k;
}

static void conv_reset(M *m) {
    Cfg *c = &m->c;
    size_t n = (size_t)(c->conv_L - 1) * c->hidden;
    for (int l = 0; l < c->n_layers; l++)
        if (m->conv_state[l]) memset(m->conv_state[l], 0, sizeof(float) * (n ? n : 1));
    m->conv_pos = 0;
}

/* DSpark
 *
 * A block-parallel drafter. Rather than proposing one token at a time it denoises a
 * whole block of `block_size` at once: the block is embedded as [last real token,
 * mask, mask, ...], run through five layers whose attention is bidirectional inside
 * the block and cross-attends a context distilled from the target's own hidden
 * states, and every row reads off the token for the position after its own. One
 * target forward then verifies the lot.
 *
 * What it costs the engine is the conv recurrence (see conv_snap) and, at decode, a
 * second pass over the embedding table per drafted position. What it buys is up to
 * block_size+1 tokens per target forward.
 */

/* The drafter's rope is interleaved (rope_is_neox_style: false in its config), so
 * the rotated pairs are adjacent lanes rather than lanes half a head apart. Both
 * styles live here because the container records which one the checkpoint wants. */
static void ds_rope(float *x, int H, int D, int pos, const float *invf, int neox) {
    if (neox) { rope(x, H, D, pos, invf); return; }
    int half = D / 2;
    for (int i = 0; i < half; i++) {
        float a = pos * invf[i], co = cosf(a), si = sinf(a);
        for (int h = 0; h < H; h++) {
            float *v = x + (size_t)h * D;
            float x1 = v[2 * i], x2 = v[2 * i + 1];
            v[2 * i]     = x1 * co - x2 * si;
            v[2 * i + 1] = x2 * co + x1 * si;
        }
    }
}

/* Fold `rows` newly-computed target positions into the drafter's context cache.
 *
 * m->ds_th holds this forward's hidden states at the ds_ntl target layers. Per
 * position they are concatenated, projected by fc, normed, and turned into that
 * position's K and V for each draft layer -- exactly once, here, so that a draft
 * block only ever pays for its own `block_size` positions however long the context
 * is. This mirrors past_key_values_draft in the reference. */
static void ds_absorb(M *m, int pos0, int rows) {
    int D = m->ds_D, ntl = m->ds_ntl, nkv = m->ds_nkv, hd = m->ds_hd;
    size_t kvdim = (size_t)nkv * hd;
    for (int r = 0; r < rows; r++) {
        int p = pos0 + r;
        if (p >= m->c.ctx) break;
        for (int ti = 0; ti < ntl; ti++)
            memcpy(m->dsa_cat + (size_t)ti * D,
                   m->ds_th + ((size_t)ti * rows + r) * D, sizeof(float) * D);
        matvec(m->dsa_h, &m->ds_fc, m->dsa_cat, m->dsa_xq, m->dsa_sx);
        rmsnorm(m->dsa_h, m->dsa_h, m->ds_hidden_norm.f, D, m->ds_eps);
        for (int li = 0; li < m->ds_L; li++) {
            Layer *L = &m->ds_layers[li];
            float *k = m->ds_ck[li] + (size_t)p * kvdim;
            float *v = m->ds_cv[li] + (size_t)p * kvdim;
            matvec(k, &L->k_proj, m->dsa_h, m->dsa_xq, m->dsa_sx);
            matvec(v, &L->v_proj, m->dsa_h, m->dsa_xq, m->dsa_sx);
            for (int i = 0; i < nkv; i++)
                rmsnorm(k + (size_t)i * hd, k + (size_t)i * hd, L->k_norm.f, hd,
                        m->ds_eps);
            ds_rope(k, nkv, hd, p, m->ds_invf, m->ds_neox);
        }
    }
    if (pos0 + rows > m->ds_ctx_len) m->ds_ctx_len = pos0 + rows;
}

/* Run S tokens from pos_base. logits may be NULL (prefill) or [S,vocab]; the common
 * case, only the last row, goes through `last_only`.
 *
 * pos_base == 0 starts a new sequence and resets the conv recurrence. Any other
 * pos_base must equal conv_pos: the conv state cannot be rewound, so a caller
 * reusing a cached prefix has to be strictly extending it. */
static void forward_chunk(M *m, const int *ids, int S, int pos_base,
                          float *logits, int last_only, Buf *b) {
    Cfg *c = &m->c;
    int D = c->hidden;
    W *embed = &m->lm_head;
    W *fnorm = &m->L[MAXL - 1].o_proj;

    float *H = b->x;
    for (int s = 0; s < S; s++) embed_row(m, ids[s], H + (size_t)s * D);

    /* DSpark reads the residual stream at ds_ntl layers, taken after the layer's own
     * output has been added and before any later layer or the final norm touches it:
     * fc + hidden_norm were trained on exactly those. */
    if (m->dspark && S > m->ds_th_cap) {
        m->ds_th_cap = S;
        free(m->ds_th);
        m->ds_th = xmalloc(sizeof(float) * (size_t)m->ds_ntl * S * D);
    }
    for (int l = 0; l < c->n_layers; l++) {
        layer_fwd(m, l, H, S, pos_base, b);
        if (!m->dspark) continue;
        for (int ti = 0; ti < m->ds_ntl; ti++)
            if (m->ds_tids[ti] == l)
                memcpy(m->ds_th + (size_t)ti * S * D, H, sizeof(float) * (size_t)S * D);
    }
    m->conv_pos = pos_base + S;
    if (m->dspark) ds_absorb(m, pos_base, S);

    if (!logits) return;
    int s0 = last_only ? S - 1 : 0;
    /* The lm_head is by far the widest tensor here, so batch it too when every
     * row's logits are wanted (--check). */
    if (!last_only && S > 1) {
        for (int s = 0; s < S; s++)
            rmsnorm(b->cy + (size_t)s * D, H + (size_t)s * D, fnorm->f, D, c->eps);
        matmul(logits, embed, b->cy, S, b->mxq, b->msx);
        return;
    }
    for (int s = s0; s < S; s++) {
        rmsnorm(b->cy, H + (size_t)s * D, fnorm->f, D, c->eps);
        float *out = logits + (size_t)(last_only ? 0 : s) * c->vocab;
        if (m->use_flash) {
            flash_logits(m, b->cy, out, b);
            if (m->flash_check) {
                /* Same row, same hidden, both heads: the probed logits must be
                 * bit-identical (only the candidate SET is approximate, not the
                 * arithmetic), and the argmax agrees whenever the exact argmax fell
                 * in a probed cluster. */
                matvec(m->flash_exact, embed, b->cy, b->xq, b->sx);
                int ea = 0, fa = 0;
                for (int i = 1; i < c->vocab; i++) {
                    if (m->flash_exact[i] > m->flash_exact[ea]) ea = i;
                    if (out[i] > out[fa]) fa = i;
                }
                for (int i = 0; i < c->vocab; i++) {
                    if (!isfinite(out[i])) continue;
                    m->flash_probed++;
                    double d = fabs((double)out[i] - m->flash_exact[i]);
                    if (d > m->flash_worst) m->flash_worst = d;
                }
                m->flash_steps++;
                m->flash_agree += (ea == fa);
            }
        } else {
            matvec(out, embed, b->cy, b->xq, b->sx);                 /* tied lm_head */
        }
    }
}

/* As forward_chunk, but for an input of any length.
 *
 * Long inputs are processed in chunks of b->S. That is exactly equivalent to one
 * big call -- positions still go through every layer in order, the conv recurrence
 * carries across the boundary and KV accumulates -- and it bounds the batched
 * projection scratch, which would otherwise scale with the full context. */
static void forward(M *m, const int *ids, int S, int pos_base,
                    float *logits, int last_only, Buf *b) {
    if (pos_base == 0) conv_reset(m);
    else if (pos_base != m->conv_pos) {
        fprintf(stderr, "internal error: forward at %d but the conv state is at %d\n",
                pos_base, m->conv_pos);
        exit(1);
    }
    for (int c0 = 0; c0 < S; c0 += b->S) {
        int cn = S - c0 < b->S ? S - c0 : b->S;
        int last = (c0 + cn == S);
        float *lg = !logits ? NULL
                  : last_only ? (last ? logits : NULL)
                  : logits + (size_t)c0 * m->c.vocab;
        forward_chunk(m, ids + c0, cn, pos_base + c0, lg, last_only, b);
    }
}

/* DSpark drafter: scratch, layers, and the block forward.
 *
 * Everything here is sized by block_size, not by context: the context lives in
 * ds_ck/ds_cv and was paid for by ds_absorb. */
typedef struct {
    float *h;                 /* the block's hidden states [BS * D] */
    float *xn, *q, *ao, *tmp, *gate, *up, *mlp;
    float *nk, *nv;           /* the block's own K/V [BS * nkv * hd] */
    int8_t *xq; float *sx;
    float *dlog;              /* draft logits [(BS-1) * V] */
    float *mfeat, *mlog;      /* markov feature [rank] and its logits [V] */
    float *conf;              /* per-drafted-position confidence [BS] */
    int *draft, *frozen;      /* [BS] */
} DBuf;

/* ds_block is the number of MASKED positions, which is what the checkpoint's
 * block_size counts; a block occupies one more row than that, row 0 being the last
 * already-confirmed token. Every row predicts the position after its own, so all
 * ds_block+1 of them yield a proposal: block_size 9 proposes 10 tokens and, if all
 * of them survive, yields an eleventh for free from the verify's last row. */
static DBuf *ds_bufs(M *m) {
    int D = m->ds_D, BS = m->ds_block + 1;
    int qmax = m->ds_nh * m->ds_hd, kvmax = m->ds_nkv * m->ds_hd;
    int wide = D;
    if (wide < qmax) wide = qmax;
    if (wide < m->ds_inter) wide = m->ds_inter;

    DBuf *b = calloc(1, sizeof *b);
    /* xn holds all BS normed rows contiguously so each projection is one batched
     * matmul over the block rather than BS matvecs: the drafter's weights get read
     * once per block instead of once per position. */
    b->h    = xmalloc(sizeof(float) * (size_t)BS * D);
    b->xn   = xmalloc(sizeof(float) * ((size_t)BS * wide + 64));
    b->q    = xmalloc(sizeof(float) * ((size_t)BS * qmax + 64));
    b->ao   = xmalloc(sizeof(float) * ((size_t)BS * qmax + 64));
    b->tmp  = xmalloc(sizeof(float) * ((size_t)BS * wide + 64));
    b->gate = xmalloc(sizeof(float) * ((size_t)BS * m->ds_inter + 64));
    b->up   = xmalloc(sizeof(float) * ((size_t)BS * m->ds_inter + 64));
    b->mlp  = xmalloc(sizeof(float) * ((size_t)BS * m->ds_inter + 64));
    b->nk   = xmalloc(sizeof(float) * ((size_t)BS * kvmax + 64));
    b->nv   = xmalloc(sizeof(float) * ((size_t)BS * kvmax + 64));
    b->xq   = xmalloc((size_t)BS * wide + 64);
    b->sx   = xmalloc(sizeof(float) * ((size_t)BS * (wide / Q40_BLK) + 64));
    b->dlog = xmalloc(sizeof(float) * (size_t)BS * m->ds_vocab);
    b->mfeat = xmalloc(sizeof(float) * (m->ds_rank ? m->ds_rank : 1));
    b->mlog = xmalloc(sizeof(float) * m->ds_vocab);
    b->conf = xmalloc(sizeof(float) * BS);
    b->draft = xmalloc(sizeof(int) * BS);
    b->frozen = xmalloc(sizeof(int) * BS);
    return b;
}

/* One draft layer's attention. Each of the S block positions attends the whole
 * absorbed context (from ds_ck/ds_cv, keyed by absolute position) plus every other
 * block position -- bidirectionally, which is the whole point: a masked position in
 * the middle of the block gets to see the ones after it. */
static void ds_attn(M *m, int li, float *H, int S, int pos_base, DBuf *b) {
    int D = m->ds_D, nh = m->ds_nh, hd = m->ds_hd;
    int nkv = m->ds_nkv, rep = nh / nkv;
    size_t kvdim = (size_t)nkv * hd;
    float scale = 1.0f / sqrtf((float)hd);
    Layer *L = &m->ds_layers[li];
    int ctx = pos_base < m->ds_ctx_len ? pos_base : m->ds_ctx_len;
    const float *CK = m->ds_ck[li], *CV = m->ds_cv[li];

    for (int s = 0; s < S; s++)
        rmsnorm(b->xn + (size_t)s * D, H + (size_t)s * D, L->operator_norm.f, D, m->ds_eps);
    matmul(b->q,  &L->q_proj, b->xn, S, b->xq, b->sx);
    matmul(b->nk, &L->k_proj, b->xn, S, b->xq, b->sx);
    matmul(b->nv, &L->v_proj, b->xn, S, b->xq, b->sx);
    for (int s = 0; s < S; s++) {
        float *q = b->q + (size_t)s * nh * hd;
        float *k = b->nk + (size_t)s * kvdim;
        for (int i = 0; i < nh; i++)
            rmsnorm(q + (size_t)i * hd, q + (size_t)i * hd, L->q_norm.f, hd, m->ds_eps);
        ds_rope(q, nh, hd, pos_base + s, m->ds_invf, m->ds_neox);
        for (int i = 0; i < nkv; i++)
            rmsnorm(k + (size_t)i * hd, k + (size_t)i * hd, L->k_norm.f, hd, m->ds_eps);
        ds_rope(k, nkv, hd, pos_base + s, m->ds_invf, m->ds_neox);
        /* fold the attention scale into q once rather than into every score */
        for (int i = 0; i < nh * hd; i++) q[i] *= scale;
    }

    /* Online softmax, so nothing here is sized by the context: a score buffer over
     * a full-attention context would be a per-thread array of ctx floats. */
    #pragma omp parallel for collapse(2) schedule(static)
    for (int s = 0; s < S; s++) {
        for (int hh = 0; hh < nh; hh++) {
            const float *qq = b->q + ((size_t)s * nh + hh) * hd;
            float *ov = b->ao + ((size_t)s * nh + hh) * hd;
            size_t koff = (size_t)(hh / rep) * hd;
            float mx = -INFINITY, z = 0.0f;
            memset(ov, 0, sizeof(float) * hd);
            for (int t = 0; t < ctx + S; t++) {
                const float *kk = t < ctx ? CK + (size_t)t * kvdim + koff
                                          : b->nk + (size_t)(t - ctx) * kvdim + koff;
                const float *vv = t < ctx ? CV + (size_t)t * kvdim + koff
                                          : b->nv + (size_t)(t - ctx) * kvdim + koff;
                float score = head_dot(qq, kk, hd);
                float nm = score > mx ? score : mx;
                float a = expf(mx - nm), w = expf(score - nm), nz = a * z + w;
                float old = z ? a * z / nz : 0.0f, add = w / nz;
                for (int d = 0; d < hd; d++) ov[d] = old * ov[d] + add * vv[d];
                mx = nm; z = nz;
            }
        }
    }

    matmul(b->tmp, &L->o_proj, b->ao, S, b->xq, b->sx);
    for (int s = 0; s < S; s++) {
        float *h = H + (size_t)s * D, *o = b->tmp + (size_t)s * D;
        for (int i = 0; i < D; i++) h[i] += o[i];
    }
}

/* All draft layers over the block. H comes in as embeddings and goes out final-normed
 * and ready for the target's lm_head. Touches no persistent state, so a refinement
 * pass can simply re-run it. */
static void ds_forward(M *m, float *H, int S, int pos_base, DBuf *b) {
    int D = m->ds_D, MI = m->ds_inter;
    for (int li = 0; li < m->ds_L; li++) {
        ds_attn(m, li, H, S, pos_base, b);        /* residual added inside */
        Layer *L = &m->ds_layers[li];
        for (int s = 0; s < S; s++)
            rmsnorm(b->xn + (size_t)s * D, H + (size_t)s * D, L->ffn_norm.f, D, m->ds_eps);
        matmul(b->gate, &L->mlp_gate, b->xn, S, b->xq, b->sx);
        matmul(b->up, &L->mlp_up, b->xn, S, b->xq, b->sx);
        for (size_t i = 0; i < (size_t)S * MI; i++) b->mlp[i] = silu(b->gate[i]) * b->up[i];
        matmul(b->tmp, &L->mlp_down, b->mlp, S, b->xq, b->sx);
        for (int s = 0; s < S; s++) {
            float *h = H + (size_t)s * D, *o = b->tmp + (size_t)s * D;
            for (int i = 0; i < D; i++) h[i] += o[i];
        }
    }
    for (int s = 0; s < S; s++)
        rmsnorm(H + (size_t)s * D, H + (size_t)s * D, m->ds_norm.f, D, m->ds_eps);
}

/* Load the drafter from dspark.manifest.txt / dspark.bin. Returns 0 if the container
 * has none, which is not an error until --dspark asks for one. */
static int ds_load(M *m, const char *dir) {
    char p[4096];
    snprintf(p, sizeof p, "%s/dspark.manifest.txt", dir);
    FILE *f = fopen(p, "r");
    if (!f) return 0;

    char line[1024];
    int ndense = 0, di = 0;
    DEnt *dd = NULL;
    m->ds_theta = 1000000.0f;
    m->ds_neox = 1;
    while (fgets(line, sizeof line, f)) {
        char k[64];
        if (sscanf(line, "cfg %63s", k) == 1) {
            char *v = line + 4 + strlen(k) + 1;
            if (!strcmp(k, "target_layer_ids")) {
                int n = 0;
                for (char *t = strtok(v, " \n"); t && n < MAXL; t = strtok(NULL, " \n"))
                    m->ds_tids[n++] = atoi(t);
                m->ds_ntl = n;
            }
            else if (!strcmp(k, "hidden"))            m->ds_D = atoi(v);
            else if (!strcmp(k, "n_layers"))          m->ds_L = atoi(v);
            else if (!strcmp(k, "n_heads"))           m->ds_nh = atoi(v);
            else if (!strcmp(k, "head_dim"))          m->ds_hd = atoi(v);
            else if (!strcmp(k, "n_kv_heads"))        m->ds_nkv = atoi(v);
            else if (!strcmp(k, "intermediate_size")) m->ds_inter = atoi(v);
            else if (!strcmp(k, "vocab_size"))        m->ds_vocab = atoi(v);
            else if (!strcmp(k, "eps"))               m->ds_eps = atof(v);
            else if (!strcmp(k, "rope_theta"))        m->ds_theta = atof(v);
            else if (!strcmp(k, "rope_neox"))         m->ds_neox = atoi(v);
            else if (!strcmp(k, "block_size"))        m->ds_block = atoi(v);
            else if (!strcmp(k, "mask_token_id"))     m->ds_mask_id = atoi(v);
            else if (!strcmp(k, "markov_rank"))       m->ds_rank = atoi(v);
            else if (!strcmp(k, "has_confidence"))    m->ds_has_conf = atoi(v);
            continue;
        }
        if (sscanf(line, "ndense %d", &ndense) == 1) { dd = calloc(ndense, sizeof *dd); continue; }
        char nm[96];
        long long off, len; int fmt, O, I;
        if (dd && sscanf(line, "dense %95s %lld %lld %d %d %d", nm, &off, &len, &fmt, &O, &I) == 6) {
            snprintf(dd[di].name, sizeof dd[di].name, "%s", nm);
            dd[di].off = off; dd[di].len = len; dd[di].fmt = fmt;
            dd[di].O = O; dd[di].I = I; di++;
        }
    }
    fclose(f);
    if (!dd || !m->ds_L) { free(dd); return 0; }

    snprintf(p, sizeof p, "%s/dspark.bin", dir);
    int fd = open(p, O_RDONLY);
    if (fd < 0) { free(dd); return 0; }
    off_t sz = lseek(fd, 0, SEEK_END);
    size_t cap;
    uint8_t *blob = gpu_weight_alloc(sz, &cap, g_use_gpu, xmalloc);
    for (off_t o = 0; o < sz;) {
        ssize_t r = pread(fd, blob + o, sz - o, o);
        if (r <= 0) { perror("read dspark.bin"); exit(1); }
        o += r;
    }
    close(fd);
    m->ds_blob = blob;
    if (g_use_gpu && !gpu_map(blob, (size_t)sz, cap))
        fprintf(stderr, "metal: could not map the drafter; it will run on the CPU\n");

    m->ds_fc          = dense_bind(dd, ndense, blob, "fc");
    m->ds_hidden_norm = dense_bind(dd, ndense, blob, "hidden_norm");
    m->ds_norm        = dense_bind(dd, ndense, blob, "norm");
    if (m->ds_rank) {
        m->ds_mk1 = dense_bind(dd, ndense, blob, "markov_w1");
        m->ds_mk2 = dense_bind(dd, ndense, blob, "markov_w2");
    }
    if (m->ds_has_conf) {
        m->ds_conf_w = dense_bind(dd, ndense, blob, "conf_w");
        m->ds_conf_b = dense_bind(dd, ndense, blob, "conf_b");
    }
    /* The draft layers reuse the Layer struct, so the Qwen3-style names land in the
     * lfm25 slots that play the same role: operator_norm is its input_layernorm and
     * ffn_norm its post_attention_layernorm. */
    char nm[128];
    for (int l = 0; l < m->ds_L; l++) {
        Layer *L = &m->ds_layers[l];
        #define B(fld, s) do { snprintf(nm, sizeof nm, "layers.%d." s, l); \
                               L->fld = dense_bind(dd, ndense, blob, nm); } while (0)
        B(operator_norm, "input_layernorm");
        B(ffn_norm, "post_attention_layernorm");
        B(q_proj, "q_proj"); B(k_proj, "k_proj"); B(v_proj, "v_proj"); B(o_proj, "o_proj");
        B(q_norm, "q_norm"); B(k_norm, "k_norm");
        B(mlp_gate, "mlp_gate"); B(mlp_up, "mlp_up"); B(mlp_down, "mlp_down");
        #undef B
    }
    free(dd);

    if (m->ds_D != m->c.hidden) {
        fprintf(stderr, "dspark: hidden %d != target %d\n", m->ds_D, m->c.hidden); exit(1);
    }
    if (m->ds_vocab != m->c.vocab) {
        fprintf(stderr, "dspark: vocab %d != target %d\n", m->ds_vocab, m->c.vocab); exit(1);
    }
    for (int i = 0; i < m->ds_ntl; i++)
        if (m->ds_tids[i] >= m->c.n_layers) {
            fprintf(stderr, "dspark: target layer %d out of range\n", m->ds_tids[i]); exit(1);
        }

    m->ds_invf = xmalloc(sizeof(float) * (size_t)(m->ds_hd / 2 + 1));
    for (int i = 0; i < m->ds_hd / 2; i++)
        m->ds_invf[i] = powf(m->ds_theta, -(float)(2 * i) / (float)m->ds_hd);

    size_t kvdim = (size_t)m->ds_nkv * m->ds_hd;
    for (int l = 0; l < m->ds_L; l++) {
        m->ds_ck[l] = xmalloc(sizeof(float) * (size_t)m->c.ctx * kvdim);
        m->ds_cv[l] = xmalloc(sizeof(float) * (size_t)m->c.ctx * kvdim);
    }
    m->ds_ctx_len = 0;
    int wideA = m->ds_ntl * m->ds_D;
    m->dsa_cat = xmalloc(sizeof(float) * wideA);
    m->dsa_h   = xmalloc(sizeof(float) * m->ds_D);
    m->dsa_xq  = xmalloc(wideA + 64);
    m->dsa_sx  = xmalloc(sizeof(float) * (wideA / Q40_BLK + 8));
    m->ds_th_cap = m->ds_block + 2;
    m->ds_th = xmalloc(sizeof(float) * (size_t)m->ds_ntl * m->ds_th_cap * m->ds_D);
    m->dspark = 1;
    return 1;
}

/* pinning */
typedef struct { int64_t n; int e; } EC;
static int ec_desc(const void *a, const void *b) {
    int64_t x = ((const EC *)a)->n, y = ((const EC *)b)->n;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* Load usage.bin (if any) and pin the top-`npin` experts of each layer. */
static void pin_load(M *m, int npin) {
    Cfg *c = &m->c;
    int S = c->slots_per_layer, E = c->n_experts;
    if (npin <= 0) return;
    if (npin >= S) npin = S - 1;             /* always leave room for a miss */
    m->npin = npin;

    FILE *f = fopen(m->usage_path, "rb");
    if (!f) { m->npin = 0; return; }
    int64_t *u = calloc((size_t)c->n_layers * E, 8);
    size_t want = (size_t)c->n_layers * E;
    if (fread(u, 8, want, f) != want) { free(u); fclose(f); m->npin = 0; return; }
    fclose(f);

    double t0 = now();
    int64_t pinned = 0, tot = 0, hot = 0;
    EC *ec = malloc(sizeof(EC) * E);
    for (int l = 0; l < c->n_layers; l++) {
        if (!m->esz[l]) continue;            /* conv / dense layers hold no experts */
        for (int e = 0; e < E; e++) { ec[e].n = u[(size_t)l * E + e]; ec[e].e = e; }
        qsort(ec, E, sizeof(EC), ec_desc);
        for (int e = 0; e < E; e++) tot += ec[e].n;
        for (int i = 0; i < npin; i++) {
            if (ec[i].n == 0) break;         /* never routed: pinning it is dead RAM */
            Slot *s = &m->slots[(size_t)l * S + i];
            slot_read(m, l, ec[i].e, s->buf);
            s->eid = ec[i].e;
            s->pinned = 1;
            s->used = ~0ULL;
            hot += ec[i].n;
            pinned++;
        }
    }
    free(ec); free(u);
    fprintf(stderr, "pin: %lld experts (%d/layer) in %.1fs; they took %.1f%% of "
            "past routing\n", (long long)pinned, npin, now() - t0,
            tot ? 100.0 * hot / tot : 0.0);
}

/* Merge this run's counts into usage.bin so the pin set improves over runs. */
static void pin_save(M *m) {
    Cfg *c = &m->c;
    size_t n = (size_t)c->n_layers * c->n_experts;
    int64_t *u = calloc(n, 8);
    FILE *f = fopen(m->usage_path, "rb");
    if (f) { if (fread(u, 8, n, f) != n) memset(u, 0, n * 8); fclose(f); }
    for (size_t i = 0; i < n; i++) u[i] += m->ucount[i];
    f = fopen(m->usage_path, "wb");
    if (f) { fwrite(u, 8, n, f); fclose(f); }
    free(u);
}

/* init */
static void init(M *m, const char *dir, int n_io, int ctx_override, double ram_gb,
                 int kb, int vb, int rwin, int tile) {
    m->kv_conf = INT_MAX;                   /* nothing speculative yet */
    m->tile = tile > 0 ? tile : 128;
    /* KVARN_RWIN is a floor, not the ring size: KVarN seals whole tiles, so the
     * ring is rounded up to a whole number of them (kvarn_window). */
    m->rwin = kvarn_window(rwin > 0 ? rwin : 128, m->tile);
    manifest(m, dir);
    Cfg *c = &m->c;

    /* --ctx overrides what the container was converted with, and may go up: the
     * container's ctx only fixed slots_per_layer, and the weights do not care.
     * Whether that overshoots the conversion's budget depends on bytes rather than
     * on the context number -- with --kv a longer context can cost less -- so the
     * comparison happens below, once the real KV size is known. */
    int ctx_planned = c->ctx;
    if (ctx_override > 0) c->ctx = ctx_override;
    m->ucount = calloc((size_t)c->n_layers * c->n_experts, 8);
    snprintf(m->usage_path, sizeof m->usage_path, "%s/usage.bin", dir);

    m->inv_freq = xmalloc(sizeof(float) * (size_t)(c->head_dim / 2 + 1));
    for (int i = 0; i < c->head_dim / 2; i++)
        m->inv_freq[i] = powf(c->rope_theta, -(float)(2 * i) / (float)c->head_dim);

    m->kv_k = calloc(c->n_layers, sizeof(float *));
    m->kv_v = calloc(c->n_layers, sizeof(float *));
    m->ring_pos = calloc(c->n_layers, sizeof(int *));
    m->pk = calloc(c->n_layers, sizeof(uint8_t *));
    m->pv = calloc(c->n_layers, sizeof(uint8_t *));
    m->qk = calloc(c->n_layers, sizeof(Kvarn));
    m->qv = calloc(c->n_layers, sizeof(Kvarn));
    m->conv_state = calloc(c->n_layers, sizeof(float *));

    size_t kvb = 0, cvb = 0;
    int quant = kb > 0;
    for (int l = 0; l < c->n_layers; l++) {
        if (!c->layer_types[l]) {                    /* conv layer: state, no KV */
            size_t n = (size_t)(c->conv_L - 1) * c->hidden;
            if (!n) n = 1;
            m->conv_state[l] = xmalloc(sizeof(float) * n);
            memset(m->conv_state[l], 0, sizeof(float) * n);
            cvb += sizeof(float) * n;
            continue;
        }
        int hd = c->head_dim, nkv = c->n_kv_heads, cap = c->ctx;

        int W = quant ? (m->rwin < cap ? m->rwin : cap) : cap;
        m->kv_k[l] = xmalloc(sizeof(float) * (size_t)W * nkv * hd);
        m->kv_v[l] = xmalloc(sizeof(float) * (size_t)W * nkv * hd);
        m->ring_pos[l] = xmalloc(sizeof(int) * (size_t)W);
        for (int i = 0; i < W; i++) m->ring_pos[l][i] = -1;
        kvb += 2 * sizeof(float) * (size_t)W * nkv * hd;

        if (quant) {
            /* One codec per (layer, K/V). The last argument is which way up the
             * tile is balanced, which kvarn.h's header explains; note that it is
             * not how the codes end up stored. Nothing here is seeded, so an
             * encoder and a decoder built from the same config agree without
             * sharing any state. */
            kvarn_init(&m->qk[l], hd, kb, m->tile, 1);
            kvarn_init(&m->qv[l], hd, vb, m->tile, 0);
            size_t nt = (size_t)kvarn_ntiles(cap, m->tile) * nkv;
            m->pk[l] = xmalloc(m->qk[l].bytes * nt);
            m->pv[l] = xmalloc(m->qv[l].bytes * nt);
            kvb += (m->qk[l].bytes + m->qv[l].bytes) * nt;
        }
    }
    fprintf(stderr, "kv: %.0f MiB for ctx %d", kvb / 1048576.0, c->ctx);
    if (quant) fprintf(stderr, " (KVarN K%d/V%d, tile %d, f32 ring %d)",
                       kb, vb, m->tile, m->rwin);
    else       fprintf(stderr, " (f32, by --kv off)");
    fprintf(stderr, ";  conv state: %.0f KiB\n", cvb / 1024.0);

    /* Compare against what the conversion budgeted (an f32 KV at the container's own
     * ctx). Only an actual overshoot warrants a warning -- --kv routinely buys a
     * longer context for fewer bytes than the plan assumed. */
    {
        size_t planned = 0;
        for (int l = 0; l < c->n_layers; l++)
            if (c->layer_types[l])
                planned += 2 * sizeof(float) * (size_t)ctx_planned
                         * c->n_kv_heads * c->head_dim;
        /* With an explicit --ram the cache is about to be re-planned against this
         * very figure, so the overshoot is already accounted for. */
        if (kvb > planned && ram_gb <= 0)
            fprintf(stderr, "warning: that is %.0f MiB more KV than the container's "
                    "plan budgeted (%.0f MiB for ctx %d, f32), so total RAM will "
                    "exceed the conversion's --ram%s\n",
                    (kvb - planned) / 1048576.0, planned / 1048576.0, ctx_planned,
                    quant ? "" : "; dropping --kv off would cut it a lot");
    }

    /* expert-cache plan
     * slots_per_layer is the only thing the conversion's --ram fixed, and nothing in
     * the container depends on it: experts are read one at a time and the cache is
     * a plain LRU. So a runtime --ram re-runs the planner of tools/convert_lfm25.py
     * against figures now known -- the resident dense blob and the KV just
     * allocated. Each extra slot per layer costs the SUM of the layer-specific
     * blob sizes: each layer allocates its own format below. */
    if (ram_gb > 0) {
        int64_t esz_sum = 0;
        for (int l = 0; l < c->n_layers; l++) esz_sum += g_use_gpu ? gpu_capacity(m->esz[l]) : (size_t)m->esz[l];
        if (esz_sum) {
            int64_t scratch = 192 << 20;
            int64_t avail = (int64_t)(ram_gb * (double)(1LL << 30))
                          - (int64_t)m->dense_len - (int64_t)kvb - (int64_t)cvb
                          - scratch;
            int64_t per = avail > 0 ? avail / esz_sum : 0;
            if (per > c->n_experts) per = c->n_experts;
            if (per < c->topk) {
                double min_gb = ((double)m->dense_len + (double)kvb + (double)cvb
                                 + (double)scratch
                                 + (double)c->topk * esz_sum) / (double)(1LL << 30);
                fprintf(stderr, "--ram %g GB leaves room for %lld experts per layer, "
                        "below topk=%d: this model needs %.2f GB at this context%s\n",
                        ram_gb, (long long)per, c->topk, min_gb,
                        quant ? "" : " (dropping --kv off would lower it)");
                exit(1);
            }
            c->slots_per_layer = (int)per;
        }
        fprintf(stderr, "ram: %g GB budget -> %d slots/layer "
                "(dense %.0f MiB + kv %.0f MiB + cache %.0f MiB)\n",
                ram_gb, c->slots_per_layer, m->dense_len / 1048576.0,
                kvb / 1048576.0, (double)c->slots_per_layer * esz_sum / 1048576.0);
    }
    if (c->slots_per_layer < c->topk) {
        fprintf(stderr, "slots_per_layer=%d < topk=%d: raise --ram\n",
                c->slots_per_layer, c->topk);
        exit(1);
    }
    {
        size_t ns = (size_t)c->n_layers * c->slots_per_layer;
        m->slots = calloc(ns, sizeof(Slot));
        for (int l = 0; l < c->n_layers; l++)
            for (int i = 0; i < c->slots_per_layer; i++) {
                Slot *s = &m->slots[(size_t)l * c->slots_per_layer + i];
                s->eid = -1;
                /* sized for this layer's format: edge-layer experts are bigger */
                size_t cap;
                s->buf = m->esz[l] ? gpu_weight_alloc(m->esz[l], &cap, g_use_gpu, xmalloc) : NULL;
                /* Map each slot once, up front: the streaming layer overwrites the
                 * bytes but never the address, so the mapping stays valid all run. */
                if (g_use_gpu && s->buf && !gpu_map(s->buf, (size_t)m->esz[l], cap)) {
                    fprintf(stderr, "metal: could not map expert slots; using CPU\n");
                    g_use_gpu = 0;
                }
            }
    }

    m->qcap = 2 * c->slots_per_layer;
    if (m->qcap < 2) m->qcap = 2;
    m->q = calloc((size_t)m->qcap, sizeof *m->q);
    if (!m->q) { fprintf(stderr, "OOM expert I/O queue\n"); exit(1); }
    pthread_mutex_init(&m->mu, NULL);
    pthread_cond_init(&m->cv, NULL);
    pthread_cond_init(&m->done, NULL);
    m->n_io = n_io;
    m->io = calloc(n_io, sizeof(pthread_t));
    for (int i = 0; i < n_io; i++) pthread_create(&m->io[i], NULL, io_worker, m);
}

static Buf *bufs(M *m, int Smax) {
    Cfg *c = &m->c;
    int D = c->hidden, K = c->topk;
    int qmax = c->n_heads * c->head_dim;
    int kvmax = c->n_kv_heads * c->head_dim;
    int imax = c->dense_inter > c->moe_inter ? c->dense_inter : c->moe_inter;
    int wide = qmax > c->vocab ? qmax : c->vocab;
    if (wide < D) wide = D;
    if (wide < imax) wide = imax;
    if (wide < 3 * D) wide = 3 * D;              /* conv in_proj output */
    /* widest contracted dimension any matmul sees (lm_head contracts over D, not
     * vocab); the batched activation scratch is sized by it */
    int cmax = D > imax ? D : imax;

    Buf *b = calloc(1, sizeof *b);
    b->S = Smax;
    b->x    = xmalloc(sizeof(float) * (size_t)Smax * D);
    b->eout = xmalloc(sizeof(float) * (size_t)Smax * D);   /* ffn-normed input */
    b->h2   = xmalloc(sizeof(float) * (size_t)Smax * D);   /* MoE output */
    b->xn   = xmalloc(sizeof(float) * ((size_t)Smax * D + wide));
#ifdef MINICPM5
    b->attn_gate = xmalloc(sizeof(float) * (size_t)Smax * qmax);
    if (cmax < qmax) cmax = qmax; /* o_proj contracts over heads, not hidden */
#endif
    b->q    = xmalloc(sizeof(float) * ((size_t)Smax * qmax + 64));
    b->k    = xmalloc(sizeof(float) * ((size_t)Smax * kvmax + 64));
    b->v    = xmalloc(sizeof(float) * ((size_t)Smax * kvmax + 64));
    b->o    = xmalloc(sizeof(float) * ((size_t)Smax * qmax + 64));
    b->tmp  = xmalloc(sizeof(float) * ((size_t)Smax * D + wide));
    b->mlp  = xmalloc(sizeof(float) * ((size_t)Smax * imax + 64));
    b->bcx  = xmalloc(sizeof(float) * ((size_t)Smax * 3 * D + 64));
    b->cy   = xmalloc(sizeof(float) * ((size_t)Smax * D + 64));
    b->gate = xmalloc(sizeof(float) * ((size_t)Smax * imax + 64));
    b->up   = xmalloc(sizeof(float) * ((size_t)Smax * imax + 64));
    b->mxq  = xmalloc((size_t)Smax * cmax + 64);
    b->msx  = xmalloc(sizeof(float) * ((size_t)Smax * (cmax / Q40_BLK) + 64));
    b->rwt  = xmalloc(sizeof(float) * (c->n_experts + 64));
    b->xq   = xmalloc(wide + 64);
    b->hq   = xmalloc(wide + 64);
    b->sx   = xmalloc(sizeof(float) * (wide / Q40_BLK + 8));
    b->hs   = xmalloc(sizeof(float) * (wide / Q40_BLK + 8));
    b->eidx = xmalloc(sizeof(int) * (size_t)Smax * K);
    b->ewt  = xmalloc(sizeof(float) * (size_t)Smax * K);
    b->rows = xmalloc(sizeof(int) * (size_t)Smax * K);
    b->roww = xmalloc(sizeof(float) * (size_t)Smax * K);
    b->uniq = xmalloc(sizeof(int) * c->n_experts);
    if (g_use_gpu) {
        b->gx = xmalloc(sizeof(float) * ((size_t)Smax * D + 64));
        b->gg = xmalloc(sizeof(float) * ((size_t)Smax * c->moe_inter + 64));
        b->gu = xmalloc(sizeof(float) * ((size_t)Smax * c->moe_inter + 64));
        b->gd = xmalloc(sizeof(float) * ((size_t)Smax * D + 64));
    }
    b->egate = xmalloc(sizeof(float) * (size_t)Smax * (c->moe_inter + 64));
    b->exq  = xmalloc((size_t)Smax * (D + 64));
    b->ehq  = xmalloc((size_t)Smax * (c->moe_inter + 64));
    b->esx  = xmalloc(sizeof(float) * (size_t)Smax * (D / Q40_BLK + 8));
    b->ehs  = xmalloc(sizeof(float) * (size_t)Smax * (c->moe_inter / Q40_BLK + 8));
    if (c->flash_n_clusters) {
        b->fsim = xmalloc(sizeof(float) * (c->flash_n_clusters + 64));
        b->fsel = xmalloc(sizeof(int) * (c->flash_n_clusters + 64));
        size_t nf = (size_t)c->flash_n_probes * c->flash_cluster_size
                  + c->flash_n_force + 64;
        b->fids = xmalloc(sizeof(int) * nf);
    }
    return b;
}

/* sampling */
#ifdef MINICPM5
static int server_think = 1, server_creative;
static void minicpm_preset(int think, int creative, float *temp, float *topp,
                           int *topk, float *penalty, float *presence) {
    *temp = think && !creative ? 1.0f : 0.7f;
    *topp = think ? 0.95f : 0.80f;
    *topk = think ? 0 : 20;
    *penalty = think && creative ? 1.05f : 1.0f;
    *presence = think ? 0 : creative ? 0.5f : 1.5f;
}
/* Presence counts only the completion, and only once per distinct ID. */
static void apply_presence(float *logits, const int *ids, int n, int V,
                           float penalty, unsigned char *seen) {
    if (!penalty) return;
    memset(seen, 0, V);
    for (int i = 0; i < n; i++) {
        int id = ids[i];
        if (!seen[id]) logits[id] -= penalty;
        seen[id] = 1;
    }
}
#endif
typedef struct { float p; int i; } PI;
static int pi_desc(const void *a, const void *b) {
    float x = ((const PI *)a)->p, y = ((const PI *)b)->p;
    return x < y ? 1 : x > y ? -1 : 0;
}
/* HF-style repetition penalty over the whole context: every token already in the
 * sequence has its logit divided by pen when positive, multiplied when negative,
 * and only once no matter how often it occurs. Applied to the fresh logits before
 * temperature, so it also bites in greedy mode. */
static void repetition_penalty(float *logits, int V, const int *ids, int n,
                               float pen, unsigned char *seen) {
    if (pen == 1.0f || n <= 0) return;
    memset(seen, 0, (size_t)V);
    for (int i = 0; i < n; i++) {
        int t = ids[i];
        if ((unsigned)t >= (unsigned)V || seen[t]) continue;
        seen[t] = 1;
        logits[t] = logits[t] > 0 ? logits[t] / pen : logits[t] * pen;
    }
}

/* temperature + top-k + nucleus. Greedy when temp <= 0. top_k is applied before
 * top_p, which is the order HF uses. LFM2.5's own generation defaults are
 * temp 0.2 / top_k 80 (generation_config.json). */
static int sample(const float *logits, int V, float temp, float topp, int topk,
                  float minp, PI *buf, uint64_t *rng) {
    if (temp <= 0) {
        int am = 0;
        for (int i = 1; i < V; i++) if (logits[i] > logits[am]) am = i;
        return am;
    }
    float mx = -1e30f;
    for (int i = 0; i < V; i++) if (logits[i] > mx) mx = logits[i];
    double sum = 0;
    for (int i = 0; i < V; i++) {
        buf[i].p = expf((logits[i] - mx) / temp);
        buf[i].i = i;
        sum += buf[i].p;
    }
    for (int i = 0; i < V; i++) buf[i].p /= (float)sum;
    qsort(buf, V, sizeof(PI), pi_desc);

    int n = V;
    if (topk > 0 && topk < n) n = topk;           /* top-k first ... */

    while (n > 1 && buf[n - 1].p < minp * buf[0].p) n--;
    double kept = 1;
#ifdef MINICPM5
    /* Apply top-p to the distribution renormalized after top-k/min-p. */
    kept = 0;
    for (int i = 0; i < n; i++) kept += buf[i].p;
#endif
    double cum = 0;                               /* ... then nucleus within it */
    int mm = n;
    for (int i = 0; i < n; i++) {
        cum += buf[i].p;
        if (cum >= topp * kept) { mm = i + 1; break; }
    }
    n = mm;
    double tot = 0;
    for (int i = 0; i < n; i++) tot += buf[i].p;

    *rng = *rng * 6364136223846793005ULL + 1442695040888963407ULL;
    double r = ((*rng >> 11) / (double)(1ULL << 53)) * tot;
    double acc = 0;
    for (int i = 0; i < n; i++) { acc += buf[i].p; if (r <= acc) return buf[i].i; }
    return buf[n - 1].i;
}

/* DSpark: draft a block, then verify it with one target forward.
 *
 * The markov head is what makes this more than DFlash: masking a block destroys the
 * dependency between neighbouring positions, and a rank-256 bigram factorisation puts
 * a cheap version of it back. Resolving it is sequential, but only over the block and
 * only over a 256-wide contraction, so it costs a fraction of the lm_head pass it
 * corrects. */
static int ds_draft(M *m, DBuf *b, int first_tok, int pos, int d) {
    int D = m->ds_D, V = m->ds_vocab, R = m->ds_rank;
    W *embed = &m->L[MAXL - 1].q_proj;
    int ndraft = d;
    int markov = R && g_ds_markov;
    int npass = g_ds_refine + 1;

    for (int i = 0; i < ndraft; i++) { b->frozen[i] = 0; b->conf[i] = 1.0f; }

    for (int pass = 0; pass < npass; pass++) {
        int last_pass = (pass == npass - 1);

        /* Row 0 is the last real token; the rest are masks, except any the previous
         * pass was confident enough about to hand back as a real embedding. Row i
         * stands at position pos+i, whose token is draft[i-1]. */
        embed_row(m, first_tok, b->h);
        for (int i = 1; i < d; i++)
            embed_row(m, b->frozen[i - 1] ? b->draft[i - 1] : m->ds_mask_id,
                      b->h + (size_t)i * D);

        ds_forward(m, b->h, d, pos, b);

        /* Row i sits at absolute position pos+i and predicts the position AFTER it,
         * exactly as a causal row would: row 0 (the last confirmed token) gives
         * draft[0], and the mask at pos+i gives draft[i] for pos+i+1. Reading row
         * i+1 instead costs about thirty points of first-position acceptance.
         *
         * One batched pass over the tied lm_head for all of them: it is 140 MiB at
         * q4_0 and reading it once per block instead of once per position is most of
         * what makes drafting cheap. */
        matmul(b->dlog, embed, b->h, ndraft, b->xq, b->sx);

        int prev = first_tok;
        for (int i = 0; i < ndraft; i++) {
            float *dl = b->dlog + (size_t)i * V;
            if (markov || m->ds_has_conf) {
                const uint8_t *row = m->ds_mk1.q
                                   + (size_t)prev * fmt_row_bytes(m->ds_mk1.fmt, R);
                if (m->ds_mk1.fmt == FMT_Q80)      q80_dequant_row(row, b->mfeat, R);
                else if (m->ds_mk1.fmt == FMT_Q40) q40_dequant_row(row, b->mfeat, R);
                else memcpy(b->mfeat, (const float *)row, sizeof(float) * R);
            }
            if (markov) {
                matvec(b->mlog, &m->ds_mk2, b->mfeat, b->xq, b->sx);
                for (int j = 0; j < V; j++) dl[j] += b->mlog[j];
            }
            int am = 0;
            for (int j = 1; j < V; j++) if (dl[j] > dl[am]) am = j;
            b->draft[i] = am;              /* the drafter is greedy, as the reference is */

            if (m->ds_has_conf && last_pass) {
                /* Linear(hidden + rank -> 1) over concat(this row's final hidden,
                 * the markov feature of the token before it), squashed. */
                const float *cw = m->ds_conf_w.f, *hrow = b->h + (size_t)i * D;
                double s = m->ds_conf_b.f[0];
                for (int j = 0; j < D; j++) s += (double)cw[j] * hrow[j];
                for (int j = 0; j < R; j++) s += (double)cw[D + j] * b->mfeat[j];
                b->conf[i] = 1.0f / (1.0f + expf(-(float)s));
            }
            if (!last_pass && !b->frozen[i]) {
                /* Freeze on the drafter's own max softmax probability rather than on
                 * the confidence head: this asks "is this token settled", which is
                 * what the next pass needs, not "will the target agree". */
                double sum = 0;
                for (int j = 0; j < V; j++) sum += expf(dl[j] - dl[am]);
                if (1.0 / sum >= g_ds_freeze) b->frozen[i] = 1;
            }
            prev = am;
        }
    }

    /* Trim where the drafter itself stops believing the block. Off by default: the
     * reference proposes the whole block and lets the target sort it out, and a
     * target forward over 10 rows costs barely more than over 4. */
    if (m->ds_has_conf && g_ds_conf > 0.0f)
        for (int i = 0; i < ndraft; i++)
            if (b->conf[i] < g_ds_conf) return i;
    return ndraft;
}

/* Verify a drafted block. ids[pos] holds the last confirmed token on entry; accepted
 * tokens are written to ids[pos+1 ...] and the count of them returned, with the
 * target's own next token left in *next_tok.
 *
 * Acceptance is equality with what the target's sampler would have produced, drawn
 * from the same RNG stream in the same order. That is stricter than the usual
 * rejection test at temp > 0 and accepts less often for it, but every emitted token
 * is then literally one the target produced rather than one drawn from the right
 * distribution.
 *
 * That is not the same as reproducing the non-speculative run token for token, and it
 * does not: the verify is a batched forward and decode is a single-row one, and the
 * two agree only to ~1e-6 (which is what `--check --nobatch` measures), so greedy can
 * flip on a near-tie. See the Makefile's check-lfm25 comment for how to tell that
 * apart from a rewind bug. */
static int ds_step(M *m, Buf *bt, DBuf *bd, int *ids, int pos, int d,
                   float temp, float topp, int topk, float penalty,
                   unsigned char *seen, PI *pbuf, uint64_t *rng,
                   float *vlog, int *next_tok) {
    Cfg *c = &m->c;
    int V = c->vocab;
    int ndraft = ds_draft(m, bd, ids[pos], pos, d);

    /* Verify [last confirmed token, draft...] at positions pos..pos+ndraft in one
     * forward. Row j predicts position pos+j+1, so it is row j that judges draft[j],
     * and row ndraft comes free: if the whole block survives, it is the next token. */
    int batch[DS_MAXBLOCK + 2];
    batch[0] = ids[pos];
    for (int i = 0; i < ndraft; i++) batch[i + 1] = bd->draft[i];
    m->kv_conf = pos - 1;
    m->snap_on = 1;
    forward(m, batch, ndraft + 1, pos, vlog, 0, bt);
    m->snap_on = 0;

    int n = 0;
    for (; n < ndraft; n++) {
        float *lg = vlog + (size_t)n * V;
        repetition_penalty(lg, V, ids, pos + n + 1, penalty, seen);
        int t = sample(lg, V, temp, topp, topk, 0, pbuf, rng);
        if (t != bd->draft[n]) { *next_tok = t; break; }
        ids[pos + n + 1] = t;
    }
    if (n == ndraft) {
        float *lg = vlog + (size_t)ndraft * V;
        repetition_penalty(lg, V, ids, pos + ndraft + 1, penalty, seen);
        *next_tok = sample(lg, V, temp, topp, topk, 0, pbuf, rng);
    }

    /* Undo the speculation: the conv recurrence back to where the accepted prefix
     * left it (see conv_snap), and the drafter's context cache made to forget the
     * positions it absorbed past that. The KV needs nothing. */
    if (n < ndraft) {
        Cfg *cc = &m->c;
        size_t sn = (size_t)(cc->conv_L - 1) * cc->hidden;
        for (int l = 0; l < cc->n_layers; l++)
            if (!cc->layer_types[l])
                memcpy(m->conv_state[l], m->conv_snap[l] + (size_t)n * sn,
                       sizeof(float) * sn);
        m->conv_pos = pos + n + 1;
    }
    m->kv_conf = pos + n;
    m->ds_ctx_len = pos + n + 1;

    m->ds_steps++;
    m->ds_proposed += ndraft;
    m->ds_accepted += n;
    for (int i = 0; i < ndraft; i++) m->ds_pos_prop[i]++;
    for (int i = 0; i < n; i++) m->ds_pos_acc[i]++;
    return n;
}

/* Plain ChatML, transcribed from LFM2.5's chat_template.jinja. The template has no
 * thinking toggle: the model decides for itself, emitting <think>...</think> inside
 * the assistant turn. think=1 (the default) forces reasoning by pre-filling the
 * opening tag; --nothink only drops the prefill and hands the choice back to the
 * model -- unlike ling/maple it cannot actually suppress a thought block. */
static const char *thinking_prefix(int think) {
#ifdef MINICPM5
    return think ? "<think>\n" : "<think>\n\n</think>\n\n";
#else
    return think ? "<think>" : "";
#endif
}

static void chat_prompt(char *out, size_t cap, const char *sys,
                        const char *user, int think) {
    size_t n = 0;
    #define ADD(...) n += snprintf(out + n, n < cap ? cap - n : 0, __VA_ARGS__)
    ADD(MODEL_BOS);
    if (sys && *sys) ADD("<|im_start|>system\n%s<|im_end|>\n", sys);
    ADD("<|im_start|>user\n%s<|im_end|>\n", user ? user : "");
    ADD("<|im_start|>assistant\n");
    ADD("%s", thinking_prefix(think));
    #undef ADD
}

/* OpenAI-compatible local server */
typedef struct {
    M *model;
    Buf *buffers;
    LfmTok *tokenizer;
    pthread_mutex_t generation_mu;
    atomic_int cancel;
    int *cached_ids;
    int cached_len;
    int cached_cap;
    int eos, eot;
    const char *model_id;
} LfmServerContext;

typedef struct { char *data; size_t len, cap; } LfmString;

static int lfm_string_append(LfmString *s, const char *data, size_t len) {
    if (len > SIZE_MAX - s->len - 1) return 0;
    size_t need = s->len + len + 1;
    if (need > s->cap) {
        size_t cap = s->cap ? s->cap : 256;
        while (cap < need) {
            if (cap > SIZE_MAX / 2) return 0;
            cap *= 2;
        }
        char *p = realloc(s->data, cap);
        if (!p) return 0;
        s->data = p; s->cap = cap;
    }
    memcpy(s->data + s->len, data, len); s->len += len; s->data[s->len] = 0;
    return 1;
}

static int lfm_json_escape(LfmString *s, const char *text, size_t len) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)text[i];
        if (c == '"' || c == '\\') { char x[2] = {'\\', (char)c}; if (!lfm_string_append(s,x,2)) return 0; }
        else if (c == '\n') { if (!lfm_string_append(s,"\\n",2)) return 0; }
        else if (c == '\r') { if (!lfm_string_append(s,"\\r",2)) return 0; }
        else if (c == '\t') { if (!lfm_string_append(s,"\\t",2)) return 0; }
        else if (c < 0x20) { char x[6] = {'\\','u','0','0',hex[c>>4],hex[c&15]}; if (!lfm_string_append(s,x,6)) return 0; }
        else if (!lfm_string_append(s,(const char *)&text[i],1)) return 0;
    }
    return 1;
}

/* Unlike the CLI, the server never pre-fills <think>: this model decides for itself
 * whether to reason, so the opening tag is part of the completion rather than of the
 * prompt. Split on both tags -- what lies between them is the turn's reasoning_content,
 * everything else is content -- so that a client is not handed a raw <think> block as
 * prose. Until the first non-space byte has decided the question the stream is held,
 * and so is any tail that is still a proper prefix of a tag, since either can straddle
 * a decode boundary. */
#define LFM_THINK_OPEN  "<think>"
#define LFM_THINK_CLOSE "</think>"
enum { LFM_THINK_BEFORE, LFM_THINK_INSIDE, LFM_THINK_AFTER };
typedef struct { int state; char hold[sizeof LFM_THINK_CLOSE]; size_t nhold; } LfmThink;

static int lfm_think_feed(LfmThink *s, const char *piece, size_t len,
                          LfmString *reasoning, LfmString *content) {
    static const size_t open_len = sizeof LFM_THINK_OPEN - 1;
    static const size_t close_len = sizeof LFM_THINK_CLOSE - 1;
    if (s->state == LFM_THINK_AFTER) return lfm_string_append(content, piece, len);
    char buf[4096 + sizeof LFM_THINK_CLOSE];
    if (len > sizeof buf - s->nhold - 1) len = sizeof buf - s->nhold - 1;  /* cannot happen */
    memcpy(buf, s->hold, s->nhold);
    memcpy(buf + s->nhold, piece, len);
    size_t m = s->nhold + len;
    buf[m] = 0;
    s->nhold = 0;
    if (s->state == LFM_THINK_BEFORE) {
        /* Leading whitespace belongs to neither field and is dropped: it is the template's
         * own separator, and keeping it would put a stray newline in front of every answer. */
        size_t i = 0;
        while (i < m && (buf[i]==' '||buf[i]=='\n'||buf[i]=='\r'||buf[i]=='\t')) i++;
        size_t rest = m - i;
        if (rest >= open_len && !memcmp(buf + i, LFM_THINK_OPEN, open_len)) {
            s->state = LFM_THINK_INSIDE;
            memmove(buf, buf + i + open_len, m = rest - open_len);
        } else if (rest && memcmp(buf + i, LFM_THINK_OPEN, rest)) {
            s->state = LFM_THINK_AFTER;                  /* cannot become an opening tag */
            memmove(buf, buf + i, m = rest);
        } else {                                          /* still undecided: hold it all */
            memcpy(s->hold, buf + i, rest); s->nhold = rest;
            return 1;
        }
    }
    if (s->state == LFM_THINK_AFTER) return lfm_string_append(content, buf, m);
    char *cut = memmem(buf, m, LFM_THINK_CLOSE, close_len);
    if (cut) {
        s->state = LFM_THINK_AFTER;
        return lfm_string_append(reasoning, buf, (size_t)(cut - buf)) &&
               lfm_string_append(content, cut + close_len, m - (size_t)(cut - buf) - close_len);
    }
    size_t h = m < close_len - 1 ? m : close_len - 1;      /* longest held-back tag prefix */
    while (h > 0 && memcmp(buf + m - h, LFM_THINK_CLOSE, h) != 0) h--;
    memcpy(s->hold, buf + m - h, h); s->nhold = h;
    return lfm_string_append(reasoning, buf, m - h);
}

/* End of generation: whatever is still held back was never a tag. */
static int lfm_think_flush(LfmThink *s, LfmString *reasoning, LfmString *content) {
    size_t h = s->nhold; s->nhold = 0;
    return lfm_string_append(s->state == LFM_THINK_INSIDE ? reasoning : content, s->hold, h);
}

static jval *lfm_json_field(jval *object, const char *key, jtype type) {
    jval *v = json_get(object, key); return v && v->t == type ? v : NULL;
}

static int lfm_append_content(LfmString *dst, jval *msg) {
    jval *content = json_get(msg, "content");
    if (!content) return 1;
    if (content->t == J_STR) return lfm_string_append(dst, content->str, strlen(content->str));
    if (content->t != J_ARR) return 1;
    for (int i = 0; i < content->len; i++) {
        jval *part = content->kids[i];
        if (part->t != J_OBJ) continue;
        jval *type = json_get(part, "type"), *text = json_get(part, "text");
        if (type && type->t == J_STR && strcmp(type->str, "text")) continue;
        if (!text || text->t != J_STR) continue;
        if (!lfm_string_append(dst, text->str, strlen(text->str))) return 0;
    }
    return 1;
}

/* Tool calling, transcribed from LFM2.5's own chat_template.jinja: tools are listed as
 * "List of tools: [...]" folded into the system turn (there is no dedicated <tools> XML
 * block like Ling/maple), and calls render as Python-call syntax --
 * <|tool_call_start|>[name(key='val', key2=42), ...]<|tool_call_end|> -- rather than JSON
 * or XML. Tool results have no special role wrapper: "tool" is rendered like any other
 * role, content verbatim. */
static int lfm_append_system(LfmString *prompt, jval *sys_msg, jval *tools) {
    LfmString sys = {0};
    int ok = sys_msg ? lfm_append_content(&sys, sys_msg) : 1;
    if (ok && tools && tools->len > 0) {
        if (sys.len) ok = lfm_string_append(&sys, "\n", 1);
        ok = ok && lfm_string_append(&sys, "List of tools: [", strlen("List of tools: ["));
        for (int i = 0; ok && i < tools->len; i++) {
            if (i) ok = lfm_string_append(&sys, ", ", 2);
            if (ok) { jbuf jb = {0}; ok = json_encode(&jb, tools->kids[i]) &&
                                          lfm_string_append(&sys, jb.data ? jb.data : "", jb.len); free(jb.data); }
        }
        ok = ok && lfm_string_append(&sys, "]", 1);
    }
    if (ok && sys.len) {
        ok = lfm_string_append(prompt, "<|im_start|>system\n", strlen("<|im_start|>system\n")) &&
             lfm_string_append(prompt, sys.data, sys.len) &&
             lfm_string_append(prompt, "<|im_end|>\n", strlen("<|im_end|>\n"));
    }
    free(sys.data);
    return ok;
}

static int lfm_append_arg_value(LfmString *prompt, jval *v) {
    if (!v || v->t == J_NULL) return lfm_string_append(prompt, "None", 4);
    switch (v->t) {
        case J_STR: return lfm_string_append(prompt,"'",1) &&
                            lfm_string_append(prompt,v->str,strlen(v->str)) &&
                            lfm_string_append(prompt,"'",1);
        case J_BOOL: return v->boolean ? lfm_string_append(prompt,"True",4) : lfm_string_append(prompt,"False",5);
        case J_NUM: { char buf[64]; int n = snprintf(buf,sizeof buf,"%.17g",v->num);
                      return n > 0 && lfm_string_append(prompt,buf,(size_t)n); }
        default: { jbuf jb = {0}; int ok = json_encode(&jb,v) && lfm_string_append(prompt,jb.data?jb.data:"",jb.len);
                   free(jb.data); return ok; }
    }
}

static int lfm_append_tool_calls_block(LfmString *prompt, jval *tool_calls) {
    if (!lfm_string_append(prompt, "<|tool_call_start|>[", strlen("<|tool_call_start|>["))) return 0;
    for (int i = 0; i < tool_calls->len; i++) {
        if (i && !lfm_string_append(prompt, ", ", 2)) return 0;
        jval *tc = tool_calls->kids[i];
        jval *fn = json_get(tc, "function"); if (!fn) fn = tc;
        jval *name = json_get(fn, "name");
        const char *name_str = (name && name->t == J_STR) ? name->str : "";
        if (!lfm_string_append(prompt, name_str, strlen(name_str)) || !lfm_string_append(prompt, "(", 1)) return 0;
        jval *args_field = json_get(fn, "arguments");
        char *arena = NULL; jval *parsed = NULL, *args_obj = NULL;
        if (args_field && args_field->t == J_STR) { parsed = json_parse(args_field->str, &arena); if (parsed && parsed->t == J_OBJ) args_obj = parsed; }
        else if (args_field && args_field->t == J_OBJ) args_obj = args_field;
        int ok = 1;
        if (args_obj) {
            for (int k = 0; k < args_obj->len && ok; k++) {
                if (k) ok = lfm_string_append(prompt, ", ", 2);
                ok = ok && lfm_string_append(prompt, args_obj->keys[k], strlen(args_obj->keys[k])) &&
                     lfm_string_append(prompt, "=", 1) && lfm_append_arg_value(prompt, args_obj->kids[k]);
            }
        }
        if (parsed) { json_free(parsed); free(arena); }
        if (!ok || !lfm_string_append(prompt, ")", 1)) return 0;
    }
    return lfm_string_append(prompt, "]<|tool_call_end|>", strlen("]<|tool_call_end|>"));
}

/* Scans [s, end) for the next occurrence of `sep` at nesting depth 0, outside quotes --
 * used to split the Python-call-ish wire format without a real tokenizer. Tracks (), [],
 * {} nesting and both quote styles with backslash escaping. */
static const char *lfm_scan_top_level(const char *s, const char *end, char sep) {
    int depth = 0; char quote = 0;
    for (const char *p = s; p < end; p++) {
        char c = *p;
        if (quote) { if (c == '\\' && p+1 < end) p++; else if (c == quote) quote = 0; continue; }
        if (c == '\'' || c == '"') { quote = c; continue; }
        if (c=='('||c=='['||c=='{') depth++;
        else if (c==')'||c==']'||c=='}') depth--;
        else if (depth == 0 && c == sep) return p;
    }
    return end;
}

static int lfm_parse_arg_value(const char *v, size_t n, LfmString *out) {
    while (n && isspace((unsigned char)v[n-1])) n--;
    while (n && isspace((unsigned char)*v)) { v++; n--; }
    if (n >= 2 && (v[0] == '\'' || v[0] == '"') && v[n-1] == v[0]) {
        jbuf jb = {0}; int ok = json_encode_str(&jb, v+1, n-2) && lfm_string_append(out, jb.data, jb.len); free(jb.data); return ok;
    }
    if (n == 4 && !strncmp(v,"True",4)) return lfm_string_append(out,"true",4);
    if (n == 5 && !strncmp(v,"False",5)) return lfm_string_append(out,"false",5);
    if ((n == 4 && !strncmp(v,"None",4)) || (n == 4 && !strncmp(v,"null",4))) return lfm_string_append(out,"null",4);
    if (n && (v[0]=='{' || v[0]=='[')) return lfm_string_append(out, v, n);
    if (oai_is_number_literal(v, n)) return lfm_string_append(out, v, n);
    jbuf jb = {0}; int ok = json_encode_str(&jb, v, n) && lfm_string_append(out, jb.data, jb.len); free(jb.data); return ok;
}

/* Parses <|tool_call_start|>[name(k='v', k2=42), ...]<|tool_call_end|> out of the raw
 * completion text. Commas and '=' inside quotes/brackets are not split points, tracked
 * with lfm_scan_top_level rather than a real Python-expression parser.
 * The closing tag is treated as optional: the model drops it often enough that
 * insisting on it would leak the raw markup into content instead of reporting the call.
 * A block therefore ends at <|tool_call_end|> if it is there, otherwise at the next
 * <|tool_call_start|> or at the end of the text. */
static int lfm_extract_tool_calls(const char *text, OaiToolCalls *calls, LfmString *leading) {
    const char *open_tag = "<|tool_call_start|>", *close_tag = "<|tool_call_end|>";
    size_t open_len = strlen(open_tag), close_len = strlen(close_tag);
    const char *first = strstr(text, open_tag);
    size_t lead_len = first ? (size_t)(first - text) : strlen(text);
    if (lead_len && !lfm_string_append(leading, text, lead_len)) return 0;
    while (first) {
        const char *body_start = first + open_len;
        const char *body_end = strstr(body_start, close_tag);
        const char *next_open = strstr(body_start, open_tag);
        const char *resume;
        if (!body_end || (next_open && next_open < body_end)) {
            body_end = next_open ? next_open : body_start + strlen(body_start);
            resume = next_open;                       /* already an open tag; do not rescan */
        } else
            resume = strstr(body_end + close_len, open_tag);
        const char *s = body_start, *e = body_end;
        while (s < e && isspace((unsigned char)*s)) s++;
        while (e > s && isspace((unsigned char)e[-1])) e--;
        if (s < e && *s == '[') s++;
        if (e > s && e[-1] == ']') e--;
        const char *p = s;
        int ok = 1;
        while (ok && p < e) {
            while (p < e && isspace((unsigned char)*p)) p++;
            if (p >= e) break;
            const char *sep = lfm_scan_top_level(p, e, ',');
            const char *call_end = sep;
            while (call_end > p && isspace((unsigned char)call_end[-1])) call_end--;
            if (call_end > p) {
                const char *op = memchr(p, '(', (size_t)(call_end - p));
                if (op) {
                    const char *name_end = op;
                    while (name_end > p && isspace((unsigned char)name_end[-1])) name_end--;
                    const char *args_start = op + 1;
                    const char *args_end = call_end;
                    if (args_end > args_start && args_end[-1] == ')') args_end--;
                    LfmString args = {0};
                    ok = lfm_string_append(&args, "{", 1);
                    const char *q = args_start; int first_kv = 1;
                    while (ok && q < args_end) {
                        while (q < args_end && isspace((unsigned char)*q)) q++;
                        if (q >= args_end) break;
                        const char *ksep = lfm_scan_top_level(q, args_end, ',');
                        const char *kv_end = ksep;
                        while (kv_end > q && isspace((unsigned char)kv_end[-1])) kv_end--;
                        const char *eq = lfm_scan_top_level(q, kv_end, '=');
                        if (eq < kv_end) {
                            const char *key_end = eq;
                            while (key_end > q && isspace((unsigned char)key_end[-1])) key_end--;
                            const char *val_start = eq + 1;
                            if (!first_kv) ok = ok && lfm_string_append(&args, ",", 1);
                            first_kv = 0;
                            if (ok) { jbuf kb = {0}; ok = json_encode_str(&kb, q, (size_t)(key_end - q)) &&
                                                          lfm_string_append(&args, kb.data, kb.len); free(kb.data); }
                            ok = ok && lfm_string_append(&args, ":", 1);
                            ok = ok && lfm_parse_arg_value(val_start, (size_t)(kv_end - val_start), &args);
                        }
                        q = (ksep < args_end) ? ksep + 1 : args_end;
                    }
                    ok = ok && lfm_string_append(&args, "}", 1);
                    /* A nameless block is a truncation, not a call: report nothing
                     * rather than a call the client cannot dispatch. */
                    if (ok && name_end > p) ok = oai_tool_calls_push(calls, p, (size_t)(name_end - p), args.data, args.len);
                    free(args.data);
                }
            }
            p = (sep < e) ? sep + 1 : e;
        }
        if (!ok) return 0;
        first = resume;
    }
    return 1;
}

static int lfm_build_chat_prompt(jval *messages, LfmString *prompt, jval *tools) {
    if (!messages || messages->t != J_ARR) return 0;
    #define PUT(s) do { const char *_s = (s); \
                        if (!lfm_string_append(prompt, _s, strlen(_s))) return 0; } while (0)
    PUT(MODEL_BOS);
    jval *first_role = messages->len > 0 ? lfm_json_field(messages->kids[0], "role", J_STR) : NULL;
    int first_is_system = first_role && !strcmp(first_role->str, "system") && oai_msg_has_text(messages->kids[0]);
    if (!lfm_append_system(prompt, first_is_system ? messages->kids[0] : NULL, tools)) return 0;
    for (int i = first_is_system ? 1 : 0; i < messages->len; i++) {
        jval *message = messages->kids[i];
        jval *role = lfm_json_field(message, "role", J_STR);
        if (!role) continue;
        jval *tool_calls = lfm_json_field(message, "tool_calls", J_ARR);
        int has_calls = tool_calls && tool_calls->len > 0 && !strcmp(role->str, "assistant");
        if (!oai_msg_has_text(message) && !has_calls) continue;
        if (strcmp(role->str, "system") && strcmp(role->str, "user") &&
            strcmp(role->str, "assistant") && strcmp(role->str, "tool")) continue;
        PUT("<|im_start|>");
        PUT(role->str);
        PUT("\n");
#ifdef MINICPM5
        if (!strcmp(role->str, "assistant")) {
            jval *reason = lfm_json_field(message, "reasoning_content", J_STR);
            jval *text = lfm_json_field(message, "content", J_STR);
            if (reason && reason->str[0]) { PUT("<think>\n"); PUT(reason->str); PUT("\n</think>\n\n"); }
            else if (!text || (!strstr(text->str, "<think>") && !strstr(text->str, "</think>")))
                PUT("<think>\n\n</think>\n\n");
        }
#endif
        if (!lfm_append_content(prompt, message)) return 0;
        if (has_calls && !lfm_append_tool_calls_block(prompt, tool_calls)) return 0;
        PUT("<|im_end|>\n");
    }
    PUT("<|im_start|>assistant\n");
    #undef PUT
    return 1;
}

static int lfm_send_chunk(int fd, const char *id, const char *field, const char *text, size_t len) {
    LfmString out = {0};
    const char *prefix = "data: {\"id\":\"";
    const char *middle = "\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"";
    const char *suffix = "\":\"";
    const char *end = "\"},\"finish_reason\":null}]}\n\n";
    int ok = lfm_string_append(&out,prefix,strlen(prefix)) && lfm_json_escape(&out,id,strlen(id)) &&
        lfm_string_append(&out,middle,strlen(middle)) && lfm_string_append(&out,field,strlen(field)) &&
        lfm_string_append(&out,suffix,strlen(suffix)) && lfm_json_escape(&out,text,len) &&
        lfm_string_append(&out,end,strlen(end));
    if (ok) ok = samosa_send_all(fd, out.data, out.len);
    free(out.data); return ok;
}

static int lfm_send_done(int fd, const char *id, int prompt_tokens, int completion_tokens,
                         const char *reason) {
    char event[512];
    int n = snprintf(event, sizeof event,
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
        "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
        "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n\n"
        "data: [DONE]\n\n", id, reason, prompt_tokens, completion_tokens,
        prompt_tokens + completion_tokens);
    return n > 0 && (size_t)n < sizeof event && samosa_send_all(fd, event, (size_t)n);
}

static int lfm_send_tool_call_chunk(int fd, const char *id, OaiToolCalls *calls) {
    LfmString out = {0};
    const char *prefix = "data: {\"id\":\"";
    const char *middle = "\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[";
    const char *tail = "]},\"finish_reason\":null}]}\n\n";
    int ok = lfm_string_append(&out,prefix,strlen(prefix)) && lfm_json_escape(&out,id,strlen(id)) &&
             lfm_string_append(&out,middle,strlen(middle));
    for (int i = 0; i < calls->len && ok; i++) {
        char callid[80]; snprintf(callid,sizeof callid,"%s-call-%d",id,i);
        char head[192];
        int n = snprintf(head,sizeof head,
            "%s{\"index\":%d,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"",
            i ? "," : "", i, callid);
        ok = n > 0 && (size_t)n < sizeof head && lfm_string_append(&out,head,(size_t)n);
        ok = ok && lfm_json_escape(&out, calls->items[i].name, strlen(calls->items[i].name));
        const char *between = "\",\"arguments\":\"";
        ok = ok && lfm_string_append(&out, between, strlen(between));
        ok = ok && lfm_json_escape(&out, calls->items[i].arguments, strlen(calls->items[i].arguments));
        const char *close = "\"}}";
        ok = ok && lfm_string_append(&out, close, strlen(close));
    }
    ok = ok && lfm_string_append(&out, tail, strlen(tail));
    if (ok) ok = samosa_send_all(fd, out.data, out.len);
    free(out.data);
    return ok;
}

static int lfm_serve_chat(LfmServerContext *ctx, int fd, jval *root) {
    jval *messages = lfm_json_field(root, "messages", J_ARR);
    int has_user = 0;
    if (!messages) return samosa_http_json_error(fd,400,"invalid_messages","messages must be an array.");
    for (int i = 0; i < messages->len; i++) {
        jval *msg = messages->kids[i];
        jval *role = lfm_json_field(msg,"role",J_STR);
        if (role && !strcmp(role->str,"user") && oai_msg_has_text(msg)) has_user = 1;
    }
    if (!has_user) return samosa_http_json_error(fd,400,"invalid_messages","A text user message is required.");
    jval *tools = lfm_json_field(root, "tools", J_ARR);
    int tools_present = tools && tools->len > 0;

    int stream = 0, max_tokens = 2048, topk = 80, seed = 0;
    float temperature = 0.2f, topp = 1.0f, penalty = 1.05f;   /* LFM2.5 generation defaults */
    float minp = 0;
#ifdef MINICPM5
    int think = server_think, creative = server_creative;
    float presence;
    jval *mode = json_get(root,"enable_thinking"), *style = json_get(root,"creative");
    if ((mode && mode->t != J_BOOL) || (style && style->t != J_BOOL))
        return samosa_http_json_error(fd,400,"invalid_mode","enable_thinking and creative must be boolean.");
    if (mode) think = mode->boolean;
    if (style) creative = style->boolean;
    minicpm_preset(think, creative, &temperature, &topp, &topk, &penalty, &presence);
    for (int i = 0; i < messages->len; i++) {
        jval *msg = messages->kids[i], *role = lfm_json_field(msg, "role", J_STR);
        if (tools_present || lfm_json_field(msg, "tool_calls", J_ARR) || (role && !strcmp(role->str, "tool")))
            return samosa_http_json_error(fd,400,"unsupported_tools","MiniCPM5 tool calls are not supported.");
    }
    jval *pp = json_get(root,"presence_penalty"), *mp = json_get(root,"min_p");
    if (pp && (pp->t != J_NUM || pp->num < -2 || pp->num > 2))
        return samosa_http_json_error(fd,400,"invalid_presence_penalty","presence_penalty must be in -2..2.");
    if (mp && (mp->t != J_NUM || mp->num < 0 || mp->num > 1))
        return samosa_http_json_error(fd,400,"invalid_min_p","min_p must be in 0..1.");
    if (pp) presence = pp->num;
    if (mp) minp = mp->num;
#endif
    jval *v = json_get(root,"stream"); if (v && v->t == J_BOOL) stream = v->boolean;
    v = json_get(root,"max_tokens"); if (!v) v = json_get(root,"max_completion_tokens");
    if (v) {
        /* Upper bound is generous and unrelated to this model's context: clients
         * routinely pass a large budget expecting the server to clamp it, rather than
         * sizing it to whatever context the server happens to be running with. It is
         * clamped to what actually fits once the prompt length (np) is known below. */
        if (v->t != J_NUM || v->num < 1 || v->num > 1000000 || floor(v->num) != v->num)
            return samosa_http_json_error(fd,400,"invalid_max_tokens","max_tokens must be a positive integer.");
        max_tokens = (int)v->num;
    }
    v = json_get(root,"temperature");
    if (v) {
        if (v->t != J_NUM || v->num < 0 || v->num > 2)
            return samosa_http_json_error(fd,400,"invalid_temperature","temperature must be in 0..2.");
        temperature = (float)v->num;
    }
    v = json_get(root,"top_p");
    if (v) {
        if (v->t != J_NUM || v->num <= 0 || v->num > 1)
            return samosa_http_json_error(fd,400,"invalid_top_p","top_p must be in (0,1].");
        topp = (float)v->num;
    }
    v = json_get(root,"top_k");
    if (v) {
#ifdef MINICPM5
        const int min_k = 0;
#else
        const int min_k = 1;
#endif
        if (v->t != J_NUM || v->num < min_k || v->num > 256 || floor(v->num) != v->num)
            return samosa_http_json_error(fd,400,"invalid_top_k","top_k is outside the supported integer range.");
        topk = (int)v->num;
    }
    v = json_get(root,"repetition_penalty");
    if (v) {
        if (v->t != J_NUM || v->num < 0.5 || v->num > 2)
            return samosa_http_json_error(fd,400,"invalid_repetition_penalty","repetition_penalty must be in 0.5..2.");
        penalty = (float)v->num;
    }
    v = json_get(root,"seed");
    if (v) {
        if (v->t != J_NUM || v->num < 0 || floor(v->num) != v->num || v->num > UINT32_MAX)
            return samosa_http_json_error(fd,400,"invalid_seed","seed must be a non-negative integer.");
        seed = (int)v->num;
    }

    M *m = ctx->model; Cfg *c = &m->c;
    LfmString prompt = {0};
    if (!lfm_build_chat_prompt(messages, &prompt, tools)
#ifdef MINICPM5
        || !lfm_string_append(&prompt, thinking_prefix(think), strlen(thinking_prefix(think)))
#endif
    ) {
        free(prompt.data);
        return samosa_http_json_error(fd,400,"invalid_prompt","Unable to construct the chat prompt.");
    }
    int *ids = malloc((size_t)c->ctx * sizeof *ids);
    float *logits = malloc((size_t)c->vocab * sizeof *logits);
    PI *pbuf = malloc((size_t)c->vocab * sizeof *pbuf);
    unsigned char *seen = malloc((size_t)c->vocab);
    if (!ids || !logits || !pbuf || !seen) { free(prompt.data); free(ids); free(logits); free(pbuf); free(seen); return samosa_http_json_error(fd,500,"out_of_memory","Unable to allocate generation buffers."); }
    LfmTok *tok = ctx->tokenizer;
    int np = lfmtok_encode(tok, prompt.data, ids, c->ctx);
    free(prompt.data);
    if (np <= 0) { free(ids); free(logits); free(pbuf); free(seen); return samosa_http_json_error(fd,400,"invalid_prompt","The prompt produced no tokens."); }
    /* The window is whatever --ctx sized the KV for at startup (advertised as
     * context_length on /v1/models); report both figures, not just "context limit". */
    if (np >= c->ctx) {
        char msg[256];
        snprintf(msg, sizeof msg, "The prompt is %d tokens and the context window is "
                 "%d; it leaves no room for a completion.", np, c->ctx);
        free(ids); free(logits); free(pbuf); free(seen);
        return samosa_http_json_error(fd, 400, "context_limit", msg);
    }
    if (max_tokens > c->ctx - np) max_tokens = c->ctx - np;   /* clamp, do not fail */

    /* The response opens before the lock and the prefill, not after: both can take
     * minutes on a long prompt, and a client that has seen no bytes at all since it sent
     * the request times out waiting. Everything that could still fail with a 4xx has been
     * checked by this point. */
    char id[64]; snprintf(id,sizeof id,MODEL_ID "-%llu",(unsigned long long)time(NULL));
    SamosaKeepalive keepalive = {0};
    if (stream) {
        if (!samosa_http_stream_headers(fd)) { free(ids); free(logits); free(pbuf); free(seen); return 1; }
        samosa_keepalive_start(&keepalive, fd);
    }
    pthread_mutex_lock(&ctx->generation_mu);
    atomic_store(&ctx->cancel, 0);
    /* Prefix reuse is restricted here. The conv recurrence only moves forwards, so
     * the cached state is reusable only when this prompt strictly extends what was
     * absorbed. A diverging prefix -- or even an identical prompt, which would need
     * position np-1 replayed -- is reprocessed from scratch. */
    int common = 0;
    while (common < ctx->cached_len && common < np && ctx->cached_ids[common] == ids[common]) common++;
    /* Timed over the tokens actually pushed through the model, so a prompt served mostly
     * from the cached prefix does not report an inflated prefill rate. */
    GpuCounts gpu_start = gpu_counts();
    MoeCounts cache_start = {m->hit, m->miss};
    int prefilled = np; double t_prefill = samosa_now();
    if (common > 0 && common == ctx->cached_len && common == m->conv_pos && common < np) {
        prefilled = np - common;
        forward(m, ids + common, np - common, common, logits, 1, ctx->buffers);
    }
    else
        forward(m, ids, np, 0, logits, 1, ctx->buffers);
    GpuCounts gpu_split = gpu_counts();
    MoeCounts cache_split = {m->hit, m->miss};
    t_prefill = samosa_now() - t_prefill;
    samosa_keepalive_stop(&keepalive);
    double t_decode = samosa_now();

    size_t sent = 0; int saw_tool_tag = 0;   /* tools_present streaming, see below */
    LfmString answer = {0}, reasoning = {0};
    LfmThink split = { .state = LFM_THINK_BEFORE };
#ifdef MINICPM5
    split.state = think ? LFM_THINK_INSIDE : LFM_THINK_AFTER;
#endif
    uint64_t rng = seed ? (uint64_t)seed : 0x853c49e6748fea9bULL;
    int generated = 0; const char *reason = "length";
    while (generated < max_tokens && !atomic_load(&ctx->cancel)) {
        repetition_penalty(logits, c->vocab, ids, np + generated, penalty, seen);
#ifdef MINICPM5
        apply_presence(logits, ids + np, generated, c->vocab, presence, seen);
#endif
        int token = sample(logits, c->vocab, temperature, topp, topk, minp, pbuf, &rng);
        if (token == ctx->eos || token == ctx->eot) { reason = "stop"; break; }
        char piece[4096]; int n = lfmtok_decode(tok, &token, 1, piece, sizeof piece - 1);
        if (n <= 0) { reason = "stop"; break; }
        size_t was_r = reasoning.len, was_c = answer.len;
        if (!lfm_think_feed(&split, piece, (size_t)n, &reasoning, &answer)) { atomic_store(&ctx->cancel,1); break; }
        if (stream) {
            if (reasoning.len > was_r && !lfm_send_chunk(fd,id,"reasoning_content",reasoning.data+was_r,reasoning.len-was_r))
                { atomic_store(&ctx->cancel,1); break; }
            /* With tools in play the answer still streams, but only up to the point where a
             * <|tool_call_start|> tag might be starting: those bytes belong to the tool_calls
             * delta, and leaking the raw wire syntax into the client's rendered content is
             * exactly what the hold-back avoids. Once a tag has appeared, content stops. */
            size_t upto = answer.len;
            if (tools_present)
                upto = saw_tool_tag ? sent
                     : oai_streamable_len(answer.data, answer.len, "<|tool_call_start|>", &saw_tool_tag);
            size_t from = tools_present ? sent : was_c;
            if (upto > from && !lfm_send_chunk(fd,id,"content",answer.data+from,upto-from))
                { atomic_store(&ctx->cancel,1); break; }
            if (upto > sent) sent = upto;
        }
        ids[np + generated++] = token;
        if (generated < max_tokens) forward(m, &token, 1, np + generated - 1, logits, 1, ctx->buffers);
    }
    {   /* a held-back tag prefix at the end of the stream was never a tag */
        size_t was_r = reasoning.len, was_c = answer.len;
        lfm_think_flush(&split, &reasoning, &answer);
        if (stream) {
            if (reasoning.len > was_r) lfm_send_chunk(fd,id,"reasoning_content",reasoning.data+was_r,reasoning.len-was_r);
            if (!tools_present && answer.len > was_c) lfm_send_chunk(fd,id,"content",answer.data+was_c,answer.len-was_c);
        }
    }
    t_decode = samosa_now() - t_decode;
    if (atomic_load(&ctx->cancel)) reason = "cancelled";
    OaiToolCalls calls = {0};
    LfmString leading = {0};
    if (tools_present && !lfm_extract_tool_calls(answer.data ? answer.data : "", &calls, &leading)) {
        oai_tool_calls_free(&calls);
        free(leading.data); leading.data = NULL; leading.len = leading.cap = 0;
    }
    /* True whenever a tool call was attempted, parsed or not; in both branches it selects
     * `leading` (the text before the first tag) over the raw answer as the content. */
    int had_tag = tools_present && answer.data && strstr(answer.data, "<|tool_call_start|>") != NULL;
    saw_tool_tag = saw_tool_tag || had_tag;
    const char *final_reason = calls.len ? "tool_calls" : reason;
    if (stream) {
        /* Whatever the hold-back kept back: the tail of the spoken text before the first
         * tool call, or -- when the tag never materialised -- the tail of the answer. */
        if (calls.len) {
            if (leading.len > sent) lfm_send_chunk(fd,id,"content",leading.data+sent,leading.len-sent);
            lfm_send_tool_call_chunk(fd,id,&calls);
        } else if (saw_tool_tag) {
            /* A tag opened but nothing parsed out of it. Release the text up to the tag
             * and drop the rest: raw tool-call markup rendered as prose is worse than a
             * short answer, and it is what a client would otherwise try to read. */
            if (leading.len > sent) lfm_send_chunk(fd,id,"content",leading.data+sent,leading.len-sent);
        } else if (tools_present && answer.len > sent) {
            lfm_send_chunk(fd,id,"content",answer.data+sent,answer.len-sent);
        }
        lfm_send_done(fd,id,np,generated,final_reason);
    } else {
        LfmString body={0}; char prefix[512], suffix[256];
        int n=snprintf(prefix,sizeof prefix,"{\"id\":\"%s\",\"object\":\"chat.completion\",\"model\":\"%s\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"reasoning_content\":\"",id,ctx->model_id);
        int ok=n>0&&lfm_string_append(&body,prefix,(size_t)n)&&lfm_json_escape(&body,reasoning.data?reasoning.data:"",reasoning.len);
        ok=ok&&lfm_string_append(&body,"\",\"content\":",strlen("\",\"content\":"));
        if (calls.len && !leading.len) ok=ok&&lfm_string_append(&body,"null",4);
        else {
            const char *ctext = had_tag ? (leading.data?leading.data:"") : (answer.data?answer.data:"");
            ok=ok&&lfm_string_append(&body,"\"",1);
            ok=ok&&lfm_json_escape(&body, ctext, had_tag ? leading.len : answer.len);
            ok=ok&&lfm_string_append(&body,"\"",1);
        }
        if (calls.len) {
            ok=ok&&lfm_string_append(&body,",\"tool_calls\":[",strlen(",\"tool_calls\":["));
            for (int i=0;i<calls.len && ok;i++) {
                char callid[80]; snprintf(callid,sizeof callid,"%s-call-%d",id,i);
                char head[192];
                int m2=snprintf(head,sizeof head,"%s{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"",i?",":"",callid);
                ok = m2>0 && (size_t)m2<sizeof head && lfm_string_append(&body,head,(size_t)m2);
                ok = ok && lfm_json_escape(&body, calls.items[i].name, strlen(calls.items[i].name));
                ok = ok && lfm_string_append(&body,"\",\"arguments\":\"",strlen("\",\"arguments\":\""));
                ok = ok && lfm_json_escape(&body, calls.items[i].arguments, strlen(calls.items[i].arguments));
                ok = ok && lfm_string_append(&body,"\"}}",3);
            }
            ok = ok && lfm_string_append(&body,"]",1);
        }
        n=snprintf(suffix,sizeof suffix,"},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",final_reason,np,generated,np+generated);
        ok=ok&&n>0&&lfm_string_append(&body,suffix,(size_t)n)&&samosa_http_headers(fd,200,"application/json",body.len,NULL)&&samosa_send_all(fd,body.data,body.len);
        free(body.data); (void)ok;
    }
    gpu_report(gpu_start, gpu_split, generated, g_use_gpu);
    moe_log_cache(stderr, cache_start, cache_split, (MoeCounts){m->hit, m->miss});
    samosa_log_generation(prefilled, t_prefill, generated, t_decode);
    oai_tool_calls_free(&calls); free(leading.data);
    int final_len = np + generated;
    if (final_len > ctx->cached_cap) {
        int cap = ctx->cached_cap ? ctx->cached_cap : 256;
        while (cap < final_len) cap *= 2;
        int *cached = realloc(ctx->cached_ids, (size_t)cap * sizeof *cached);
        if (cached) { ctx->cached_ids = cached; ctx->cached_cap = cap; }
    }
    if (ctx->cached_ids && final_len <= ctx->cached_cap) {
        memcpy(ctx->cached_ids, ids, (size_t)final_len * sizeof *ids);
        ctx->cached_len = final_len;
    }
    free(answer.data); free(reasoning.data); pthread_mutex_unlock(&ctx->generation_mu); free(ids); free(logits); free(pbuf); free(seen); return 0;
}

static int lfm_serve_handler(SamosaHttpServer *server, int fd, const SamosaHttpRequest *request, void *opaque) {
    LfmServerContext *ctx = opaque;
    if (!strcmp(request->method,"GET") && !strcmp(request->path,"/healthz"))
        return samosa_http_response(fd,200,"application/json","{\"status\":\"ok\"}",NULL);
    if (!strcmp(request->method,"GET") && !strcmp(request->path,"/v1/models")) {
        char body[512]; snprintf(body,sizeof body,
            "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
            "\"owned_by\":\"local\",\"context_length\":%d,\"max_model_len\":%d}]}",
            ctx->model_id, ctx->model->c.ctx, ctx->model->c.ctx);
        return samosa_http_response(fd,200,"application/json",body,NULL);
    }
    { int ok;
      if (samosa_http_common_routes(server, fd, request, ctx->model_id, ctx->model->c.ctx, &ok)) return ok; }
    if (!strcmp(request->method,"POST") && !strcmp(request->path,"/v1/cancel")) {
        atomic_store(&ctx->cancel,1); return samosa_http_response(fd,200,"application/json","{\"cancelled\":true}",NULL);
    }
    if (!strcmp(request->method,"POST") && !strcmp(request->path,"/v1/chat/completions")) {
        char *arena=NULL; jval *root=json_parse(request->body,&arena);
        if (!root || root->t != J_OBJ) { json_free(root); free(arena); return samosa_http_json_error(fd,400,"invalid_json","A JSON object is required."); }
        int result=lfm_serve_chat(ctx,fd,root); json_free(root); free(arena); return result;
    }
    if (!strcmp(request->method,"POST") && !strcmp(request->path,"/v1/shutdown")) {
        atomic_store(&ctx->cancel,1); samosa_http_response(fd,200,"application/json","{\"shutting_down\":true}",NULL); samosa_http_server_stop(server); return 1;
    }
    return samosa_http_json_error(fd,404,"not_found","Endpoint not found.");
}

static int run_lfm_server(M *m, Buf *buffers, LfmTok *tokenizer, const char *model_id, int port) {
    LfmServerContext ctx={.model=m,.buffers=buffers,.tokenizer=tokenizer,.model_id=model_id};
    ctx.eos = lfmtok_id(tokenizer, "<|im_end|>");
    ctx.eot = lfmtok_id(tokenizer, MODEL_EOS);
    pthread_mutex_init(&ctx.generation_mu,NULL); atomic_init(&ctx.cancel,0);
    SamosaHttpServer server;
    if (!samosa_http_server_init(&server,port,lfm_serve_handler,&ctx)) { fprintf(stderr,"server: cannot bind port %d: %s\n",port,strerror(errno)); pthread_mutex_destroy(&ctx.generation_mu); return 1; }
    fprintf(stderr,"OpenAI endpoint ready at http://127.0.0.1:%d\n",server.port); fflush(stderr);
    int ok=samosa_http_server_run(&server); samosa_http_server_destroy(&server);
    free(ctx.cached_ids); pthread_mutex_destroy(&ctx.generation_mu); return ok?0:1;
}

/* main */
/* Numerically diff the Metal kernels against the CPU reference on random data, in
 * both formats. The Metal path cannot be tested where it was written -- it is the
 * user's machine that decides whether it is right. Shapes cover the real ones. */
static int check_gpu(void) {
    if (!gpu_ready()) {
        printf("no Metal device (or built without COLI_METAL) -- nothing to check\n");
        return 0;
    }
    if (!gpu_check_bounds()) return 1;
    printf("metal device: %s\n\n", gpu_name());
    struct { int fmt, O, I; const char *what; } shp[] = {
        {FMT_Q80, 2048, 2048, "q_proj (q8_0)"},
        {FMT_Q80,  512, 2048, "k/v_proj (q8_0)"},
        {FMT_Q80, 6144, 2048, "conv in_proj (q8_0)"},
        {FMT_Q80, 8192, 2048, "dense mlp gate/up (q8_0)"},
        {FMT_Q80, 2048, 8192, "dense mlp down (q8_0)"},
        {FMT_Q40, 1792, 2048, "expert gate/up (q4_0)"},
        {FMT_Q40, 2048, 1792, "expert down (q4_0)"},
        {FMT_Q80, 1792, 2048, "edge expert gate/up (q8_0)"},
    };
    int fail = 0;
    for (unsigned t = 0; t < sizeof shp / sizeof *shp; t++) {
        int fmt = shp[t].fmt, O = shp[t].O, I = shp[t].I;
        size_t rb = (size_t)fmt_row_bytes(fmt, I), wb = (size_t)O * rb;
        size_t cap;
        uint8_t *W = gpu_weight_alloc(wb, &cap, 1, xmalloc);
        float *x = xmalloc(sizeof(float) * I);
        float *yg = xmalloc(sizeof(float) * O), *yc = xmalloc(sizeof(float) * O);

        uint64_t r = 0x243f6a8885a308d3ULL ^ t;
        for (size_t i = 0; i < wb; i++) {
            r = r * 6364136223846793005ULL + 1442695040888963407ULL;
            W[i] = (uint8_t)(r >> 40);
        }
        /* Random payloads, but finite fp16 scales in every block. */
        for (size_t i = 1; i < wb; i += fmt == FMT_Q40 ? 18 : 34) W[i] = 0x30 | (W[i] & 3);
        for (int i = 0; i < I; i++) {
            r = r * 6364136223846793005ULL + 1442695040888963407ULL;
            x[i] = (float)((int64_t)(r >> 40) - 8388608) / 8388608.0f;
        }
        if (!gpu_map(W, wb, cap)) { printf("  %-22s gpu_map FAILED\n", shp[t].what); fail = 1; goto next; }
        if (!gpu_matmul(fmt, yg, W, x, O, I, 1)) {
            printf("  %-22s gpu_matmul DECLINED\n", shp[t].what); fail = 1; goto next;
        }
        for (int o = 0; o < O; o++) yc[o] = wdot_f32(fmt, W + (size_t)o * rb, x, I);

        double worst = 0, mag = 0;
        for (int o = 0; o < O; o++) {
            double d = fabs(yg[o] - yc[o]);
            if (!isfinite(d)) { worst = INFINITY; break; }
            if (d > worst) worst = d;
            if (fabs(yc[o]) > mag) mag = fabs(yc[o]);
        }
        double rel = worst / (mag + 1e-9);
        printf("  %-22s [%5d x %5d]  max rel err %.3e  %s\n",
               shp[t].what, O, I, rel, rel < 1e-4 ? "ok" : "MISMATCH");
        if (rel >= 1e-4) fail = 1;
    next:
        gpu_unmap(W); free(W); free(x); free(yg); free(yc);
    }
    printf("\n%s\n", fail ? "GPU CHECK FAILED -- do not pass --metal" : "GPU CHECK PASSED");
    return fail;
}

static void usage(const char *prog, FILE *out) {
    fprintf(out,
        "usage: %s <dir> [flags...] [prompt]\n"
        "         [--chat] [--system S] [--nothink] [--raw] [--max_tokens N]\n"
#ifdef MINICPM5
        "         [--creative] [--temp F] [--topp F] [--topk N] [--minp F]\n"
        "         [--presence-penalty F] [--penalty F]  override mode defaults\n"
#else
        "         [--temp F] [--topp F] [--topk N]   (default 0.2 / 1.0 / 80)\n"
        "         [--penalty F]           repetition penalty (default 1.05, 1 = off)\n"
#endif
        "         [--ctx N]               override context length\n"
        "         [--ram F]               RAM budget in GB for expert cache planning\n"
        "         [--pin N] [--io N] [--threads N] [--batch N] [--nobatch]\n"
        "         [--serve] [--port N]    OpenAI-compatible HTTP server (default 8484)\n"
        "         [--kv PRESET]           KVarN KV cache preset: off | kvarn_k4v2_g128 |\n"
        "                                 kvarn_k4v4_g128 | kvarn_k4v2_g64 | kvarn_k4v4_g64\n"
        "                                 (default kvarn_k4v2_g128)\n"
        "         [--metal]               enable Metal GPU offloading (off by default)\n"
#ifndef MINICPM5
        "         [--dspark]              DSpark speculative decoding\n"
        "         [--ndraft N]            draft tokens proposed per step\n"
        "         [--drefine N]           extra denoising passes over the draft block\n"
        "         [--dfreeze F]           freeze confidence threshold (default 0.9)\n"
        "         [--dconf F]             confidence cutoff to stop proposing (default 0)\n"
        "         [--no-markov]           draft without bigram head\n"
        "         [--flash]               approximate lm_head with clustered centroids\n"
        "         [--probes N]            FlashHead clusters probed per token\n"
        "         [--flash-check]         compare FlashHead with exact head\n"
#endif
        "         [--check]               diff forward pass against reference oracle\n"
        "         [--check-gpu]           diff Metal kernels against CPU\n"
        "         [--help]\n",
        prog);
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(argv[0], stderr); return 1; }
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { usage(argv[0], stdout); return 0; }

    /* <dir> is a positional, not argv[1]: flags may precede it. */
    const char *dir = NULL;
    const char *prompt = NULL, *sys = NULL;
    int think = 1, raw = 0, chat_mode = 0;
    /* KVarN is ON by default, at upstream's shipped preset, and a preset is all
     * there is: no per-parameter overrides, because the bit widths and the tile are
     * one calibrated recipe upstream measured together. --kv off gives f32 KV. */
    const KvarnPreset *kvp = kvarn_preset(KVARN_DEFAULT);
    int kv_set = 0;
    int check = 0, n_io = 8, max_tokens = 0, nobatch = 0, npin = 0, nthreads = 2;
    int batch = 128, ctx_override = 0, want_flash = 0, probes = 0, flash_check = 0;
    double ram_gb = 0;                   /* 0 = keep the container's own plan */
    int serve_mode = 0, serve_port = 8484;
    int want_metal = 0, chk_gpu = 0, use_dspark = 0, ndraft = 0;
    float temp = 0.2f, topp = 1.0f, penalty = 1.05f;   /* LFM2.5 generation defaults */
    int topk = 80;
    float minp = 0;
#ifdef MINICPM5
    int creative = 0;
    float presence = NAN;
    temp = topp = penalty = NAN; topk = -1;
#endif
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--serve")) serve_mode = 1;
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--check")) check = 1;
        else if (!strcmp(argv[i], "--flash")) want_flash = 1;
        else if (!strcmp(argv[i], "--flash-check")) { flash_check = 1; want_flash = 1; }
        else if (!strcmp(argv[i], "--probes") && i + 1 < argc) probes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dspark")) use_dspark = 1;
        else if (!strcmp(argv[i], "--ndraft") && i + 1 < argc) ndraft = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--drefine") && i + 1 < argc) g_ds_refine = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dfreeze") && i + 1 < argc) g_ds_freeze = atof(argv[++i]);
        else if (!strcmp(argv[i], "--dconf") && i + 1 < argc) g_ds_conf = atof(argv[++i]);
        else if (!strcmp(argv[i], "--no-markov")) g_ds_markov = 0;
        else if (!strcmp(argv[i], "--metal")) want_metal = 1;
        else if (!strcmp(argv[i], "--check-gpu")) chk_gpu = 1;
        else if (!strcmp(argv[i], "--nobatch")) nobatch = 1;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--io") && i + 1 < argc) n_io = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx_override = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ram") && i + 1 < argc) ram_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--max_tokens") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = atof(argv[++i]);
        else if (!strcmp(argv[i], "--topp") && i + 1 < argc) topp = atof(argv[++i]);
#ifdef MINICPM5
        else if (!strcmp(argv[i], "--creative")) creative = 1;
        else if (!strcmp(argv[i], "--presence-penalty") && i+1 < argc) presence = atof(argv[++i]);
        else if (!strcmp(argv[i], "--minp") && i+1 < argc) minp = atof(argv[++i]);
#endif
        else if (!strcmp(argv[i], "--topk") && i + 1 < argc) topk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--penalty") && i + 1 < argc) penalty = atof(argv[++i]);
        else if (!strcmp(argv[i], "--pin") && i + 1 < argc) npin = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--system") && i + 1 < argc) sys = argv[++i];
        else if (!strcmp(argv[i], "--chat")) chat_mode = 1;
        else if (!strcmp(argv[i], "--think")) think = 1;      /* the default; accepted for symmetry */
        else if (!strcmp(argv[i], "--nothink")) think = 0;
        else if (!strcmp(argv[i], "--raw")) raw = 1;
        else if (!strcmp(argv[i], "--kv") && i + 1 < argc) {
            const char *v = argv[++i];
            kv_set = 1;
            if (!strcmp(v, "off")) kvp = NULL;
            else if (!(kvp = kvarn_preset(v))) {
                fprintf(stderr, "--kv: expected %s (got %s)\n", kvarn_preset_list(), v);
                return 1;
            }
        }
        /* end of flags: whatever follows is the prompt, even if it starts with '-' */
        else if (!strcmp(argv[i], "--")) { if (i + 1 < argc && !prompt) prompt = argv[++i]; }
        /* Any leading dash, not just a double one. A single-dash typo (-kv for
         * --kv) must not fall through to the positional branch: it would silently
         * become the prompt and change what the model generates. */
        else if (argv[i][0] == '-') {
            fprintf(stderr, "unknown flag: %s\n\n", argv[i]);
            usage(argv[0], stderr);
            return 1;
        }
        /* first non-flag positional is <dir>, the second is the prompt */
        else if (!dir) dir = argv[i];
        else if (!prompt) prompt = argv[i];
    }
#ifdef MINICPM5
    server_think = think; server_creative = creative;
    float dt, dp, dr, dpr; int dk;
    minicpm_preset(think, creative, &dt, &dp, &dk, &dr, &dpr);
    if (isnan(temp)) temp = dt;
    if (isnan(topp)) topp = dp;
    if (isnan(penalty)) penalty = dr;
    if (isnan(presence)) presence = dpr;
    if (topk == -1) topk = dk;
    if (minp < 0 || minp > 1 || presence < -2 || presence > 2 || temp < 0 ||
        topp <= 0 || topp > 1 || topk < 0) { fprintf(stderr,"invalid sampling parameter\n"); return 1; }
    if (use_dspark || want_flash) { fprintf(stderr,"MiniCPM5 does not support DSpark or FlashHead\n"); return 1; }
#endif
    if (!dir) { fprintf(stderr, "missing <dir>\n\n"); usage(argv[0], stderr); return 1; }
    /* --check diffs the forward pass against a stored oracle to ~1e-4, which is
     * tighter than any KV quantiser reproduces, so it defaults to f32 KV whatever
     * the engine default is. Pass --kv explicitly to measure the codec instead. */
    if (check && !kv_set) kvp = NULL;
    /* kb == 0 is how the rest of the engine spells "f32 KV". */
    int kb = kvp ? kvp->kbits : 0, vb = kvp ? kvp->vbits : 0;
    if (penalty < 0.5f || penalty > 2.0f) { fprintf(stderr, "--penalty must be in 0.5..2\n\n"); usage(argv[0], stderr); return 1; }
    if (chat_mode && check) { fprintf(stderr, "--chat cannot be used with --check\n\n"); usage(argv[0], stderr); return 1; }
    if (chat_mode && serve_mode) { fprintf(stderr, "--chat cannot be used with --serve\n\n"); usage(argv[0], stderr); return 1; }
    if (!serve_mode && !check && max_tokens == 0) max_tokens = 2048;
#ifdef _OPENMP
    if (nthreads > 0) omp_set_num_threads(nthreads);
#else
    (void)nthreads;
#endif

    if (want_metal || chk_gpu) g_use_gpu = gpu_init();
    if (chk_gpu) return check_gpu();
    if (want_metal && !g_use_gpu)
        fprintf(stderr, "metal: no device available; using CPU\n");

    /* Speculation is the one thing tiling charges for. A tile is sealed once its
     * youngest position is ring - tile + 1 behind the write head, and a sealed tile
     * is final, so a draft still unconfirmed by then would either be baked in or
     * drop the whole tile. Widen the ring by a tile rather than making the user
     * discover this: without --dspark it stays at KVARN_RWIN. */
    int kv_tile = kvp ? kvp->group : 128;
    int rwin = KVARN_RWIN;
    if (kvp && use_dspark) {
        int need = kv_tile + DS_MAXBLOCK + 2;
        if (rwin < need) rwin = need;
    }

    M m; memset(&m, 0, sizeof m);
    double t0 = now();
    init(&m, dir, n_io, ctx_override, ram_gb, kb, vb, rwin, kv_tile);
    Cfg *c = &m.c;
    pin_load(&m, npin);
    /* Prefill batch size: bigger reuses each streamed weight row over more rows, but
     * the projection scratch grows with it, so past a point it evicts the weights it
     * is trying to reuse. */
    if (batch < 1) batch = 1;
    if (batch > c->ctx) batch = c->ctx;
    if (probes > 0 && c->flash_n_clusters) {
        if (probes > c->flash_n_clusters) probes = c->flash_n_clusters;
        c->flash_n_probes = probes;
    }
    /* Opt-in, and off under --check, which diffs against the oracle's exact logits,
     * and under --dspark, whose accept test compares the target's sampled token
     * against the draft: an approximate candidate set would reject on the head's
     * approximation rather than on the drafter being wrong. */
    m.use_flash = c->flash_n_clusters && want_flash && !check && !use_dspark;
    if (want_flash && use_dspark)
        fprintf(stderr, "--flash is off under --dspark: the verify needs exact logits\n");
    if (want_flash && !c->flash_n_clusters)
        fprintf(stderr, "--flash: this container has no FlashHead (rebuild it "
                "without --no-flash); using the exact head\n");
    if (m.use_flash && flash_check) {
        m.flash_check = 1;
        m.flash_exact = xmalloc(sizeof(float) * (size_t)c->vocab);
    }
    DBuf *db = NULL;
    float *vlog = NULL;
    if (use_dspark) {
        if (!ds_load(&m, dir)) {
            fprintf(stderr, "--dspark: no usable dspark.* in %s "
                    "(run tools/convert_lfm25_dspark.py)\n", dir);
            return 1;
        }
        if (m.ds_block > DS_MAXBLOCK) m.ds_block = DS_MAXBLOCK;
        /* --ndraft counts PROPOSALS, of which a block of ds_block masks yields
         * ds_block + 1 (every row predicts the position after its own). */
        if (ndraft > 0 && ndraft - 1 < m.ds_block) m.ds_block = ndraft - 1;
        if (m.ds_block < 0) m.ds_block = 0;
        /* A block has to fit one forward chunk: the conv snapshots are indexed by
         * position within the chunk, and a block split across two would rewind to
         * the wrong state. The verify is one row longer than the block, for the
         * bonus token. */
        if (batch < m.ds_block + 2) batch = m.ds_block + 2;
        db = ds_bufs(&m);
        vlog = xmalloc(sizeof(float) * (size_t)(m.ds_block + 2) * c->vocab);

        m.snap_cap = m.ds_block + 2;
        m.conv_snap = calloc(c->n_layers, sizeof(float *));
        size_t sn = (size_t)(c->conv_L - 1) * c->hidden;
        for (int l = 0; l < c->n_layers; l++)
            if (!c->layer_types[l])
                m.conv_snap[l] = xmalloc(sizeof(float) * (size_t)m.snap_cap * sn);
    }

    Buf *b = bufs(&m, batch);

    int nattn = 0;
    for (int l = 0; l < c->n_layers; l++) nattn += c->layer_types[l];
    fprintf(stderr, MODEL_ID ": %d layers (%d attn, %d conv), %d experts, top-%d, "
            "%d slots/layer, dense %.1f MiB, ready in %.2fs\n",
            c->n_layers, nattn, c->n_layers - nattn, c->n_experts, c->topk,
            c->slots_per_layer, m.dense_len / 1048576.0, now() - t0);
    if (g_use_gpu)
        fprintf(stderr, "metal: %s (q4_0/q8_0 matmul offloaded)\n", gpu_name());
    if (m.dspark) {
        fprintf(stderr, "dspark: %d layers, block %d (up to %d tok/step), reading "
                "layers", m.ds_L, m.ds_block, m.ds_block + 2);
        for (int i = 0; i < m.ds_ntl; i++) fprintf(stderr, " %d", m.ds_tids[i]);
        fprintf(stderr, "; markov rank %d%s, confidence head %s\n",
                m.ds_rank, m.ds_rank && !g_ds_markov ? " (off)" : "",
                m.ds_has_conf ? "yes" : "no");
    }
    if (m.use_flash)
        fprintf(stderr, "flash head: %d/%d clusters x %d probed (%.1f%% of the "
                "vocabulary scored)\n", c->flash_n_probes, c->flash_n_clusters,
                c->flash_cluster_size,
                100.0 * c->flash_n_probes * c->flash_cluster_size / c->vocab);

    if (serve_mode) {
        char tp[4096]; snprintf(tp, sizeof tp, "%s/tok.bin", dir);
        LfmTok *server_tokenizer = lfmtok_load(tp);
        if (!server_tokenizer) { fprintf(stderr, "--serve needs %s\n", tp); return 1; }
        return run_lfm_server(&m, b, server_tokenizer, MODEL_ID, serve_port);
    }

    if (check) {
        char p[4096];
        snprintf(p, sizeof p, "%s/ref.json", dir);
        FILE *f = fopen(p, "r");
        if (!f) { perror(p); return 1; }
        char buf[8192];
        size_t n = fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        fclose(f);
        char *qs = strstr(buf, "\"prompt\"");
        if (!qs) { fprintf(stderr, "ref.json: no \"prompt\" field\n"); return 1; }
        int ids[512], np = 0;
        for (char *s = strchr(qs, '['); s && *s && *s != ']'; s++)
            if (*s >= '0' && *s <= '9') { ids[np++] = strtol(s, &s, 10); s--; }

        /* The oracle runs on the dequantised container weights: comparing against an
         * fp32 reference would conflate engine bugs with the quantiser's own error. */
        snprintf(p, sizeof p, "%s/deq_logits.f32", dir);
        f = fopen(p, "rb");
        if (!f) { perror(p); fprintf(stderr, "run tools/lfm25_oracle.py first\n"); return 1; }
        float *ref = xmalloc(sizeof(float) * (size_t)np * c->vocab);
        if (fread(ref, sizeof(float), (size_t)np * c->vocab, f) != (size_t)np * c->vocab) {
            fprintf(stderr, "short reference logits\n"); return 1;
        }
        fclose(f);

        float *logits = xmalloc(sizeof(float) * (size_t)np * c->vocab);
        double t = now();
        if (nobatch) {
            /* token-at-a-time: the path batch-union has to agree with */
            for (int s = 0; s < np; s++)
                forward(&m, ids + s, 1, s, logits + (size_t)s * c->vocab, 0, b);
        } else {
            forward(&m, ids, np, 0, logits, 0, b);       /* one batched prefill */
        }
        double el = now() - t;

        double worst = 0, den = 0;
        int agree = 0;
        for (int s = 0; s < np; s++) {
            const float *g = logits + (size_t)s * c->vocab;
            const float *r = ref + (size_t)s * c->vocab;
            int am = 0, ar = 0;
            for (int i = 0; i < c->vocab; i++) {
                double d = fabs(g[i] - r[i]);
                if (d > worst) worst = d;
                if (fabs(r[i]) > den) den = fabs(r[i]);
                if (g[i] > g[am]) am = i;
                if (r[i] > r[ar]) ar = i;
            }
            agree += (am == ar);
        }
        long long tot = m.hit + m.miss;
        printf("%s prefill of %d tokens in %.3fs\n",
               nobatch ? "sequential" : "batch-union", np, el);
        printf("teacher forcing: %d/%d argmax agree\n", agree, np);
        printf("max |logit diff| = %.4g   (ref scale %.4g, rel %.3g)\n",
               worst, den, worst / den);
        printf("expert reads: %lld (%lld hits, %lld misses)\n",
               tot, (long long)m.hit, (long long)m.miss);
        /* With exact activations the engine must reproduce the oracle to float
         * precision. The default build quantises activations to int8, which costs
         * ~1e-2 on logits. Argmax must agree either way. */
#ifdef COLI_F32ACT
        double tol = 1e-4;
#else
        double tol = 3e-2;
#endif
        int ok = (agree == np) && (worst / den < tol);

        /* FlashHead, on the same rows. Two different claims: a probed logit must be
         * bit-identical to the exact head (the head itself is not approximated, only
         * the candidate set is), which is a hard failure; and the argmax agrees
         * whenever the exact argmax landed in a probed cluster, which is the
         * approximation and is reported rather than enforced -- on a random fixture
         * the clusters carry no structure, so any threshold here would be a
         * threshold on noise. */
        if (c->flash_n_clusters) {
            float *fl = xmalloc(sizeof(float) * c->vocab);
            m.flash_exact = xmalloc(sizeof(float) * (size_t)c->vocab);
            m.use_flash = m.flash_check = 1;
            for (int s = 0; s < np; s++)
                forward(&m, ids + s, 1, s, fl, 0, b);
            m.use_flash = m.flash_check = 0;
            printf("flash head: %lld/%lld argmax agree with the exact head on the "
                   "same rows, %.1f%% of the vocabulary probed, max |probed - exact| "
                   "= %.3g\n", m.flash_agree, m.flash_steps,
                   100.0 * m.flash_probed / ((double)m.flash_steps * c->vocab),
                   m.flash_worst);
            if (m.flash_worst != 0.0) { printf("  probed logits are not exact\n"); ok = 0; }
            free(fl); free(m.flash_exact); m.flash_exact = NULL;
        }
        printf("%s\n", ok ? "PASS" : "FAIL");
        return !ok;
    }

    if (max_tokens > 0) {
        float *logits = xmalloc(sizeof(float) * c->vocab);
        PI *pbuf = xmalloc(sizeof(PI) * c->vocab);
        unsigned char *seen = xmalloc((size_t)c->vocab);
        uint64_t rng = 0x853c49e6748fea9bULL;

        char tp[4096];
        snprintf(tp, sizeof tp, "%s/tok.bin", dir);
        LfmTok *T = lfmtok_load(tp);
        int eos = T ? lfmtok_id(T, "<|im_end|>") : -1;
        int eot = T ? lfmtok_id(T, MODEL_EOS) : -1;

        int *ids = xmalloc(sizeof(int) * c->ctx);
        int np = 0;
        if (prompt && !chat_mode) {
            if (!T) { fprintf(stderr, "prompt needs %s\n", tp); return 1; }
            const char *text = prompt;
            char *chat = NULL;
            if (!raw) {                       /* --raw skips the chat template */
                size_t need = strlen(prompt) + (sys ? strlen(sys) : 0) + 256;
                chat = xmalloc(need);
                chat_prompt(chat, need, sys, prompt, think);
                text = chat;
            }
            np = lfmtok_encode(T, text, ids, c->ctx - max_tokens);
            if (getenv("LFMDBG")) fprintf(stderr, "prompt: %s\n[%d tokens]\n", text, np);
            free(chat);
            if (np <= 0) { fprintf(stderr, "empty prompt\n"); return 1; }
        }

        /* interactive multi-turn chat (--chat, or no prompt for compatibility) */
        int interactive = (chat_mode || !prompt);
        int first_prompt = (chat_mode && prompt != NULL);
        int *cached_ids = NULL;
        int cached_len = 0, cached_cap = 0;
        char *history = NULL;                 /* accumulated chat template text */
        size_t hist_len = 0, hist_cap = 0;

        if (interactive) {
            if (!T) { fprintf(stderr, "interactive mode needs %s\n", tp); return 1; }
            fprintf(stderr, "[chat] interactive mode (Ctrl-D to exit)\n");
            fflush(stderr);
        }

        double tpre = 0;

        for (;;) {
            GpuCounts gpu_start = gpu_counts();
            MoeCounts cache_start = {m.hit, m.miss};
            if (interactive) {
                char line[4096];
                const char *user_text;
                size_t len;
                if (first_prompt) {
                    user_text = prompt; len = strlen(user_text); first_prompt = 0;
                } else {
                    fprintf(stdout, "> ");
                    fflush(stdout);
                    if (!fgets(line, sizeof line, stdin)) break;  /* Ctrl-D / EOF */
                    len = strlen(line);
                    while (len > 0 && (line[len-1] == '\n' || line[len-1] == '\r')) line[--len] = 0;
                    if (!len) continue;
                    user_text = line;
                }

                size_t need = hist_len + len + (sys ? strlen(sys) : 0) + 256;
                char *chat = xmalloc(need);
                size_t pos = 0;
                if (hist_len) { memcpy(chat, history, hist_len); pos = hist_len; }
                if (!pos) {
                    pos += snprintf(chat + pos, need - pos, MODEL_BOS);
                    if (sys && *sys)
                        pos += snprintf(chat + pos, need - pos,
                                        "<|im_start|>system\n%s<|im_end|>\n", sys);
                }
                pos += snprintf(chat + pos, need - pos, "<|im_start|>user\n%s<|im_end|>\n", user_text);
                pos += snprintf(chat + pos, need - pos, "<|im_start|>assistant\n");
                pos += snprintf(chat + pos, need - pos, "%s", thinking_prefix(think));

                np = lfmtok_encode(T, chat, ids, c->ctx - max_tokens);
                if (getenv("LFMDBG")) fprintf(stderr, "prompt: %s\n[%d tokens]\n", chat, np);
                if (np <= 0) { free(chat); continue; }

                if (!hist_cap) { hist_cap = 4096; history = xmalloc(hist_cap); }
                while (hist_cap < pos + 256) { hist_cap *= 2; history = realloc(history, hist_cap); }
                memcpy(history, chat, pos);
                hist_len = pos;
                free(chat);

                /* Same restriction as the server: reuse the conv state only when
                 * this prompt strictly extends what has already been absorbed. */
                int common = 0;
                while (common < cached_len && common < np && cached_ids[common] == ids[common])
                    common++;
                if (common > 0 && common == cached_len && common == m.conv_pos && common < np)
                    forward(&m, ids + common, np - common, common, logits, 1, b);
                else
                    forward(&m, ids, np, 0, logits, 1, b);
            } else {
                /* one-shot prefill (prompt given on the command line) */
                double t0p = now();
                forward(&m, ids, np, 0, logits, 1, b);
                tpre = now() - t0p;
            }

            GpuCounts gpu_split = gpu_counts();
            MoeCounts cache_split = {m.hit, m.miss};
            char piece[512];
            int n = 0, stop = 0;
            double t = now();
            #define EMIT(tk) do { int _t = (tk); \
                if (T) { lfmtok_decode(T, &_t, 1, piece, sizeof piece); \
                         fputs(piece, stdout); } \
                else printf("%d ", _t); \
                fflush(stdout); } while (0)

            /* `tok` is always the next token to emit, already sampled. Keeping it in
             * that shape is what lets the speculative branch slot in: ds_step hands
             * back the target's own next token along with the accepted prefix, so
             * there is nothing left to sample at the top of the next iteration. */
            repetition_penalty(logits, c->vocab, ids, np, penalty, seen);
            int tok = sample(logits, c->vocab, temp, topp, topk, minp, pbuf, &rng);

            while (n < max_tokens && !stop) {
                if (tok == eos || tok == eot) break;
                ids[np + n] = tok;
                n++;
                EMIT(tok);
                if (n >= max_tokens || np + n >= c->ctx) break;

                if (m.dspark) {
                    int pos = np + n - 1;              /* where tok just landed */
                    int room = c->ctx - pos - 1;
                    int d = m.ds_block + 1;            /* block rows == proposals */
                    if (d > room - 1) d = room - 1;    /* -1 leaves the bonus a home */
                    if (d >= 1) {
                        int acc = ds_step(&m, b, db, ids, pos, d, temp, topp, topk,
                                          penalty, seen, pbuf, &rng, vlog, &tok);
                        for (int i = 0; i < acc; i++) {
                            int t2 = ids[pos + 1 + i];
                            if (t2 == eos || t2 == eot) { stop = 1; break; }
                            n++;
                            EMIT(t2);
                            if (n >= max_tokens) { stop = 1; break; }
                        }
                        continue;                      /* tok is the target's own next */
                    }
                }
                forward(&m, &ids[np + n - 1], 1, np + n - 1, logits, 1, b);
                repetition_penalty(logits, c->vocab, ids, np + n, penalty, seen);
#ifdef MINICPM5
                apply_presence(logits, ids + np, n, c->vocab, presence, seen);
#endif
                tok = sample(logits, c->vocab, temp, topp, topk, minp, pbuf, &rng);
            }
            #undef EMIT
            double el = now() - t;

            if (interactive) {
                printf("\n");
                fflush(stdout);
                char *resp = xmalloc((size_t)n * 16 + 256);
                size_t rlen = 0;
                for (int i = 0; i < n; i++) {
                    char piece2[64];
                    int pn = lfmtok_decode(T, &ids[np + i], 1, piece2, sizeof piece2 - 1);
                    if (pn > 0 && rlen + (size_t)pn < (size_t)n * 16 + 256 - 16) {
                        memcpy(resp + rlen, piece2, (size_t)pn);
                        rlen += (size_t)pn;
                    }
                }
                resp[rlen] = 0;

                size_t add = rlen + strlen("<|im_end|>\n");
                while (hist_cap < hist_len + add + 1) { hist_cap *= 2; history = realloc(history, hist_cap); }
                memcpy(history + hist_len, resp, rlen);
                hist_len += rlen;
                memcpy(history + hist_len, "<|im_end|>\n", strlen("<|im_end|>\n"));
                hist_len += strlen("<|im_end|>\n");
                history[hist_len] = 0;
                free(resp);

                int final_len = np + n;
                if (final_len > cached_cap) {
                    int cap = cached_cap ? cached_cap : 256;
                    while (cap < final_len) cap *= 2;
                    int *cc = realloc(cached_ids, (size_t)cap * sizeof *cc);
                    if (cc) { cached_ids = cc; cached_cap = cap; }
                }
                if (cached_ids && final_len <= cached_cap) {
                    memcpy(cached_ids, ids, (size_t)final_len * sizeof *ids);
                    cached_len = final_len;
                }
            } else {
                printf("\n\nprefill %d tok in %.2fs (%.1f tok/s)\n", np, tpre, np / tpre);
                printf("decode  %d tok in %.2fs (%.2f tok/s)\n", n, el, n / el);
                if (m.ds_steps)
                    printf("dspark      : %.2f tok/step over %lld steps "
                           "(%lld/%lld drafts accepted, %.1f%%)\n",
                           (double)(m.ds_accepted + m.ds_steps) / m.ds_steps,
                           m.ds_steps, m.ds_accepted, m.ds_proposed,
                           100.0 * m.ds_accepted / (m.ds_proposed ? m.ds_proposed : 1));
                if (m.ds_steps && getenv("LFMDBG")) {
                    printf("  by block position:");
                    for (int i = 0; i <= m.ds_block; i++)
                        printf(" %.0f%%", m.ds_pos_prop[i]
                               ? 100.0 * m.ds_pos_acc[i] / m.ds_pos_prop[i] : 0.0);
                    printf("\n");
                }
                if (m.flash_check && m.flash_steps)
                    printf("flash head  : %lld/%lld argmax agree with the exact head "
                           "(%.1f%%)\n", m.flash_agree, m.flash_steps,
                           100.0 * m.flash_agree / m.flash_steps);
                pin_save(&m);
            }

            gpu_report(gpu_start, gpu_split, n, g_use_gpu);
            moe_log_cache(interactive ? stderr : stdout, cache_start, cache_split, (MoeCounts){m.hit, m.miss});
            if (!interactive) break;
        }
        free(cached_ids);
        free(history);
    }
    return 0;
}
