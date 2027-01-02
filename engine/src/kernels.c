#include "kernels.h"

#include <stdio.h>
#include <string.h>

#include "exl3.h"
#include "gguf.h"
#include "kargs.h"


// Launch parameters of one matrix-vector kernel, as ggml_metal_library_get_pipeline_mul_mv and
// _mul_mv_id choose them for a single f32 vector (ggml-metal-device.cpp).
typedef struct {
    uint32_t type;
    const char *kernel;
    const char *kernel_id;  // the gathered variant, NULL when not built or ID_ROWS has it
    short nsg;              // simdgroups per threadgroup; 0: min(4, (ncols + 127) / 128) (F32)
    short nr0;              // rows per simdgroup, or per threadgroup when !per_sg
    short nr0_split;        // rows when the row is split across the simdgroup, 0 if no split variant
    uint32_t smem;          // threadgroup memory, bytes
    int per_sg;             // rows per threadgroup = nr0 * nsg (1) or nr0 (0)
    uint32_t qk;            // values per block
    const char *kernel_mm;     // the matrix-matrix kernel (ggml_mm.metal)
    const char *kernel_mm_id;  // its gathered variant, NULL when not built
    const char *kernel_r1;     // one row per simdgroup for matrices with few rows (per_sg types), NULL when not built
    const char *kernel_id_pair;  // two gathered products in one launch, with every kernel_id
} mv_type;

static const mv_type MV_TYPES[] = {
    {MAGMA_T_F32, "kernel_mul_mv_f32_f32_4", NULL, 0, 2, 0, 32 * 4 * 2, 0, 1, "kernel_mul_mm_f32_f32", NULL, NULL,
     NULL},
    {MAGMA_T_Q8_0, "kernel_mul_mv_q8_0_f32", NULL, N_SG_Q8_0, N_R0_Q8_0, 0, 32 * 4 * N_R0_Q8_0, 0, 32,
     "kernel_mul_mm_q8_0_f32", NULL, NULL, NULL},
    // Gathered too for GSQ-RCO's MTP layer, whose experts are Q4_K.
    {MAGMA_T_Q4_K, "kernel_mul_mv_q4_K_f32", "kernel_mul_mv_id_q4_K_f32", N_SG_Q4_K, N_R0_Q4_K, 0, 0, 1, 256,
     "kernel_mul_mm_q4_K_f32", "kernel_mul_mm_id_q4_K_f32", NULL, "kernel_mul_mv_id_pair_q4_K_f32"},
    // The type of some of QUASAR's experts.
    {MAGMA_T_Q2_K, "kernel_mul_mv_q2_K_f32", NULL, N_SG_Q2_K, N_R0_Q2_K, 0, 0, 1, 256,
     "kernel_mul_mm_q2_K_f32", "kernel_mul_mm_id_q2_K_f32", NULL, NULL},
    {MAGMA_T_Q5_K, "kernel_mul_mv_q5_K_f32", NULL, N_SG_Q5_K, N_R0_Q5_K, 0, 0, 1, 256, "kernel_mul_mm_q5_K_f32", NULL,
     NULL, NULL},
    {MAGMA_T_Q6_K, "kernel_mul_mv_q6_K_f32", NULL, N_SG_Q6_K, N_R0_Q6_K, 0, 0, 1, 256, "kernel_mul_mm_q6_K_f32", NULL,
     "kernel_mul_mv_q6_K_r1_f32", NULL},
    {MAGMA_T_IQ2_XS, "kernel_mul_mv_iq2_xs_f32", NULL, N_SG_IQ2_XS, N_R0_IQ2_XS,
     N_R0_IQ2_XS_SPLIT, 512 * 8 + 128 * 8, 1, 256, "kernel_mul_mm_iq2_xs_f32", "kernel_mul_mm_id_iq2_xs_f32", NULL,
     NULL},
    // GSQ-RCO's expert types: ggml_iq1_iq2.metal's matrix-vector kernels, ggml_mm.metal's
    // matrix-matrix ones.
    {MAGMA_T_IQ2_XXS, "kernel_mul_mv_iq2_xxs_f32", NULL, N_SG_IQ2_XXS, N_R0_IQ2_XXS,
     N_R0_IQ2_XXS_SPLIT, 256 * 8 + 128, 1, 256, "kernel_mul_mm_iq2_xxs_f32", "kernel_mul_mm_id_iq2_xxs_f32", NULL,
     NULL},
    {MAGMA_T_IQ2_S, "kernel_mul_mv_iq2_s_f32", NULL, N_SG_IQ2_S, N_R0_IQ2_S, N_R0_IQ2_S_SPLIT, 0,
     1, 256, "kernel_mul_mm_iq2_s_f32", "kernel_mul_mm_id_iq2_s_f32", NULL, NULL},
    {MAGMA_T_IQ1_S, "kernel_mul_mv_iq1_s_f32", NULL, N_SG_IQ1_S, N_R0_IQ1_S, N_R0_IQ1_S_SPLIT, 0,
     1, 256, "kernel_mul_mm_iq1_s_f32", "kernel_mul_mm_id_iq1_s_f32", NULL, NULL},
    {MAGMA_T_IQ1_M, "kernel_mul_mv_iq1_m_f32", NULL, N_SG_IQ1_M, N_R0_IQ1_M, N_R0_IQ1_M_SPLIT, 0,
     1, 256, "kernel_mul_mm_iq1_m_f32", "kernel_mul_mm_id_iq1_m_f32", NULL, NULL},
    {MAGMA_T_IQ3_XXS, "kernel_mul_mv_iq3_xxs_f32", NULL, N_SG_IQ3_XXS, N_R0_IQ3_XXS,
     N_R0_IQ3_XXS_SPLIT, 256 * 4 + 128, 1, 256, "kernel_mul_mm_iq3_xxs_f32", "kernel_mul_mm_id_iq3_xxs_f32", NULL,
     NULL},
    {MAGMA_T_IQ3_S, "kernel_mul_mv_iq3_s_f32", NULL, N_SG_IQ3_S, N_R0_IQ3_S, N_R0_IQ3_S_SPLIT,
     512 * 4, 1, 256, "kernel_mul_mm_iq3_s_f32", "kernel_mul_mm_id_iq3_s_f32", NULL, NULL},
    {MAGMA_T_BF16, "kernel_mul_mv_bf16_f32_4", NULL, 0, 2, 0, 32 * 4 * 2, 0, 1, "kernel_mul_mm_bf16_f32", NULL, NULL,
     NULL},
    {MAGMA_T_IQ4_XS, "kernel_mul_mv_iq4_xs_f32", NULL, N_SG_IQ4_XS, N_R0_IQ4_XS, 0, 32 * 4, 1,
     256, "kernel_mul_mm_iq4_xs_f32", "kernel_mul_mm_id_iq4_xs_f32", NULL, NULL},
    {MAGMA_T_Q4_0, "kernel_mul_mv_q4_0_f32", "kernel_mul_mv_id_q4_0_f32", N_SG_Q4_0, N_R0_Q4_0, 0, 0, 1, 32,
     "kernel_mul_mm_q4_0_f32", "kernel_mul_mm_id_q4_0_f32", NULL, "kernel_mul_mv_id_pair_q4_0_f32"},
};

static const mv_type *mv_type_of(uint32_t type) {
    for (size_t i = 0; i < sizeof MV_TYPES / sizeof MV_TYPES[0]; i++)
        if (MV_TYPES[i].type == type) return &MV_TYPES[i];
    return NULL;
}

// The launch for ncols-long rows: kernel, simdgroups, rows per simdgroup (or threadgroup), and the
// lane groups that split each row's blocks (the IQ kernels' split variants), 1 when the row is whole.
typedef struct {
    const char *kernel;
    short nsg, nr0;
    short nrep;
    uint32_t rows_per_group;
} mv_launch;

// Below this many threadgroups a type with a one-row kernel switches to it, doubling the simdgroups
// in flight: Qwen4's hyper-connection down and inject products (Q6_K, 260 rows) give 65 threadgroups
// of 4 rows over the M1 Pro's 16 GPU cores.
#define MV_FEW_GROUPS 256

// One vector's launch on one shape where `magma mvtime` measured a grouping faster than the rules of
// launch_of. A simdgroup's rows never
// mix, so each row's sum takes the same steps in any grouping and the results are the rules' bit for
// bit; `magma kernels` compares them with the n-vector launches, which keep the rules' grouping
// (their kernels are built for it). Each nrows is a multiple of nr0 * nsg and of the default grouping.
static const struct {
    uint32_t type, ncols, nrows;
    const char *kernel;
    short nsg, nr0;
} MV_SHAPES[] = {
    // Qwen4's 38 products a step and Ornith's 10: 1.781 ms against 1.846, 0.471 against 0.490
    {MAGMA_T_Q5_K, 4096, 2048, "kernel_mul_mv_q5_K_f32", 4, N_R0_Q5_K},
    // Ornith's output head: 2.186 ms against 2.245
    {MAGMA_T_Q5_K, 2048, 248320, "kernel_mul_mv_q5_K_r8_f32", N_SG_Q5_K, 8},
    // Qwen4's 62 hyper-connection up products a step, four rows a simdgroup in place of two:
    // 1.106 ms against 1.25
    {MAGMA_T_Q8_0, 256, 8192, "kernel_mul_mv_q8_0_sg_r4_f32", N_SG_Q8_0, 4},
};

// nrows 0: the default grouping (magma_k_rows_per_group, the gathered products), which every other
// grouping divides, except the one-pass Q8_0 and one-block Q6_K groupings, which nrows must fill
// exactly. n_tok 1 takes MV_SHAPES' launch for its shape.
static mv_launch launch_of(const mv_type *t, uint32_t ncols, uint32_t nrows, uint32_t n_tok) {
    for (size_t i = 0; n_tok == 1 && i < sizeof MV_SHAPES / sizeof MV_SHAPES[0]; i++)
        if (MV_SHAPES[i].type == t->type && MV_SHAPES[i].ncols == ncols && MV_SHAPES[i].nrows == nrows)
            return (mv_launch){.kernel = MV_SHAPES[i].kernel,
                               .nsg = MV_SHAPES[i].nsg,
                               .nr0 = MV_SHAPES[i].nr0,
                               .nrep = 1,
                               .rows_per_group = (uint32_t)MV_SHAPES[i].nr0 * (uint32_t)MV_SHAPES[i].nsg};
    mv_launch l = {.kernel = t->kernel, .nsg = t->nsg, .nr0 = t->nr0, .nrep = 1};
    if (t->nsg == 0) l.nsg = (short)((ncols + 127) / 128 < 4 ? (ncols + 127) / 128 : 4);  // ncols > 0: >= 1
    if (t->type == MAGMA_T_Q8_0) {
        // The kernel walks 8 blocks of 32 per simdgroup per pass, so on rows shorter than nsg * 256
        // values the simdgroups past the first ceil(blocks / 8) get no block and only add zeros to
        // the reduction: launching without them gives the same sums bit for bit, and on Qwen4's
        // 256-value rows takes 3 idle simdgroups of 4 off each threadgroup.
        const uint32_t need = (ncols / 32 + 7) / 8;
        if (need == 1 && nrows && nrows % ((uint32_t)l.nr0 * (uint32_t)l.nsg) == 0) {
            // One simdgroup covers a row in one pass, so the threadgroups would hold one simdgroup
            // each: this kernel gives each of nsg simdgroups its own rows instead, the same sums,
            // and reads no row past the matrix since the rows fill whole threadgroups.
            l.kernel = "kernel_mul_mv_q8_0_sg_f32";
            l.rows_per_group = (uint32_t)l.nr0 * (uint32_t)l.nsg;
            return l;
        }
        if (need < (uint32_t)l.nsg) l.nsg = (short)(need ? need : 1);
    }
    if (t->nr0_split) {  // the row is split when it has fewer than 32 blocks of 32 that divide 32
        const uint32_t nb32 = ncols / 32;
        // the kernels give each of the 32/nb32 lane groups the same number of the rows
        if (nb32 < 32 && 32 % nb32 == 0 && t->nr0_split % (32 / nb32) == 0) {
            l.nrep = (short)(32 / nb32);
            l.nr0 = t->nr0_split;
        }
    }
    l.rows_per_group = (uint32_t)l.nr0 * (t->per_sg ? (uint32_t)l.nsg : 1);
    if (t->type == MAGMA_T_Q6_K && ncols == t->qk && nrows && nrows % (2 * l.rows_per_group) == 0) {
        // One block per row: the default kernel gives a row's blocks to the two halves of a simdgroup
        // in turn, so half its lanes would idle; this one gives each half its own rows, and reads no
        // row past the matrix since the rows fill whole threadgroups.
        l.kernel = "kernel_mul_mv_q6_K_k256_f32";
        l.rows_per_group *= 2;
        return l;
    }
    if (t->kernel_r1 && l.nrep == 1 && nrows && (nrows + l.rows_per_group - 1) / l.rows_per_group < MV_FEW_GROUPS) {
        l.kernel = t->kernel_r1;
        l.nr0 = 1;
        l.rows_per_group = (uint32_t)l.nsg;
    }
    return l;
}

// The gathered products of the experts' low-bit types (iq_rows.metal): one row loop for all of them,
// N_R0_IQR rows a simdgroup and N_SG_IQR simdgroups. swiglu[u] is the fused gate, up and SwiGLU with
// this type's gate and the up of ID_ROWS[u]'s type.
#define ID_N_ROWS 9
#define ID_SWIGLU(g, u) "kernel_mul_mv_id_swiglu_" #g "_" #u
#define ID_ROW(T, g)                                                                                        \
    {MAGMA_T_##T, IQR_SMEM_##T, "kernel_mul_mv_id_iqr_" #g, "kernel_mul_mv_id_pair_iqr_" #g,                 \
     {ID_SWIGLU(g, iq2_xs), ID_SWIGLU(g, iq2_s), ID_SWIGLU(g, iq2_xxs), ID_SWIGLU(g, iq3_s),                 \
      ID_SWIGLU(g, iq3_xxs), ID_SWIGLU(g, iq4_xs), ID_SWIGLU(g, iq1_s), ID_SWIGLU(g, iq1_m), ID_SWIGLU(g, q2_K)}}
typedef struct {
    uint32_t type, smem;
    const char *kernel, *pair, *swiglu[ID_N_ROWS];
} id_rows;
static const id_rows ID_ROWS[ID_N_ROWS] = {
    ID_ROW(IQ2_XS, iq2_xs),   ID_ROW(IQ2_S, iq2_s),   ID_ROW(IQ2_XXS, iq2_xxs), ID_ROW(IQ3_S, iq3_s),
    ID_ROW(IQ3_XXS, iq3_xxs), ID_ROW(IQ4_XS, iq4_xs), ID_ROW(IQ1_S, iq1_s),     ID_ROW(IQ1_M, iq1_m),
    ID_ROW(Q2_K, q2_K)};

static const id_rows *id_rows_of(uint32_t type) {
    for (size_t i = 0; i < ID_N_ROWS; i++)
        if (ID_ROWS[i].type == type) return &ID_ROWS[i];
    return NULL;
}

// A gathered product's launch: its kernels' own on those types, launch_of's default on the others.
static mv_launch launch_id(const mv_type *t, uint32_t ncols) {
    const id_rows *r = id_rows_of(t->type);
    if (!r) return launch_of(t, ncols, 0, 1);
    mv_launch l = {.kernel = r->kernel, .nsg = N_SG_IQR, .nr0 = N_R0_IQR, .nrep = 1,
                   .rows_per_group = N_R0_IQR * N_SG_IQR};
    const uint32_t nb32 = ncols / 32;  // split as in launch_of
    if (nb32 < 32 && 32 % nb32 == 0 && N_R0_IQR % (32 / nb32) == 0) l.nrep = (short)(32 / nb32);
    return l;
}

uint32_t magma_k_rows_per_group(uint32_t type, uint32_t ncols) {
    const mv_type *t = mv_type_of(type);
    return t ? launch_of(t, ncols, 0, 1).rows_per_group : 0;
}

int magma_k_matvec_id_has(uint32_t type) {
    const mv_type *t = mv_type_of(type);
    return t && (t->kernel_id || id_rows_of(type)) && t->kernel_mm_id;
}

const char *magma_k_matvec_kernel(uint32_t type, uint32_t ncols, uint32_t nrows) {
    const mv_type *t = mv_type_of(type);
    return t ? launch_of(t, ncols, nrows, 1).kernel : NULL;
}

// Whether the byte ranges [a, a + a_len) and [b, b + b_len) share a byte of one buffer.
static int overlaps(magma_arg a, uint64_t a_len, magma_arg b, uint64_t b_len) {
    return a.buf == b.buf && a_len && b_len && a.offset < b.offset + b_len && b.offset < a.offset + a_len;
}

// The argument holds `bytes` bytes inside its buffer, at an aligned offset.
static int fits(magma_arg a, uint64_t bytes, const char *what, char *err, size_t err_len) {
    if (!a.buf) {
        snprintf(err, err_len, "%s: no buffer", what);
        return 0;
    }
    const uint64_t len = magma_buf_len(a.buf);
    if (a.offset % MAGMA_ARG_ALIGN || a.offset > len || bytes > len - a.offset) {
        snprintf(err, err_len, "%s: %llu bytes at offset %llu do not fit a buffer of %llu, aligned to %d", what,
                 (unsigned long long)bytes, (unsigned long long)a.offset, (unsigned long long)len, MAGMA_ARG_ALIGN);
        return 0;
    }
    return 1;
}

// Checks a matrix of nrows rows of ncols values of `type` for the matrix-vector kernels and gives
// its row bytes and launch. The kernels read every row of the last threadgroup, so the bytes
// checked against the buffer run to the end of that group. The gathered products keep the default
// grouping: their kernels are built for it. n_tok: the vectors of the launch (launch_of).
static int mv_shape(uint32_t type, uint32_t ncols, uint32_t nrows, int gathered, uint32_t n_tok, const mv_type **t,
                    mv_launch *l, uint64_t *row_bytes, uint64_t *read_bytes, char *err, size_t err_len) {
    uint32_t block, bytes;
    *t = mv_type_of(type);
    if (!*t || !magma_type_block(type, &block, &bytes)) {
        snprintf(err, err_len, "matvec: type %u has no kernel", type);
        return -1;
    }
    // The element kernels (qk 1: f32_4, bf16_4) load four values at a time; the block kernels walk
    // whole blocks; INT32_MAX: the kernels index in int.
    const uint32_t multiple = (*t)->qk == 1 ? 4 : (*t)->qk;
    if (ncols == 0 || nrows == 0 || ncols % multiple || ncols > INT32_MAX || nrows > INT32_MAX) {
        snprintf(err, err_len, "matvec: %u x %u is not a matrix of type %u (rows a multiple of %u values)", nrows,
                 ncols, type, multiple);
        return -1;
    }
    *l = gathered ? launch_id(*t, ncols) : launch_of(*t, ncols, nrows, n_tok);
    *row_bytes = (uint64_t)ncols / block * bytes;
    const uint64_t groups = ((uint64_t)nrows + l->rows_per_group - 1) / l->rows_per_group;
    if (__builtin_mul_overflow(groups * l->rows_per_group, *row_bytes, read_bytes)) {
        snprintf(err, err_len, "matvec: %u x %u overflows", nrows, ncols);
        return -1;
    }
    return 0;
}

// The larger of the one-vector and the n-vector launches' reads, which group the rows apart on
// MV_SHAPES' shapes.
uint64_t magma_k_matvec_read_bytes(uint32_t type, uint32_t ncols, uint32_t nrows) {
    const mv_type *t;
    mv_launch l;
    uint64_t row_bytes, one, many;
    char err[160];
    if (mv_shape(type, ncols, nrows, 0, 1, &t, &l, &row_bytes, &one, err, sizeof err) != 0 ||
        mv_shape(type, ncols, nrows, 0, 2, &t, &l, &row_bytes, &many, err, sizeof err) != 0)
        return 0;
    return one > many ? one : many;
}

// n_tok vectors back to back: the kernels take vector r1 at r1 * nb11 and write its result at
// r1 * ne0, r1 being the threadgroup's grid y.
static ggml_metal_kargs_mul_mv mv_args(uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok,
                                       uint64_t row_bytes, const mv_launch *l) {
    uint32_t block, bytes;
    magma_type_block(type, &block, &bytes);  // checked in mv_shape
    return (ggml_metal_kargs_mul_mv){
        .ne00 = (int32_t)ncols,
        .ne01 = (int32_t)nrows,
        .ne02 = 1,
        .nb00 = bytes,
        .nb01 = row_bytes,
        .nb02 = row_bytes * nrows,
        .nb03 = row_bytes * nrows,
        .ne10 = (int32_t)ncols,
        .ne11 = (int32_t)n_tok,
        .ne12 = 1,
        .nb10 = sizeof(float),
        .nb11 = (uint64_t)ncols * sizeof(float),
        .nb12 = (uint64_t)n_tok * ncols * sizeof(float),
        .nb13 = (uint64_t)n_tok * ncols * sizeof(float),
        .ne0 = (int32_t)nrows,
        .ne1 = (int32_t)n_tok,
        .nr0 = l->nr0,
        .r2 = 1,
        .r3 = 1,
    };
}

#define MV_N_FC 6

// FC_mul_mv_nsg, _ne12, _r2, _r3 and _split, as llama.cpp sets them for one vector, and this
// engine's _nrep.
static void mv_constants(const mv_launch *l, magma_fc fc[MV_N_FC]) {
    fc[0] = (magma_fc){FC_MUL_MV + 0, MAGMA_FC_SHORT, l->nsg};
    fc[1] = (magma_fc){FC_MUL_MV + 2, MAGMA_FC_SHORT, 1};
    fc[2] = (magma_fc){FC_MUL_MV + 3, MAGMA_FC_SHORT, 1};
    fc[3] = (magma_fc){FC_MUL_MV + 4, MAGMA_FC_SHORT, 1};
    fc[4] = (magma_fc){FC_MUL_MV + 5, MAGMA_FC_BOOL, l->nrep > 1};
    fc[5] = (magma_fc){FC_MUL_MV + 6, MAGMA_FC_SHORT, l->nrep};
}

int magma_k_matvec(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, magma_arg w, magma_arg x, magma_arg y,
                 char *err, size_t err_len) {
    return magma_k_matvec_n(b, type, ncols, nrows, 1, w, x, y, err, err_len);
}

// The 1-vector kernels with variants that read each weight once for 2 to MV_MULTI_MAX vectors, by
// vector count, all with the 1-vector kernel's simdgroups: the first entry of the kernel whose
// min_ncols the rows and min_nrows the matrix reach applies, with nr0 rows per simdgroup, per_sg as
// in mv_type, and smem bytes of threadgroup memory per vector. No variant past 4: 5 to 8 vectors in
// one launch keep more sums in registers and took longer a vector than two launches of 4 or fewer
// (Q4_K 429 us for 8 against 2 x 169 for 4), so magma_k_matvec_n splits larger steps.
#define MV_MULTI_MAX 4
typedef struct {
    const char *kernel;
    uint32_t min_ncols, min_nrows;
    short nr0;
    int per_sg;
    uint32_t smem;
    const char *multi[MV_MULTI_MAX + 1];
} mv_multi_t;

static const mv_multi_t MV_MULTI[] = {
    // from 1024 values a row keeps all N_SG_Q8_0 simdgroups busy (launch_of)
    {"kernel_mul_mv_q8_0_f32", 32 * 8 * N_SG_Q8_0, 0, N_R0_Q8_0_WIDE, 0, 32 * 4 * N_R0_Q8_0_WIDE,
     {NULL, NULL, "kernel_mul_mv_q8_0_f32_wide_t2", "kernel_mul_mv_q8_0_f32_wide_t3",
      "kernel_mul_mv_q8_0_f32_wide_t4"}},
    {"kernel_mul_mv_q8_0_f32", 0, 0, N_R0_Q8_0, 0, 32 * 4 * N_R0_Q8_0,
     {NULL, NULL, "kernel_mul_mv_q8_0_f32_t2", "kernel_mul_mv_q8_0_f32_t3", "kernel_mul_mv_q8_0_f32_t4"}},
    {"kernel_mul_mv_q8_0_sg_f32", 0, 0, N_R0_Q8_0, 1, 0,
     {NULL, NULL, "kernel_mul_mv_q8_0_sg_f32_t2", "kernel_mul_mv_q8_0_sg_f32_t3", "kernel_mul_mv_q8_0_sg_f32_t4"}},
    {"kernel_mul_mv_q4_K_f32", 0, 0, N_R0_Q4_K_NT, 1, 0,
     {NULL, NULL, "kernel_mul_mv_q4_K_f32_t2", "kernel_mul_mv_q4_K_f32_t3", "kernel_mul_mv_q4_K_f32_t4"}},
    {"kernel_mul_mv_q5_K_f32", 0, 0, N_R0_Q5_K_NT, 1, 0,
     {NULL, NULL, "kernel_mul_mv_q5_K_f32_t2", "kernel_mul_mv_q5_K_f32_t3", "kernel_mul_mv_q5_K_f32_t4"}},
    // launch_of's one-row Q6_K kernel, on matrices of few rows (Qwen4's 260-row hyper-connection
    // products, its 512-row key and shared expert gate)
    {"kernel_mul_mv_q6_K_r1_f32", 0, 0, 1, 1, 0,
     {NULL, NULL, "kernel_mul_mv_q6_K_r1_f32_t2", "kernel_mul_mv_q6_K_r1_f32_t3", "kernel_mul_mv_q6_K_r1_f32_t4"}},
    {"kernel_mul_mv_q6_K_f32", 0, 0, N_R0_Q6_K, 1, 0,
     {NULL, NULL, "kernel_mul_mv_q6_K_f32_t2", "kernel_mul_mv_q6_K_f32_t3", "kernel_mul_mv_q6_K_f32_t4"}},
    // launch_of's one-block Q6_K kernel: a simdgroup's two halves take N_R0_Q6_K rows each
    {"kernel_mul_mv_q6_K_k256_f32", 0, 0, 2 * N_R0_Q6_K, 1, 0,
     {NULL, NULL, "kernel_mul_mv_q6_K_k256_f32_t2", "kernel_mul_mv_q6_K_k256_f32_t3",
      "kernel_mul_mv_q6_K_k256_f32_t4"}},
    // The element kernels: MV_TYPES' 2 rows a threadgroup and nsg from the row's length (launch_of).
    // Below 32 threadgroups, two per GPU core of this Mac's 16, one launch a vector spreads the
    // vectors over more cores than a variant's single grid and is faster: at 4 vectors Ornith's
    // 32-row matrices took 0.54 ms a step against 0.44 and the 1-row gates 0.28 against 0.18
    // (mvtime), where Qwen4's 64-row matrices took 0.29 against 0.33.
    {"kernel_mul_mv_f32_f32_4", 0, 64, 2, 0, 32 * 4 * 2,
     {NULL, NULL, "kernel_mul_mv_f32_f32_4_t2", "kernel_mul_mv_f32_f32_4_t3", "kernel_mul_mv_f32_f32_4_t4"}},
    {"kernel_mul_mv_bf16_f32_4", 0, 64, 2, 0, 32 * 4 * 2,
     {NULL, NULL, "kernel_mul_mv_bf16_f32_4_t2", "kernel_mul_mv_bf16_f32_4_t3", "kernel_mul_mv_bf16_f32_4_t4"}},
};

static const mv_multi_t *mv_multi(const char *kernel, uint32_t ncols, uint32_t nrows, uint32_t n_tok) {
    if (n_tok < 2 || n_tok > MV_MULTI_MAX) return NULL;
    for (size_t i = 0; i < sizeof MV_MULTI / sizeof MV_MULTI[0]; i++)
        if (strcmp(MV_MULTI[i].kernel, kernel) == 0 && ncols >= MV_MULTI[i].min_ncols && nrows >= MV_MULTI[i].min_nrows)
            return MV_MULTI[i].multi[n_tok] ? &MV_MULTI[i] : NULL;
    return NULL;
}

// One launch for n_tok vectors (MV_MULTI_MAX at most when the kernel has variants): its variant for
// n_tok runs once, or the 1-vector kernel on a grid of n_tok rows of threadgroups, each on its vector
// alone, reading the weights once per vector.
static int matvec_launch(magma_batch *b, const mv_type *t, const mv_launch *l, uint32_t type, uint32_t ncols,
                         uint32_t nrows, uint32_t n_tok, uint64_t row_bytes, magma_arg w, magma_arg x, magma_arg y,
                         char *err, size_t err_len) {
    const ggml_metal_kargs_mul_mv args = mv_args(type, ncols, nrows, n_tok, row_bytes, l);
    magma_fc fc[MV_N_FC];
    mv_constants(l, fc);
    const magma_arg bufs[] = {w, x, y};
    const mv_multi_t *m = mv_multi(l->kernel, ncols, nrows, n_tok);
    const uint32_t rows_per_group = m ? (uint32_t)m->nr0 * (m->per_sg ? (uint32_t)l->nsg : 1) : l->rows_per_group;
    const magma_dispatch d = {
        .kernel = m ? m->multi[n_tok] : l->kernel,
        .fc = fc,
        .n_fc = MV_N_FC,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {(nrows + rows_per_group - 1) / rows_per_group, m ? 1 : n_tok, 1},
        .group = {32, (uint32_t)l->nsg, 1},
        .shmem = m ? m->smem * n_tok : t->smem,
    };
    return magma_batch_add(b, &d, err, err_len);
}

// A kernel with variants runs them on chunks of at most MV_MULTI_MAX vectors, as even as possible and
// the larger first (8 as 4 and 4, 7 as 4 and 3, 5 as 3 and 2), the chunks in a concurrent group;
// any other runs the 1-vector kernel once on a grid of n_tok rows. Either way each vector's sums
// are the 1-vector launch's bit for bit.
int magma_k_matvec_n(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok, magma_arg w, magma_arg x,
                   magma_arg y, char *err, size_t err_len) {
    const mv_type *t;
    mv_launch l;
    uint64_t row_bytes, read_bytes;
    if (n_tok == 0 || n_tok > MAGMA_MATVEC_MAX_TOK) {
        snprintf(err, err_len, "matvec: %u tokens, not 1 to %d", n_tok, MAGMA_MATVEC_MAX_TOK);
        return -1;
    }
    if (mv_shape(type, ncols, nrows, 0, n_tok, &t, &l, &row_bytes, &read_bytes, err, err_len) != 0) return -1;
    const uint64_t x_bytes = (uint64_t)n_tok * ncols * sizeof(float), y_bytes = (uint64_t)n_tok * nrows * sizeof(float);
    if (!fits(w, read_bytes, "matvec weights", err, err_len) || !fits(x, x_bytes, "matvec input", err, err_len) ||
        !fits(y, y_bytes, "matvec output", err, err_len))
        return -1;
    // The launches read x while they write y, and the chunks of a group run at once.
    if (x.buf == y.buf && x.offset < y.offset + y_bytes && y.offset < x.offset + x_bytes) {
        snprintf(err, err_len, "matvec: input and output overlap");
        return -1;
    }
    const uint32_t n_chunk = mv_multi(l.kernel, ncols, nrows, 2) ?(n_tok + MV_MULTI_MAX - 1) / MV_MULTI_MAX : 1;
    if (n_chunk == 1) return matvec_launch(b, t, &l, type, ncols, nrows, n_tok, row_bytes, w, x, y, err, err_len);
    const int own_group = !magma_batch_in_group(b);
    if (own_group) magma_batch_concurrent(b, 1);
    int rc = 0;
    for (uint32_t c = 0, first = 0; rc == 0 && c < n_chunk; c++) {
        const uint32_t n = n_tok / n_chunk + (c < n_tok % n_chunk);
        const magma_arg xc = {x.buf, x.offset + (uint64_t)first * ncols * sizeof(float)},
                        yc = {y.buf, y.offset + (uint64_t)first * nrows * sizeof(float)};
        rc = matvec_launch(b, t, &l, type, ncols, nrows, n, row_bytes, w, xc, yc, err, err_len);
        first += n;
    }
    if (own_group) magma_batch_concurrent(b, 0);
    return rc;
}

// The gathered gate and up with their SwiGLU in one launch (kernel_mul_mv_id_swiglu, iq_rows.metal):
// whole rows only, the gate's in the first half of the simdgroups and the same rows of the up in the
// second half, their sums passed through the threadgroup memory of the types' tables.
static const char *id_swiglu_kernel(uint32_t gtype, uint32_t utype) {
    const id_rows *g = id_rows_of(gtype), *u = id_rows_of(utype);
    return g && u ? g->swiglu[u - ID_ROWS] : NULL;
}

int magma_k_matvec_id_swiglu_has(uint32_t gtype, uint32_t utype, uint32_t ncols, uint32_t nrows) {
    if (!id_swiglu_kernel(gtype, utype) || ncols == 0 || ncols % 256 || nrows == 0) return 0;
    const mv_launch l = launch_id(mv_type_of(gtype), ncols);
    return l.nrep == 1 && nrows % l.rows_per_group == 0;
}

// The dense gate and up with their SwiGLU in one launch: Q8_0 rows that
// launch_of runs on kernel_mul_mv_q8_0_f32 with the type's own rows a threadgroup, whole
// threadgroups only.
#define MV_SWIGLU_KERNEL "kernel_mul_mv_q8_0_swiglu_f32"
int magma_k_matvec_swiglu_has(uint32_t type, uint32_t ncols, uint32_t nrows) {
    const mv_type *t = mv_type_of(type);
    if (!t || type != MAGMA_T_Q8_0 || ncols == 0 || ncols % t->qk) return 0;
    const mv_launch l = launch_of(t, ncols, nrows, 1);
    return strcmp(l.kernel, t->kernel) == 0 && l.nrep == 1 && l.nr0 == N_R0_Q8_0 && l.rows_per_group == N_R0_Q8_0 &&
           nrows % l.rows_per_group == 0;
}

int magma_k_matvec_swiglu(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, magma_arg w, magma_arg w_b,
                        magma_arg x, magma_arg y, char *err, size_t err_len) {
    const mv_type *t;
    mv_launch l;
    uint64_t row_bytes, read_bytes;
    if (mv_shape(type, ncols, nrows, 0, 1, &t, &l, &row_bytes, &read_bytes, err, err_len) != 0) return -1;
    if (!magma_k_matvec_swiglu_has(type, ncols, nrows)) {
        snprintf(err, err_len, "matvec_swiglu: no fused launch for type %u, %u x %u", type, nrows, ncols);
        return -1;
    }
    const uint64_t x_len = (uint64_t)ncols * sizeof(float), y_len = (uint64_t)nrows * sizeof(float);
    if (!fits(w, read_bytes, "matvec_swiglu gate", err, err_len) || !fits(w_b, read_bytes, "matvec_swiglu up", err, err_len) ||
        !fits(x, x_len, "matvec_swiglu input", err, err_len) || !fits(y, y_len, "matvec_swiglu output", err, err_len))
        return -1;
    // Other threadgroups still read the vector while one writes its rows.
    if (overlaps(y, y_len, x, x_len)) {
        snprintf(err, err_len, "matvec_swiglu: input and output overlap");
        return -1;
    }
    const ggml_metal_kargs_mul_mv args = mv_args(type, ncols, nrows, 1, row_bytes, &l);
    magma_fc fc[MV_N_FC];
    mv_constants(&l, fc);
    const magma_arg bufs[] = {w, w_b, x, y};
    const magma_dispatch d = {
        .kernel = MV_SWIGLU_KERNEL,
        .fc = fc,
        .n_fc = MV_N_FC,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 4,
        .grid = {nrows / l.rows_per_group, 1, 1},
        .group = {32, (uint32_t)l.nsg, 1},
        .shmem = 2 * t->smem,
    };
    return magma_batch_add(b, &d, err, err_len);
}

_Static_assert(MAGMA_MOE_RUN == MAGMA_MATVEC_MAX_TOK, "a run holds a step's tokens");
static const uint32_t moe_run_width[MAGMA_MOE_CLASSES] = {1, 2, 3, 4, 6, 8};  // the inputs of a class's kernels

int magma_k_moe_runs_has(uint32_t type, uint32_t ncols, uint32_t nrows) {
    return type == MAGMA_T_IQ2_XS && ncols > 0 && ncols % 256 == 0 && nrows > 0 && nrows % MAGMA_MOE_ROWS == 0;
}

uint64_t magma_k_moe_runs_bytes(void) { return sizeof(magma_moe_runs) + MAGMA_MOE_IDS * sizeof(magma_moe_run); }

int magma_k_moe_runs(magma_batch *b, uint32_t type, uint32_t n_embd, uint32_t n_ff, uint32_t n_expert, uint32_t n_used,
                     uint32_t n_tok, magma_arg ids, magma_arg runs, char *err, size_t err_len) {
    const int exl3 = type == MAGMA_T_EXL3;
    if ((exl3 ? n_embd == 0 || n_ff == 0 || n_embd % MAGMA_EXL3_ROWS || n_ff % MAGMA_EXL3_ROWS
              : !magma_k_moe_runs_has(type, n_embd, n_ff) || !magma_k_moe_runs_has(type, n_ff, n_embd)) ||
        n_expert == 0 || n_expert > 1024 || n_used == 0 || n_used > MAGMA_MOE_IDS || n_tok == 0 ||
        n_tok > MAGMA_MATVEC_MAX_TOK || n_tok * n_used > MAGMA_MOE_IDS) {
        snprintf(err, err_len, "expert runs: type %u, %u by %u, %u of %u experts for %u tokens", type, n_embd, n_ff, n_used,
                 n_expert, n_tok);
        return -1;
    }
    if (!fits(ids, (uint64_t)n_tok * n_used * sizeof(int32_t), "expert runs ids", err, err_len) ||
        !fits(runs, magma_k_moe_runs_bytes(), "expert runs", err, err_len))
        return -1;
    // The rows a threadgroup of the runs of one pair takes: for IQ2_XS the matvec_id launches'.
    const uint32_t rows_gu = exl3 ? MAGMA_EXL3_ROWS : launch_id(mv_type_of(type), n_embd).rows_per_group / 2,
                   rows_down = exl3 ? MAGMA_EXL3_ROWS : launch_id(mv_type_of(type), n_ff).rows_per_group;
    const magma_kargs_moe_runs args = {
        .n_tok = (int32_t)n_tok,
        .n_used = (int32_t)n_used,
        .n_expert = (int32_t)n_expert,
        .groups = {{(int32_t)(n_ff / rows_gu), (int32_t)(n_ff / MAGMA_MOE_ROWS)},
                   {(int32_t)(n_embd / rows_down), (int32_t)(n_embd / MAGMA_MOE_ROWS)}},
    };
    const magma_arg bufs[] = {ids, runs, {runs.buf, runs.offset + sizeof(magma_moe_runs)}};
    const magma_dispatch d = {
        .kernel = "moe_runs",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {1, 1, 1},
        .group = {MAGMA_MOE_IDS, 1, 1},
        .shmem = MAGMA_MOE_IDS * 6,  // moe_runs_scratch
    };
    return magma_batch_add(b, &d, err, err_len);
}

// magma_k_matvec_id's launch, or with w_b and y_b magma_k_matvec_id_pair's: the pair kernel computes
// w's product into y and w_b's into y_b, the same slots and inputs, in one launch of twice the grid.
// With w_b and utype, magma_k_matvec_id_swiglu's: silu(w's product) times w_b's, of type *utype and
// u_bytes an expert, into y, the grid of one product with a threadgroup's rows those of half its simdgroups.
// With runs, a launch a class of magma_k_moe_runs' list in the place of the one.
static int matvec_id(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                     uint64_t expert_bytes, uint32_t n_ids, uint32_t n_tok, int shared_x, magma_arg w,
                     const magma_arg *w_b, const uint32_t *utype, uint64_t u_bytes, magma_arg x, magma_arg ids,
                     magma_arg slots, uint32_t n_table, magma_arg y, const magma_arg *y_b, const magma_arg *runs,
                     char *err, size_t err_len) {
    const mv_type *t;
    mv_launch l;
    uint64_t row_bytes, read_bytes;
    if (mv_shape(type, ncols, nrows, 1, n_tok, &t, &l, &row_bytes, &read_bytes, err, err_len) != 0) return -1;
    const id_rows *rows = id_rows_of(type), *rows_u = utype ? id_rows_of(*utype) : NULL;
    const int swiglu = utype != NULL, pair = w_b != NULL && !swiglu;
    const char *kernel = swiglu ? id_swiglu_kernel(type, *utype)
                         : rows ? (pair ? rows->pair : rows->kernel)
                                : (pair ? t->kernel_id_pair : t->kernel_id);
    if ((swiglu ? !w_b || y_b : pair != (y_b != NULL)) || !kernel) {
        snprintf(err, err_len, "matvec_id: type %u has no gathered %s kernel", type,
                 swiglu ? "swiglu" : pair ? "pair" : "single");
        return -1;
    }
    uint32_t shmem = rows ? rows->smem : t->smem;
    // The swiglu kernel's threadgroup takes nr0 rows of each matrix, whole single-kernel groups only
    // (magma_k_matvec_id_swiglu_has), so its reads stay within the bounds below. An up of another type
    // is read as packed rows and slots.
    if (swiglu) {
        if (!magma_k_matvec_id_swiglu_has(type, *utype, ncols, nrows)) {
            snprintf(err, err_len, "matvec_id: swiglu kernel on %u x %u of types %u and %u", nrows, ncols, type, *utype);
            return -1;
        }
        uint32_t u_block, u_block_bytes;
        magma_type_block(*utype, &u_block, &u_block_bytes);  // a type of ID_ROWS
        const uint64_t u_packed = (uint64_t)nrows * (ncols / u_block) * u_block_bytes;
        uint64_t u_all;
        if (*utype == type ? u_bytes != expert_bytes : u_bytes != u_packed) {
            snprintf(err, err_len, "matvec_id: swiglu up of %llu bytes an expert", (unsigned long long)u_bytes);
            return -1;
        }
        if (__builtin_mul_overflow((uint64_t)n_slot, u_bytes, &u_all)) {
            snprintf(err, err_len, "matvec_id: swiglu up of %u slots overflows", n_slot);
            return -1;
        }
        if (*utype != type && !fits(*w_b, u_all, "matvec_id swiglu up", err, err_len)) return -1;
        if (*utype != type) shmem += rows_u->smem;
        else if (type == MAGMA_T_IQ2_S) shmem = IQR_SMEM_IQ2_S_BOTH;
        if (shmem < N_SG_IQR * N_R0_IQR * sizeof(float)) shmem = N_SG_IQR * N_R0_IQR * sizeof(float);  // the sums
        l.rows_per_group /= 2;
    }
    // Each slot's matrix starts on a block boundary and the last one's group stays in the buffer.
    if (n_slot == 0 || n_slot > INT32_MAX || n_table == 0 || n_ids == 0 || n_ids > 1024 || n_tok == 0 ||
        n_tok > MAGMA_MATVEC_MAX_TOK || expert_bytes < nrows * row_bytes || expert_bytes % row_bytes) {
        snprintf(err, err_len,
                 "matvec_id: %u slots of %llu bytes (%u rows of %llu) with %u ids for %u tokens into %u entries",
                 n_slot, (unsigned long long)expert_bytes, nrows, (unsigned long long)row_bytes, n_ids, n_tok,
                 n_table);
        return -1;
    }
    uint64_t w_bytes;
    if (__builtin_mul_overflow((uint64_t)(n_slot - 1), expert_bytes, &w_bytes) ||
        __builtin_add_overflow(w_bytes, read_bytes, &w_bytes)) {
        snprintf(err, err_len, "matvec_id: %u slots of %llu bytes overflow", n_slot, (unsigned long long)expert_bytes);
        return -1;
    }
    const uint64_t n_x = shared_x ? 1 : n_ids;  // input vectors per token
    if (!fits(w, w_bytes, "matvec_id weights", err, err_len) ||
        !fits(x, n_tok * n_x * ncols * sizeof(float), "matvec_id input", err, err_len) ||
        !fits(ids, (uint64_t)n_tok * n_ids * sizeof(int32_t), "matvec_id ids", err, err_len) ||
        !fits(slots, (uint64_t)n_table * sizeof(int32_t), "matvec_id slot table", err, err_len) ||
        !fits(y, (uint64_t)n_tok * n_ids * nrows * sizeof(float), "matvec_id output", err, err_len) ||
        (w_b && (!swiglu || *utype == type) && !fits(*w_b, w_bytes, "matvec_id second weights", err, err_len)) ||
        (pair && !fits(*y_b, (uint64_t)n_tok * n_ids * nrows * sizeof(float), "matvec_id second output", err,
                       err_len)))
        return -1;
    // kernel_mul_mv_id takes grid z as token * nei0 + slot: token t's ids at t * nbi1, its inputs at
    // t * nb12 and its results at t * ne1 * ne0 floats. The pair kernel takes z * 2 + (0 for w, 1 for
    // w_b).
    const ggml_metal_kargs_mul_mv_id args = {
        .nei0 = (int32_t)n_ids,
        .nei1 = (int32_t)n_tok,
        .nbi1 = (uint64_t)n_ids * sizeof(int32_t),
        .ne00 = (int32_t)ncols,
        .ne01 = (int32_t)nrows,
        .ne02 = (int32_t)n_slot,  // the kernel's bound on a slot
        .nb00 = row_bytes / (ncols / t->qk),  // block bytes
        .nb01 = row_bytes,
        .nb02 = expert_bytes,
        .ne10 = (int32_t)ncols,
        .ne11 = (int32_t)n_x,
        .ne12 = (int32_t)n_tok,
        .ne13 = 1,
        .nb10 = sizeof(float),
        .nb11 = (uint64_t)ncols * sizeof(float),
        .nb12 = n_x * ncols * sizeof(float),
        .ne0 = (int32_t)nrows,
        .ne1 = (int32_t)n_ids,
        .nb1 = (uint64_t)nrows * sizeof(float),
        .nr0 = l.nr0,
    };
    magma_fc fc[MV_N_FC];
    mv_constants(&l, fc);
    const magma_arg bufs[] = {w, x, y, ids, slots, w_b ? *w_b : w, pair ? *y_b : y};
    const magma_dispatch d = {
        .kernel = kernel,
        .fc = fc,
        .n_fc = MV_N_FC,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = pair ? 7 : swiglu ? 6 : 5,
        .grid = {(nrows + l.rows_per_group - 1) / l.rows_per_group, 1, (pair ? 2 : 1) * n_tok * n_ids},
        .group = {32, (uint32_t)l.nsg, 1},
        .shmem = shmem,
    };
    if (!runs) return magma_batch_add(b, &d, err, err_len);
    // Guard: the shared kernels take one format, whole threadgroups and, as the list, the pairs of one step.
    if (pair || swiglu != shared_x || !magma_k_moe_runs_has(type, ncols, nrows) || (swiglu && *utype != type) ||
        n_tok * n_ids > MAGMA_MOE_IDS) {
        snprintf(err, err_len, "matvec_id: no launch by runs of type %u, %u x %u, %u ids", type, nrows, ncols,
                 n_tok * n_ids);
        return -1;
    }
    if (!fits(*runs, magma_k_moe_runs_bytes(), "matvec_id runs", err, err_len)) return -1;
    static const char *const names[2][MAGMA_MOE_CLASSES] = {
        {"moe_sh_mv_iq2_xs_1", "moe_sh_mv_iq2_xs_2", "moe_sh_mv_iq2_xs_3", "moe_sh_mv_iq2_xs_4", "moe_sh_mv_iq2_xs_6",
         "moe_sh_mv_iq2_xs_8"},
        {"moe_sh_swiglu_iq2_xs_1", "moe_sh_swiglu_iq2_xs_2", "moe_sh_swiglu_iq2_xs_3", "moe_sh_swiglu_iq2_xs_4",
         "moe_sh_swiglu_iq2_xs_6", "moe_sh_swiglu_iq2_xs_8"}};
    magma_kargs_moe_shared shared = {
        .ncols = (int32_t)ncols,
        .nrows = (int32_t)nrows,
        .n_used = (int32_t)n_ids,
        .n_slot = (int32_t)n_slot,
        .expert_bytes = expert_bytes,
    };
    const magma_arg entries = {runs->buf, runs->offset + sizeof(magma_moe_runs)};
    const magma_arg one[] = {w, x, y, ids, slots, w_b ? *w_b : entries, entries},
                    more_sw[] = {w, w_b ? *w_b : w, x, slots, y, *runs, entries}, more[] = {w, x, slots, y, *runs, entries};
    int rc = 0;
    magma_batch_concurrent(b, 1);
    // The widest first: its threadgroups are the longest, and one that starts last keeps the rest waiting.
    for (uint32_t left = MAGMA_MOE_CLASS(n_tok) + 1; left > 0 && !rc; left--) {
        const uint32_t c = left - 1;
        const magma_arg grid = {runs->buf, runs->offset + offsetof(magma_moe_runs, grid) +
                                               ((swiglu ? 0 : MAGMA_MOE_CLASSES) + c) * 3 * sizeof(uint32_t)};
        magma_dispatch dc = d;
        dc.kernel = names[swiglu][c], dc.indirect = &grid, dc.n_args = swiglu ? 7 : 6;
        dc.args = one;
        dc.grid[0] = nrows / l.rows_per_group, dc.grid[1] = n_tok * n_ids, dc.grid[2] = 1;
        if (c > 0) {
            shared.cls = (int32_t)c;
            dc.consts = &shared, dc.consts_len = sizeof shared;
            dc.args = swiglu ? more_sw : more;
            dc.n_fc = 0;
            dc.grid[0] = nrows / MAGMA_MOE_ROWS;
            dc.group[1] = 8;
            dc.shmem = MAGMA_MOE_TABLES + (swiglu ? 2 : 1) * moe_run_width[c] * MAGMA_MOE_ROWS * (uint32_t)sizeof(float);
        }
        rc = magma_batch_add(b, &dc, err, err_len);
    }
    magma_batch_concurrent(b, 0);
    return rc;
}

int magma_k_matvec_id(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                    uint64_t expert_bytes, uint32_t n_ids, uint32_t n_tok, int shared_x, magma_arg w, magma_arg x,
                    magma_arg ids, magma_arg slots, uint32_t n_table, magma_arg y, char *err, size_t err_len) {
    return matvec_id(b, type, ncols, nrows, n_slot, expert_bytes, n_ids, n_tok, shared_x, w, NULL, NULL, 0, x, ids,
                     slots, n_table, y, NULL, NULL, err, err_len);
}

int magma_k_matvec_id_pair(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                         uint64_t expert_bytes, uint32_t n_ids, uint32_t n_tok, magma_arg w, magma_arg w_b, magma_arg x,
                         magma_arg ids, magma_arg slots, uint32_t n_table, magma_arg y, magma_arg y_b, char *err,
                         size_t err_len) {
    const mv_type *t = mv_type_of(type);
    if (!t || (!t->kernel_id_pair && !id_rows_of(type)))  // two launches, or magma_k_matvec_id's error for the type
        return magma_k_matvec_id(b, type, ncols, nrows, n_slot, expert_bytes, n_ids, n_tok, 1, w, x, ids, slots,
                               n_table, y, err, err_len) ||
                       magma_k_matvec_id(b, type, ncols, nrows, n_slot, expert_bytes, n_ids, n_tok, 1, w_b, x, ids,
                                       slots, n_table, y_b, err, err_len)
                   ? -1
                   : 0;
    return matvec_id(b, type, ncols, nrows, n_slot, expert_bytes, n_ids, n_tok, 1, w, &w_b, NULL, 0, x, ids, slots,
                     n_table, y, &y_b, NULL, err, err_len);
}

int magma_k_matvec_id_swiglu(magma_batch *b, uint32_t gtype, uint32_t utype, uint32_t ncols, uint32_t nrows,
                           uint32_t n_slot, uint64_t g_bytes, uint64_t u_bytes, uint32_t n_ids, uint32_t n_tok,
                           magma_arg wg, magma_arg wu, magma_arg x, magma_arg ids, magma_arg slots, uint32_t n_table,
                           magma_arg y, char *err, size_t err_len) {
    return matvec_id(b, gtype, ncols, nrows, n_slot, g_bytes, n_ids, n_tok, 1, wg, &wu, &utype, u_bytes, x, ids, slots,
                     n_table, y, NULL, NULL, err, err_len);
}

int magma_k_matvec_id_runs(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                           uint64_t expert_bytes, uint32_t n_ids, uint32_t n_tok, magma_arg w, const magma_arg *wu,
                           magma_arg x, magma_arg ids, magma_arg runs, magma_arg slots, uint32_t n_table, magma_arg y,
                           char *err, size_t err_len) {
    return matvec_id(b, type, ncols, nrows, n_slot, expert_bytes, n_ids, n_tok, wu != NULL, w, wu, wu ? &type : NULL,
                     expert_bytes, x, ids, slots, n_table, y, NULL, &runs, err, err_len);
}

// The matrix-matrix kernels' tile: 64 matrix rows by 32 token vectors (or 32 entries of one
// expert), four simdgroups, as ggml_metal_library_get_pipeline_mul_mm and _mul_mm_id set them on a
// GPU without the tensor API (the M1 Pro).
#define MM_NR0 64
#define MM_NR1 32
#define MM_NSG 4
// The map0 built, by experts per token: 1 to 8, the models' 8 and the fewer of --experts.
// The gathered product takes the count as an argument, map0 as a template parameter.
static const char *const mm_id_map0[] = {
    NULL,
    "kernel_mul_mm_id_map0_ne20_1",
    "kernel_mul_mm_id_map0_ne20_2",
    "kernel_mul_mm_id_map0_ne20_3",
    "kernel_mul_mm_id_map0_ne20_4",
    "kernel_mul_mm_id_map0_ne20_5",
    "kernel_mul_mm_id_map0_ne20_6",
    "kernel_mul_mm_id_map0_ne20_7",
    "kernel_mul_mm_id_map0_ne20_8",
};
static const char *const mm_id_map0_count[] = {
    NULL,
    "kernel_mul_mm_id_map0_count_ne20_1",
    "kernel_mul_mm_id_map0_count_ne20_2",
    "kernel_mul_mm_id_map0_count_ne20_3",
    "kernel_mul_mm_id_map0_count_ne20_4",
    "kernel_mul_mm_id_map0_count_ne20_5",
    "kernel_mul_mm_id_map0_count_ne20_6",
    "kernel_mul_mm_id_map0_count_ne20_7",
    "kernel_mul_mm_id_map0_count_ne20_8",
};
#define MM_ID_MAX_USED (sizeof mm_id_map0 / sizeof mm_id_map0[0] - 1)
_Static_assert(sizeof mm_id_map0 == sizeof mm_id_map0_count, "a counting map0 for every map0");
// Tokens a threadgroup of kernel_mul_mm_id_map0 and its counting kernel, as in ggml_mm.metal.
#define MM_ID_MAP_CHUNK 128

// Checks a matrix of nrows rows of ncols values of `type` for the matrix-matrix kernels and gives
// its row bytes. Rows are a multiple of 32 values, so the kernels take no bounds checks on the
// input (FC_mul_mm_bc_inp off, as upstream for these rows); they read the matrix's rows only.
static int mm_shape(const char *what, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok,
                    const mv_type **t, uint64_t *row_bytes, char *err, size_t err_len) {
    uint32_t block, bytes;
    *t = mv_type_of(type);
    if (!*t || !magma_type_block(type, &block, &bytes)) {
        snprintf(err, err_len, "%s: type %u has no kernel", what, type);
        return -1;
    }
    if (ncols == 0 || nrows == 0 || n_tok == 0 || ncols % 32 || ncols % (*t)->qk || ncols > INT32_MAX ||
        nrows > INT32_MAX || n_tok > INT32_MAX) {
        snprintf(err, err_len, "%s: %u x %u by %u vectors (rows a multiple of 32 and of %u values)", what, nrows,
                 ncols, n_tok, (*t)->qk);
        return -1;
    }
    *row_bytes = (uint64_t)ncols / block * bytes;
    return 0;
}

// The checks and arguments of magma_k_matmul and magma_k_matmul8: 0 with *t and *args set, or -1
// with the reason in err.
static int mm_prepare(uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok, magma_arg w, magma_arg x,
                      magma_arg y, const mv_type **t, ggml_metal_kargs_mul_mm *args, char *err, size_t err_len) {
    uint64_t row_bytes;
    if (mm_shape("matmul", type, ncols, nrows, n_tok, t, &row_bytes, err, err_len) != 0) return -1;
    if (!fits(w, (uint64_t)nrows * row_bytes, "matmul weights", err, err_len) ||
        !fits(x, (uint64_t)n_tok * ncols * sizeof(float), "matmul input", err, err_len) ||
        !fits(y, (uint64_t)n_tok * nrows * sizeof(float), "matmul output", err, err_len))
        return -1;
    const uint64_t x_row = (uint64_t)ncols * sizeof(float);
    *args = (ggml_metal_kargs_mul_mm){
        .ne00 = (int32_t)ncols,
        .ne02 = 1,
        .nb01 = row_bytes,
        .nb02 = row_bytes * nrows,
        .nb03 = row_bytes * nrows,
        .ne12 = 1,
        .nb10 = sizeof(float),
        .nb11 = x_row,
        .nb12 = x_row * n_tok,
        .nb13 = x_row * n_tok,
        .ne0 = (int32_t)nrows,
        .ne1 = (int32_t)n_tok,
        .r2 = 1,
        .r3 = 1,
    };
    return 0;
}

// kernel_mul_mm64's tile (ggml_mm.metal): 64 matrix rows by 64 vectors, each of the four simdgroups
// 32 rows by 32 vectors; threadgroup memory for the 64 rows' and the 64 vectors' 32 staged values,
// or the 64 by 64 results of a partial tile. Every output equals kernel_mul_mm's bit for bit. The
// rows' 32 values take 72 halves each and a 32-half gap (ggml_mm.metal's MM_SA_LD, MM_SA_PAD).
#define MM64_NR1 64
#define MM64_SHMEM ((32 * 72 + 32) * 2 + 4096)
#define MM64_SHMEM_BC (64 * 64 * 4)
#define MM64_MIN_TOK 64  // fewer vectors leave the tile's second half idle

// The kernel_mul_mm64 instantiation of a kernel_mul_mm one, NULL for a kernel without one.
static const char *mm64_kernel(const char *mm) {
    static const char *const pairs[][2] = {
        {"kernel_mul_mm_f32_f32", "kernel_mul_mm64_f32_f32"},
        {"kernel_mul_mm_q8_0_f32", "kernel_mul_mm64_q8_0_f32"},
        {"kernel_mul_mm_q4_K_f32", "kernel_mul_mm64_q4_K_f32"},
        {"kernel_mul_mm_q5_K_f32", "kernel_mul_mm64_q5_K_f32"},
        {"kernel_mul_mm_q6_K_f32", "kernel_mul_mm64_q6_K_f32"},
        {"kernel_mul_mm_iq4_xs_f32", "kernel_mul_mm64_iq4_xs_f32"},
        {"kernel_mul_mm_bf16_f32", "kernel_mul_mm64_bf16_f32"},
        {"kernel_mul_mm_bf16_f32_as_f32", "kernel_mul_mm64_bf16_f32_as_f32"},
    };
    for (size_t i = 0; i < sizeof pairs / sizeof pairs[0]; i++) {
        if (strcmp(mm, pairs[i][0]) == 0) return pairs[i][1];
    }
    return NULL;
}

// A kernel_mul_mm64 launch of args over its first nrows rows: all, or whole tiles.
static int mm64_add(magma_batch *b, const char *kernel, const ggml_metal_kargs_mul_mm *args, uint32_t nrows, magma_arg w,
                    magma_arg x, magma_arg y, char *err, size_t err_len) {
    const uint32_t n_tok = (uint32_t)args->ne1;
    const magma_arg bufs[] = {w, x, y};
    const magma_dispatch d = {
        .kernel = kernel,
        .consts = args,
        .consts_len = sizeof *args,
        .args = bufs,
        .n_args = 3,
        .grid = {(n_tok + MM64_NR1 - 1) / MM64_NR1, (nrows + MM_NR0 - 1) / MM_NR0, 1},
        .group = {32, MM_NSG, 1},
        .shmem = nrows % MM_NR0 != 0 || n_tok % MM64_NR1 != 0 ? MM64_SHMEM_BC : MM64_SHMEM,
    };
    return magma_batch_add(b, &d, err, err_len);
}

// magma_k_matmul through the kernel named kernel, or type's own when NULL; tile64 lets it take the
// kernel's kernel_mul_mm64 twin from MM64_MIN_TOK vectors on.
static int matmul_with(magma_batch *b, uint32_t type, const char *kernel, int tile64, uint32_t ncols, uint32_t nrows,
                       uint32_t n_tok, magma_arg w, magma_arg x, magma_arg y, char *err, size_t err_len) {
    const mv_type *t;
    ggml_metal_kargs_mul_mm args;
    if (mm_prepare(type, ncols, nrows, n_tok, w, x, y, &t, &args, err, err_len) != 0) return -1;
    const char *mm = kernel ? kernel : t->kernel_mm;
    const char *mm64 = tile64 && n_tok >= MM64_MIN_TOK ? mm64_kernel(mm) : NULL;
    if (mm64) return mm64_add(b, mm64, &args, nrows, w, x, y, err, err_len);
    const int bc_out = nrows % MM_NR0 != 0 || n_tok % MM_NR1 != 0;
    const magma_fc fc[] = {
        {FC_MUL_MM + 0, MAGMA_FC_BOOL, 0},  // bc_inp: rows a multiple of 32
        {FC_MUL_MM + 1, MAGMA_FC_BOOL, bc_out},
        {FC_MUL_MM + 2, MAGMA_FC_SHORT, 1},  // ne12
        {FC_MUL_MM + 3, MAGMA_FC_SHORT, 1},  // ne13
        {FC_MUL_MM + 4, MAGMA_FC_SHORT, 1},  // r2
        {FC_MUL_MM + 5, MAGMA_FC_SHORT, 1},  // r3
    };
    const magma_arg bufs[] = {w, x, y};
    const magma_dispatch d = {
        .kernel = mm,
        .fc = fc,
        .n_fc = 6,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {(n_tok + MM_NR1 - 1) / MM_NR1, (nrows + MM_NR0 - 1) / MM_NR0, 1},
        .group = {32, MM_NSG, 1},
        .shmem = bc_out ? 8192 : 4096 + 2048,
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_matmul(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok, magma_arg w, magma_arg x,
                 magma_arg y, char *err, size_t err_len) {
    return matmul_with(b, type, NULL, 1, ncols, nrows, n_tok, w, x, y, err, err_len);
}

int magma_k_matmul32(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok, magma_arg w,
                     magma_arg x, magma_arg y, char *err, size_t err_len) {
    return matmul_with(b, type, NULL, 0, ncols, nrows, n_tok, w, x, y, err, err_len);
}

// The kernel that decodes a matrix of this type to halves (ggml_mm.metal), NULL for a type without one.
static const char *mm_unpack_kernel(uint32_t type) {
    switch (type) {
    case MAGMA_T_Q4_K: return "mm_unpack_q4_K";
    case MAGMA_T_Q5_K: return "mm_unpack_q5_K";
    case MAGMA_T_Q6_K: return "mm_unpack_q6_K";
    default: return NULL;
    }
}

int magma_k_matmul_halves_has(uint32_t type) { return mm_unpack_kernel(type) != NULL; }

#define MM_PIECE_ALIGN 128

// Takes bytes of the spare room from *at on: 1 with their argument in *piece, or 0 without room.
static int mm_piece(magma_arg spare, uint64_t spare_len, uint64_t bytes, uint64_t *at, magma_arg *piece) {
    if (*at > spare_len || bytes > spare_len - *at) return 0;
    *piece = (magma_arg){spare.buf, spare.offset + *at};
    *at += (bytes + MM_PIECE_ALIGN - 1) / MM_PIECE_ALIGN * MM_PIECE_ALIGN;
    return 1;
}

// One of the passes to halves, over grid_x by grid_y threads.
static int mm_half_pass(magma_batch *b, const char *kernel, const ggml_metal_kargs_mul_mm *args, uint32_t grid_x,
                        uint32_t grid_y, magma_arg from, magma_arg to, char *err, size_t err_len) {
    const magma_arg bufs[] = {from, to};
    const magma_dispatch d = {
        .kernel = kernel,
        .consts = args,
        .consts_len = sizeof *args,
        .args = bufs,
        .n_args = 2,
        .grid = {grid_x, grid_y, 1},
        .group = {32, 4, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

// mm_tail's tile (ggml_mm.metal): a matrix's last MM_TAIL_ROWS rows by 32 vectors, whose 32 staged
// values fill its threadgroup memory.
#define MM_TAIL_ROWS 8
#define MM_TAIL_NR1 32
#define MM_TAIL_SHMEM (32 * 32 * 2)

// The product of args over halves: whole tiles of MM_NR0 rows, and the rest in one of them or, when it is
// MM_TAIL_ROWS rows or fewer, in mm_tail's.
static int mm_half_product(magma_batch *b, const ggml_metal_kargs_mul_mm *args, int half_x, magma_arg w, magma_arg x,
                           magma_arg y, char *err, size_t err_len) {
    const uint32_t nrows = (uint32_t)args->ne0, rest = nrows % MM_NR0,
                   tail = nrows > MM_NR0 && rest <= MM_TAIL_ROWS ? rest : 0;
    const magma_arg bufs[] = {w, x, y};
    const magma_dispatch d = {
        .kernel = half_x ? "mm_tail_f16" : "mm_tail_f32",
        .consts = args,
        .consts_len = sizeof *args,
        .args = bufs,
        .n_args = 3,
        .grid = {((uint32_t)args->ne1 + MM_TAIL_NR1 - 1) / MM_TAIL_NR1, 1, 1},
        .group = {32, 1, 1},
        .shmem = MM_TAIL_SHMEM,
    };
    if (tail && magma_batch_add(b, &d, err, err_len) != 0) return -1;
    return mm64_add(b, half_x ? "kernel_mul_mm64_f16_f16" : "kernel_mul_mm64_f16_f32", args, nrows - tail, w, x, y, err,
                    err_len);
}

int magma_k_matmul_group(magma_batch *b, const magma_k_mm *p, uint32_t n, magma_arg spare, uint64_t spare_len, char *err,
                         size_t err_len) {
    ggml_metal_kargs_mul_mm args[MAGMA_K_MM_GROUP];
    magma_arg w[MAGMA_K_MM_GROUP], x[MAGMA_K_MM_GROUP];  // the halves, buf NULL for none
    if (n == 0 || n > MAGMA_K_MM_GROUP || magma_batch_in_group(b)) {
        snprintf(err, err_len, "matmul_group: %u products, 1 to %d, out of a concurrent group", n, MAGMA_K_MM_GROUP);
        return -1;
    }
    if (spare_len && !fits(spare, spare_len, "matmul_group spare room", err, err_len)) return -1;
    memset(w, 0, sizeof w);
    memset(x, 0, sizeof x);
    uint64_t at = 0;
    int rc = 0;
    magma_batch_concurrent(b, 1);
    for (uint32_t i = 0; i < n && !rc; i++) {
        const magma_k_mm *q = &p[i];
        const mv_type *t;
        const char *unpack = mm_unpack_kernel(q->type);
        if (mm_prepare(q->type, q->ncols, q->nrows, q->n_tok, q->w, q->x, q->y, &t, &args[i], err, err_len) != 0) {
            rc = -1;
            break;
        }
        const uint64_t in = (uint64_t)q->ncols * q->n_tok;
        if (overlaps(spare, spare_len, q->w, args[i].nb02) || overlaps(spare, spare_len, q->x, in * sizeof(float)) ||
            overlaps(spare, spare_len, q->y, (uint64_t)q->nrows * q->n_tok * sizeof(float))) {
            snprintf(err, err_len, "matmul_group: the spare room overlaps product %u", i);
            rc = -1;
            break;
        }
        if (!unpack || q->n_tok < MAGMA_K_MM_HALF_TOK ||
            !mm_piece(spare, spare_len, (uint64_t)q->nrows * q->ncols * sizeof(uint16_t), &at, &w[i]))
            continue;
        rc = mm_half_pass(b, unpack, &args[i], q->nrows, q->ncols / 16, q->w, w[i], err, err_len);
        for (uint32_t j = 0; j < i && !x[i].buf; j++)
            if (x[j].buf && p[j].x.buf == q->x.buf && p[j].x.offset == q->x.offset && p[j].ncols == q->ncols &&
                p[j].n_tok >= q->n_tok)
                x[i] = x[j];
        if (!rc && !x[i].buf && q->nrows >= MAGMA_K_MM_HALF_ROWS &&
            mm_piece(spare, spare_len, in * sizeof(uint16_t), &at, &x[i]))
            rc = mm_half_pass(b, "mm_halve", &args[i], q->ncols / 8, q->n_tok, q->x, x[i], err, err_len);
    }
    magma_batch_concurrent(b, 0);
    magma_batch_concurrent(b, 1);
    for (uint32_t i = 0; i < n && !rc; i++) {
        const magma_k_mm *q = &p[i];
        if (!w[i].buf) {
            rc = magma_k_matmul(b, q->type, q->ncols, q->nrows, q->n_tok, q->w, q->x, q->y, err, err_len);
            continue;
        }
        args[i].nb01 = (uint64_t)q->ncols * sizeof(uint16_t);
        args[i].nb02 = args[i].nb03 = args[i].nb01 * q->nrows;
        if (x[i].buf) {
            args[i].nb10 = sizeof(uint16_t);
            args[i].nb11 = (uint64_t)q->ncols * sizeof(uint16_t);
            args[i].nb12 = args[i].nb13 = args[i].nb11 * q->n_tok;
        }
        rc = mm_half_product(b, &args[i], x[i].buf != NULL, w[i], x[i].buf ? x[i] : q->x, q->y, err, err_len);
    }
    magma_batch_concurrent(b, 0);
    return rc ? -1 : 0;
}

int magma_k_matmul64_has(uint32_t type) {
    const mv_type *t = mv_type_of(type);
    return t && t->kernel_mm && mm64_kernel(t->kernel_mm) != NULL;
}

int magma_k_matmul_bf16_as_f32(magma_batch *b, uint32_t ncols, uint32_t nrows, uint32_t n_tok, magma_arg w,
                               magma_arg x, magma_arg y, char *err, size_t err_len) {
    return matmul_with(b, MAGMA_T_BF16, "kernel_mul_mm_bf16_f32_as_f32", 1, ncols, nrows, n_tok, w, x, y, err,
                       err_len);
}

// kernel_mul_mm8's tile (ggml_mm.metal): 64 matrix rows by 8 vectors, four simdgroups of 16 rows;
// threadgroup memory for the 64 rows' and the 8 vectors' 32 staged values, which also holds the
// 64 by 8 results of a partial tile.
#define MM8_NR1 8
#define MM8_SHMEM (4096 + 512)

// The type's kernel_mul_mm8 instantiation, NULL for a type without one.
static const char *mm8_kernel(uint32_t type) {
    switch (type) {
    case MAGMA_T_F32: return "kernel_mul_mm8_f32_f32";
    case MAGMA_T_Q8_0: return "kernel_mul_mm8_q8_0_f32";
    case MAGMA_T_Q4_K: return "kernel_mul_mm8_q4_K_f32";
    case MAGMA_T_Q5_K: return "kernel_mul_mm8_q5_K_f32";
    case MAGMA_T_Q6_K: return "kernel_mul_mm8_q6_K_f32";
    case MAGMA_T_IQ4_XS: return "kernel_mul_mm8_iq4_xs_f32";
    case MAGMA_T_BF16: return "kernel_mul_mm8_bf16_f32";
    default: return NULL;
    }
}

int magma_k_matmul8_has(uint32_t type) { return mm8_kernel(type) != NULL; }

int magma_k_matmul8(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok, magma_arg w,
                    magma_arg x, magma_arg y, char *err, size_t err_len) {
    const char *kernel = mm8_kernel(type);
    if (!kernel) {
        snprintf(err, err_len, "matmul8: type %u has no 8-vector kernel", type);
        return -1;
    }
    const mv_type *t;
    ggml_metal_kargs_mul_mm args;
    if (mm_prepare(type, ncols, nrows, n_tok, w, x, y, &t, &args, err, err_len) != 0) return -1;
    const magma_arg bufs[] = {w, x, y};
    const magma_dispatch d = {
        .kernel = kernel,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {(n_tok + MM8_NR1 - 1) / MM8_NR1, (nrows + MM_NR0 - 1) / MM_NR0, 1},
        .group = {32, MM_NSG, 1},
        .shmem = MM8_SHMEM,
    };
    return magma_batch_add(b, &d, err, err_len);
}

// The register tile (rtile.metal): 16 matrix rows (8 for a matrix of fewer than RT_FEW threadgroups
// of 16) by up to 8 vectors per threadgroup, its nsg simdgroups splitting the rows' blocks; RT_SG is
// the simdgroups a whole matrix aims at and RT_MIN_GROUPS the fewest groups of 32 values a simdgroup takes,
// so that its loop outweighs the final sum. Values from mvtime on Qwen4:
// RT_SG 512 against 1024 and 2048, RT_FEW 20 against 64, RT_MIN_GROUPS 8 against 4 and 16, all within
// 2% of the dense total.
// A matrix of fewer than RT_FEW tiles of 16 rows with ncols at least RT_LONG_K times its rows may
// be split along K too: MAGMA_K_RT_SPLIT groups a tile of 16 rows, RT_SPLIT_NSG
// simdgroups each, when its blocks give each simdgroup one. Qwen4's Q6_K 8192x260 at 8 vectors
// (mvtime, on builds without the final sum): 2.724 ms against 3.597 for 80 products; 8 rows a
// tile 2.902, 4 groups 2.970, 16 groups of 2 simdgroups 2.735, 16 simdgroups in one group 3.867.
// The partial sums are left to the consumer: a last group adding them in the kernel, behind device
// fences and a counter, cost back about 7 of the 10 us a call the split saved.
#define RT_MAX_NSG 32
#define RT_SG 512
#define RT_FEW 20
#define RT_MIN_GROUPS 8
#define RT_LONG_K 16
#define RT_SPLIT_NSG 4

// The type's kernel_mul_rt8 instantiation of 16 rows (rows8: of 8) and its block of values, NULL for
// a type without one.
static const char *rt_kernel(uint32_t type, int rows8, uint32_t *qk) {
    switch (type) {
    case MAGMA_T_Q4_K: *qk = 256; return rows8 ? "kernel_mul_rt8_q4_K_f32_r8" : "kernel_mul_rt8_q4_K_f32";
    case MAGMA_T_Q5_K: *qk = 256; return rows8 ? "kernel_mul_rt8_q5_K_f32_r8" : "kernel_mul_rt8_q5_K_f32";
    case MAGMA_T_Q6_K: *qk = 256; return rows8 ? "kernel_mul_rt8_q6_K_f32_r8" : "kernel_mul_rt8_q6_K_f32";
    case MAGMA_T_Q8_0: *qk = 32; return rows8 ? "kernel_mul_rt8_q8_0_f32_r8" : "kernel_mul_rt8_q8_0_f32";
    case MAGMA_T_BF16: *qk = 32; return rows8 ? "kernel_mul_rt8_bf16_f32_r8" : "kernel_mul_rt8_bf16_f32";
    case MAGMA_T_IQ4_XS: *qk = 256; return rows8 ? "kernel_mul_rt8_iq4_xs_f32_r8" : "kernel_mul_rt8_iq4_xs_f32";
    default: return NULL;
    }
}

// The simdgroups a group of a matrix of shape_tgs groups takes when its rows' blocks are not split
// across groups: doubled while the matrix stays within RT_SG and each keeps min_blocks.
static uint32_t rt_nsg(uint32_t shape_tgs, uint32_t blocks, uint32_t min_blocks, uint32_t max_threads) {
    uint32_t nsg = 1;
    while (nsg < RT_MAX_NSG && (nsg * 2) * 32 <= max_threads && (uint64_t)shape_tgs * nsg * 2 <= RT_SG &&
           blocks / (nsg * 2) >= min_blocks)
        nsg *= 2;
    return nsg;
}

// The tile's product of one vector (kernel_mul_rt1), the same bits as the tile's at
// about one multiply-add a weight; NULL for a type that keeps the tile at one vector (BF16, whose
// tile is a small share of a step). swiglu: the gate and up pair's.
static const char *rt1_kernel(uint32_t type, int swiglu) {
    switch (type) {
    case MAGMA_T_Q4_K: return swiglu ? "kernel_mul_rt1_swiglu_q4_K_f32" : "kernel_mul_rt1_q4_K_f32";
    case MAGMA_T_Q5_K: return swiglu ? "kernel_mul_rt1_swiglu_q5_K_f32" : "kernel_mul_rt1_q5_K_f32";
    case MAGMA_T_Q6_K: return swiglu ? "kernel_mul_rt1_swiglu_q6_K_f32" : "kernel_mul_rt1_q6_K_f32";
    case MAGMA_T_Q8_0: return swiglu ? "kernel_mul_rt1_swiglu_q8_0_f32" : "kernel_mul_rt1_q8_0_f32";
    case MAGMA_T_IQ4_XS: return swiglu ? NULL : "kernel_mul_rt1_iq4_xs_f32";
    default: return NULL;
    }
}

// The epilogues of the tile's and rt1's products: the plain rows; SwiGLU of a gate and an up
// (bufs: the gate, the up, the input, the output); hc_mixed of 4 streams' rows (bufs: the matrix,
// the input, the streams, the output), whose sets of 4 rows are channels, n = nrows / 4 of them.
enum { RT_EPI_PLAIN, RT_EPI_SWIGLU, RT_EPI_HC };

// A group takes nrs sets of 4 rows, each with the tile's nsg partial sums (a job a simdgroup, in
// turn when they outnumber the simdgroups the kernel holds), at least RT1_MIN_JOBS jobs; parts groups
// along K, each holding the group sums of its blocks (none for Q8_0; IQ4_XS's table of 256 values
// in their place). epi: the bufs as RT_EPI_*.
#define RT1_MIN_JOBS 4
static int rt1_add(magma_batch *b, const char *kernel, uint32_t type, uint32_t ncols, uint32_t nrows,
                   uint64_t row_bytes, uint32_t nsg, uint32_t parts, int epi, const magma_arg *bufs, char *err,
                   size_t err_len) {
    const int swiglu = epi == RT_EPI_SWIGLU;
    const uint32_t nrs = nsg >= RT1_MIN_JOBS ? 1 : RT1_MIN_JOBS / nsg, jobs = nsg * nrs;
    const uint32_t blocks = type == MAGMA_T_Q8_0 ? 0 : (ncols / 256 + parts - 1) / parts;
    const uint32_t n_sums = type == MAGMA_T_IQ4_XS ? 256 : blocks * 8 * (type == MAGMA_T_Q6_K ? 2 : 1);
    const uint32_t max_threads = magma_batch_max_threads(b, kernel, err, err_len);
    if (max_threads < 32) {
        if (max_threads) snprintf(err, err_len, "matmul_rt: %s holds %u threads per group", kernel, max_threads);
        return -1;
    }
    const uint32_t sgs = jobs < max_threads / 32 ? jobs : max_threads / 32;
    const magma_kargs_rt1 args = {.ne00 = (int32_t)ncols,
                                  .ne0 = (int32_t)nrows,
                                  .nb01 = row_bytes,
                                  .nsg = (int32_t)nsg,
                                  .ks = (int32_t)parts,
                                  .nrs = (int32_t)nrs};
    const magma_dispatch d = {
        .kernel = kernel,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = epi == RT_EPI_PLAIN ? 3 : 4,
        .grid = {(nrows + 4 * nrs - 1) / (4 * nrs), parts, 1},
        .group = {32 * sgs, 1, 1},
        .shmem = ((swiglu ? 2 : 1) * jobs * 4 + n_sums) * sizeof(float),
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_matmul_rt_has(uint32_t type) {
    uint32_t qk;
    return rt_kernel(type, 0, &qk) != NULL;
}

uint32_t magma_k_matmul_rt_parts(uint32_t type, uint32_t ncols, uint32_t shape_rows) {
    uint32_t qk;
    return rt_kernel(type, 0, &qk) && (shape_rows + 15) / 16 < RT_FEW && ncols / RT_LONG_K >= shape_rows &&
                   ncols / qk >= MAGMA_K_RT_SPLIT * RT_SPLIT_NSG
               ? MAGMA_K_RT_SPLIT
               : 1;
}

// The tile's launch of a matrix of shape_rows rows of ncols as parts partial sums: its kernel, rows
// a group and simdgroups, which set each row's sum order. 0, or -1 with err.
typedef struct {
    const char *kernel;
    uint32_t rows, nsg;
} rt_plan;

static int rt_plan_of(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t shape_rows, uint32_t parts,
                      rt_plan *p, char *err, size_t err_len) {
    uint32_t qk;
    if (!rt_kernel(type, 0, &qk)) {
        snprintf(err, err_len, "matmul_rt: type %u has no register tile", type);
        return -1;
    }
    // the kernel and its split depend on the whole matrix only, never on n_tok or the launch's rows:
    // a row's sum order is the same at every step size and in every slice of the matrix
    const uint32_t shape_parts = magma_k_matmul_rt_parts(type, ncols, shape_rows);
    if (parts != 1 && parts != shape_parts) {
        snprintf(err, err_len, "matmul_rt: a matrix of %u rows of %u splits into 1 or %u partial sums, not %u",
                 shape_rows, ncols, shape_parts, parts);
        return -1;
    }
    const int split = parts > 1;
    const int rows8 = (shape_rows + 15) / 16 < RT_FEW && !split;
    const uint32_t rows = rows8 ? 8 : 16;
    const char *kernel = rt_kernel(type, rows8, &qk);
    const uint32_t shape_tgs = (shape_rows + rows - 1) / rows, blocks = ncols / qk;
    const uint32_t min_blocks = (RT_MIN_GROUPS * 32 + qk - 1) / qk;
    const uint32_t max_threads = magma_batch_max_threads(b, kernel, err, err_len);
    if (max_threads < 32) {
        if (max_threads) snprintf(err, err_len, "matmul_rt: %s holds %u threads per group", kernel, max_threads);
        return -1;
    }
    uint32_t nsg = 1;
    if (split) {
        nsg = RT_SPLIT_NSG;
        if (nsg * 32 > max_threads) {
            snprintf(err, err_len, "matmul_rt: %s holds %u threads per group, a split takes %u", kernel, max_threads,
                     nsg * 32);
            return -1;
        }
    } else {
        nsg = rt_nsg(shape_tgs, blocks, min_blocks, max_threads);
    }
    *p = (rt_plan){.kernel = kernel, .rows = rows, .nsg = nsg};
    return 0;
}

int magma_k_matmul_rt(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t shape_rows,
                      uint32_t n_tok, uint32_t parts, magma_arg w, magma_arg x, magma_arg y, char *err,
                      size_t err_len) {
    if (nrows > shape_rows) {
        snprintf(err, err_len, "matmul_rt: %u rows of a matrix of %u", nrows, shape_rows);
        return -1;
    }
    rt_plan p;
    if (rt_plan_of(b, type, ncols, shape_rows, parts, &p, err, err_len) != 0) return -1;
    if (n_tok > MAGMA_K_RT_MAX_TOK) {
        snprintf(err, err_len, "matmul_rt: %u vectors, at most %d", n_tok, MAGMA_K_RT_MAX_TOK);
        return -1;
    }
    const mv_type *t;
    ggml_metal_kargs_mul_mm args;
    if (mm_prepare(type, ncols, nrows, n_tok, w, x, y, &t, &args, err, err_len) != 0 ||
        !fits(y, (uint64_t)parts * n_tok * nrows * sizeof(float), "matmul_rt's partial sums", err, err_len))
        return -1;
    const magma_arg bufs[] = {w, x, y};
    const char *one = n_tok == 1 ? rt1_kernel(type, 0) : NULL;
    if (one) return rt1_add(b, one, type, ncols, nrows, args.nb01, p.nsg, parts, RT_EPI_PLAIN, bufs, err, err_len);
    const magma_dispatch d = {
        .kernel = p.kernel,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {(nrows + p.rows - 1) / p.rows, parts, 1},
        .group = {32, p.nsg, 1},
        .shmem = p.nsg * p.rows * MAGMA_K_RT_MAX_TOK * sizeof(float),
    };
    return magma_batch_add(b, &d, err, err_len);
}

// kernel_mul_rt8_rows, the tile of 16 rows reading its rows through a list.
static const char *rt_rows_kernel(uint32_t type) {
    switch (type) {
    case MAGMA_T_Q4_K: return "kernel_mul_rt8_rows_q4_K_f32";
    case MAGMA_T_Q5_K: return "kernel_mul_rt8_rows_q5_K_f32";
    case MAGMA_T_Q6_K: return "kernel_mul_rt8_rows_q6_K_f32";
    case MAGMA_T_Q8_0: return "kernel_mul_rt8_rows_q8_0_f32";
    case MAGMA_T_BF16: return "kernel_mul_rt8_rows_bf16_f32";
    case MAGMA_T_IQ4_XS: return "kernel_mul_rt8_rows_iq4_xs_f32";
    default: return NULL;
    }
}

int magma_k_matmul_rt_rows_has(uint32_t type, uint32_t shape_rows) {
    return rt_rows_kernel(type) && (shape_rows + 15) / 16 >= RT_FEW;
}

int magma_k_matmul_rt_rows(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t n_rows, uint32_t shape_rows,
                           uint32_t n_tok, magma_arg w, magma_arg rows, magma_arg x, magma_arg y, char *err,
                           size_t err_len) {
    const char *kernel = rt_rows_kernel(type);
    if (!kernel) {
        snprintf(err, err_len, "matmul_rt_rows: type %u has no register tile over listed rows", type);
        return -1;
    }
    if (n_rows == 0 || n_rows > shape_rows || n_tok > MAGMA_K_RT_MAX_TOK) {
        snprintf(err, err_len, "matmul_rt_rows: %u rows of a matrix of %u by %u vectors, at most %d", n_rows,
                 shape_rows, n_tok, MAGMA_K_RT_MAX_TOK);
        return -1;
    }
    // the whole matrix's plan, so a listed row's sum is split as magma_k_matmul_rt splits it
    rt_plan p;
    if (rt_plan_of(b, type, ncols, shape_rows, 1, &p, err, err_len) != 0) return -1;
    if (p.rows != 16) {
        snprintf(err, err_len, "matmul_rt_rows: a matrix of %u rows takes the tile of 8 rows, which reads no list",
                 shape_rows);
        return -1;
    }
    const uint32_t max_threads = magma_batch_max_threads(b, kernel, err, err_len);
    if (max_threads < p.nsg * 32) {
        if (max_threads)
            snprintf(err, err_len, "matmul_rt_rows: %s holds %u threads per group, the matrix takes %u", kernel,
                     max_threads, p.nsg * 32);
        return -1;
    }
    const mv_type *t;
    ggml_metal_kargs_mul_mm args;
    if (mm_prepare(type, ncols, n_rows, n_tok, w, x, y, &t, &args, err, err_len) != 0 ||
        !fits(w, (uint64_t)shape_rows * args.nb01, "matmul_rt_rows weights", err, err_len) ||
        !fits(rows, (uint64_t)n_rows * sizeof(uint32_t), "matmul_rt_rows list", err, err_len))
        return -1;
    const magma_arg bufs[] = {w, x, rows, y};
    const magma_dispatch d = {
        .kernel = kernel,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 4,
        .grid = {(n_rows + p.rows - 1) / p.rows, 1, 1},
        .group = {32, p.nsg, 1},
        .shmem = p.nsg * p.rows * MAGMA_K_RT_MAX_TOK * sizeof(float),
    };
    return magma_batch_add(b, &d, err, err_len);
}

static const char *rt_swiglu_kernel(uint32_t type) {
    switch (type) {
    case MAGMA_T_Q4_K: return "kernel_mul_rt8_swiglu_q4_K_f32";
    case MAGMA_T_Q5_K: return "kernel_mul_rt8_swiglu_q5_K_f32";
    case MAGMA_T_Q6_K: return "kernel_mul_rt8_swiglu_q6_K_f32";
    case MAGMA_T_Q8_0: return "kernel_mul_rt8_swiglu_q8_0_f32";
    case MAGMA_T_BF16: return "kernel_mul_rt8_swiglu_bf16_f32";
    default: return NULL;
    }
}

int magma_k_matmul_rt_swiglu(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_tok,
                             magma_arg wg, magma_arg wu, magma_arg x, magma_arg y, char *err, size_t err_len) {
    const char *kernel = rt_swiglu_kernel(type);
    uint32_t qk;
    if (!kernel || !rt_kernel(type, 0, &qk)) {
        snprintf(err, err_len, "matmul_rt_swiglu: type %u has no register tile", type);
        return -1;
    }
    if (n_tok > MAGMA_K_RT_MAX_TOK) {
        snprintf(err, err_len, "matmul_rt_swiglu: %u vectors, at most %d", n_tok, MAGMA_K_RT_MAX_TOK);
        return -1;
    }
    const mv_type *t;
    ggml_metal_kargs_mul_mm args;
    if (mm_prepare(type, ncols, nrows, n_tok, wg, x, y, &t, &args, err, err_len) != 0 ||
        !fits(wu, (uint64_t)nrows * args.nb01, "matmul_rt_swiglu up weights", err, err_len))
        return -1;
    // a group reads 8 rows of each matrix, 16 in all, as the plain tile's 16-row group does
    const uint32_t tgs = (nrows + 7) / 8, blocks = ncols / qk, min_blocks = (RT_MIN_GROUPS * 32 + qk - 1) / qk;
    const uint32_t max_threads = magma_batch_max_threads(b, kernel, err, err_len);
    if (max_threads < 32) {
        if (max_threads) snprintf(err, err_len, "matmul_rt_swiglu: %s holds %u threads per group", kernel, max_threads);
        return -1;
    }
    const uint32_t nsg = rt_nsg(tgs, blocks, min_blocks, max_threads);
    const magma_arg bufs[] = {wg, wu, x, y};
    const char *one = n_tok == 1 ? rt1_kernel(type, 1) : NULL;
    if (one) return rt1_add(b, one, type, ncols, nrows, args.nb01, nsg, 1, RT_EPI_SWIGLU, bufs, err, err_len);
    const magma_dispatch d = {
        .kernel = kernel,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 4,
        .grid = {tgs, 1, 1},
        .group = {32, nsg, 1},
        .shmem = nsg * 16 * MAGMA_K_RT_MAX_TOK * sizeof(float),
    };
    return magma_batch_add(b, &d, err, err_len);
}

// The tiles of the gathered product: at most one full tile per 32 entries plus one partial tile per
// expert, never more than the entries (ggml_metal_op_mul_mat_id_max_tiles).
static uint64_t mm_id_max_tiles(uint32_t n_tok, uint32_t n_used, uint32_t n_expert) {
    const uint64_t n_rows = (uint64_t)n_used * n_tok;
    const uint64_t tiles = (n_rows + MM_NR1 - 1) / MM_NR1 + (n_expert < n_rows ? n_expert : n_rows) - 1;
    return n_rows < tiles ? n_rows : tiles;
}

// The map's threadgroups, a chunk of tokens each; one for no tokens, to write the empty tile list.
static uint32_t mm_id_map_chunks(uint32_t n_tok) {
    return n_tok > MM_ID_MAP_CHUNK ? (n_tok + MM_ID_MAP_CHUNK - 1) / MM_ID_MAP_CHUNK : 1;
}

// The scratch: the tile list (a count, then expert, first entry and rows per tile), padded to 16
// bytes (ggml_metal_op_mul_mat_id_extra_tpe); with more than one chunk, the map's entries a chunk
// and expert, padded to 16 bytes; then the entries grouped by expert, each group padded by one
// (_extra_ids), to the end. Gives the counts' offset in *counts_at and returns the entries'.
static uint64_t mm_id_entries_at(uint32_t n_tok, uint32_t n_used, uint32_t n_expert, uint64_t *counts_at) {
    const uint64_t tpe = (1 + 3 * mm_id_max_tiles(n_tok, n_used, n_expert)) * sizeof(uint32_t);
    const uint32_t chunks = mm_id_map_chunks(n_tok);
    const uint64_t counts = chunks > 1 ? (uint64_t)chunks * n_expert * sizeof(uint32_t) : 0;
    if (counts_at) *counts_at = (tpe + 15) / 16 * 16;
    return (tpe + 15) / 16 * 16 + (counts + 15) / 16 * 16;
}

uint64_t magma_k_matmul_id_scratch_bytes(uint32_t n_tok, uint32_t n_used, uint32_t n_expert) {
    return mm_id_entries_at(n_tok, n_used, n_expert, NULL) + ((uint64_t)n_used * n_tok + n_expert) * sizeof(int32_t);
}

int magma_k_matmul_id_map(magma_batch *b, uint32_t n_tok, uint32_t n_used, uint32_t n_expert, magma_arg ids,
                        magma_arg scratch, char *err, size_t err_len) {
    // map0 runs a thread per expert and token range in threadgroups of at most 1,024 threads; its
    // expert ids are 16-bit.
    if (n_used == 0 || n_used > MM_ID_MAX_USED || n_expert == 0 || n_expert > 1024 || n_tok > INT32_MAX / n_used) {
        snprintf(err, err_len, "matmul_id_map: %u of %u experts per token, %u tokens", n_used, n_expert, n_tok);
        return -1;
    }
    if (!fits(ids, (uint64_t)n_tok * n_used * sizeof(int32_t), "matmul_id ids", err, err_len) ||
        !fits(scratch, magma_k_matmul_id_scratch_bytes(n_tok, n_used, n_expert), "matmul_id scratch", err, err_len))
        return -1;
    uint64_t counts_at;
    const uint64_t entries_at = mm_id_entries_at(n_tok, n_used, n_expert, &counts_at);
    const uint32_t chunks = mm_id_map_chunks(n_tok);
    const magma_arg tpe = scratch, counts = {scratch.buf, scratch.offset + counts_at},
                    entries = {scratch.buf, scratch.offset + entries_at};
    // kernel_mul_mm_id_map0 reads only the ids' count and stride of its arguments; the input's
    // layout, which upstream also passes, is the product's.
    const ggml_metal_kargs_mul_mm_id_map0 map_args = {
        .ne21 = (int32_t)n_tok,
        .ne20 = (int32_t)n_used,
        .nb21 = (uint64_t)n_used * sizeof(int32_t),
    };
    const magma_fc map_fc[] = {{FC_MUL_MM + 7, MAGMA_FC_INT, (int32_t)n_expert}};
    // The map's layout: a thread an expert, the experts in whole simdgroups, times the token ranges
    // that fill 1,024 threads; a count a thread, a base an expert, the staged ids of a token a thread,
    // then two sums for each of up to 32 simdgroups (the counting kernel uses the first and third).
    const uint32_t map_ner = (n_expert + 31) / 32 * 32, map_threads = 1024 / map_ner * map_ner;
    const uint32_t map_smem =
        ((map_threads + map_ner) * sizeof(uint32_t) + (map_threads * n_used * sizeof(uint16_t) + 3) / 4 * 4 +
         64 * sizeof(uint32_t) + 15) / 16 * 16;
    if (chunks > 1) {
        // With one chunk the map counts its own entries and reads no counts.
        const magma_arg count_bufs[] = {ids, counts};
        const magma_dispatch count = {
            .kernel = mm_id_map0_count[n_used],
            .fc = map_fc,
            .n_fc = 1,
            .consts = &map_args,
            .consts_len = sizeof map_args,
            .args = count_bufs,
            .n_args = 2,
            .grid = {chunks, 1, 1},
            .group = {map_threads, 1, 1},
            .shmem = map_smem,
        };
        if (magma_batch_add(b, &count, err, err_len) != 0) return -1;
    }
    const magma_arg map_bufs[] = {ids, tpe, entries, counts};
    const magma_dispatch map = {
        .kernel = mm_id_map0[n_used],
        .fc = map_fc,
        .n_fc = 1,
        .consts = &map_args,
        .consts_len = sizeof map_args,
        .args = map_bufs,
        .n_args = 4,
        .grid = {chunks, 1, 1},
        .group = {map_threads, 1, 1},
        .shmem = map_smem,
    };
    return magma_batch_add(b, &map, err, err_len);
}

// The checks and arguments of the gathered products, magma_k_matmul_id, _h and _swiglu (each w a
// pool of n_slot slots, x of x_size bytes a value, y of y_size): 0 with *t, *args and the scratch's
// tile list and entries set, or -1 with the reason in err.
static int mm_id_prepare(const char *what, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                         uint64_t expert_bytes, uint32_t n_tok, uint32_t n_used, uint32_t n_expert, int shared_x,
                         uint32_t x_size, uint32_t y_size, const magma_arg *w, uint32_t n_w, magma_arg x, magma_arg slots,
                         magma_arg scratch, magma_arg y,
                         const mv_type **t, ggml_metal_kargs_mul_mm_id *args, magma_arg *tpe, magma_arg *entries,
                         char *err, size_t err_len) {
    uint64_t row_bytes;
    if (mm_shape(what, type, ncols, nrows, n_tok, t, &row_bytes, err, err_len) != 0) return -1;
    if (!(*t)->kernel_mm_id) {
        snprintf(err, err_len, "%s: type %u has no gathered kernel", what, type);
        return -1;
    }
    // The grouping's bounds (magma_k_matmul_id_map), and the slots'.
    if (n_used == 0 || n_used > MM_ID_MAX_USED || n_expert == 0 || n_expert > 1024 || n_slot == 0 || n_slot > INT32_MAX ||
        expert_bytes < nrows * row_bytes || expert_bytes % row_bytes || n_tok > INT32_MAX / n_used) {
        snprintf(err, err_len, "%s: %u of %u experts per token, %u slots of %llu bytes (%u rows of %llu)", what,
                 n_used, n_expert, n_slot, (unsigned long long)expert_bytes, nrows, (unsigned long long)row_bytes);
        return -1;
    }
    uint64_t w_bytes;
    if (__builtin_mul_overflow((uint64_t)(n_slot - 1), expert_bytes, &w_bytes) ||
        __builtin_add_overflow(w_bytes, (uint64_t)nrows * row_bytes, &w_bytes)) {
        snprintf(err, err_len, "%s: %u slots of %llu bytes overflow", what, n_slot, (unsigned long long)expert_bytes);
        return -1;
    }
    for (uint32_t i = 0; i < n_w; i++)
        if (!fits(w[i], w_bytes, "matmul_id weights", err, err_len)) return -1;
    const uint64_t n_x = shared_x ? 1 : n_used;  // vectors per token: one for every expert, or one each
    if (!fits(x, (uint64_t)n_tok * n_x * ncols * x_size, "matmul_id input", err, err_len) ||
        !fits(slots, (uint64_t)n_expert * sizeof(int32_t), "matmul_id slot table", err, err_len) ||
        !fits(scratch, magma_k_matmul_id_scratch_bytes(n_tok, n_used, n_expert), "matmul_id scratch", err, err_len) ||
        !fits(y, (uint64_t)n_tok * n_used * nrows * y_size, "matmul_id output", err, err_len))
        return -1;
    *tpe = scratch;
    *entries = (magma_arg){scratch.buf, scratch.offset + mm_id_entries_at(n_tok, n_used, n_expert, NULL)};
    const uint64_t x_row = (uint64_t)ncols * x_size;
    *args = (ggml_metal_kargs_mul_mm_id){
        .ne00 = (int32_t)ncols,
        .ne02 = (int32_t)n_slot,  // the kernel's bound on a slot
        .nb01 = row_bytes,
        .nb02 = expert_bytes,
        .nb03 = 0,
        .ne11 = (int32_t)n_x,
        .nb10 = x_size,
        .nb11 = x_row,
        .nb12 = x_row * n_x,
        .nb13 = 0,
        .ne20 = (int32_t)n_used,
        .ne0 = (int32_t)nrows,
        .ne1 = (int32_t)n_used,
        .r2 = 1,
        .r3 = 1,
    };
    return 0;
}

// kernel_mul_mm_id (or its f16 variant) over the prepared args: one threadgroup per tile and 64
// rows, over magma_k_matmul_id_map's grouping. No zeroing pass: every id is an expert (the router
// writes no -1), so every (token, expert) row is written.
static int mm_id_add(magma_batch *b, const char *kernel, uint32_t n_tok, uint32_t n_used, uint32_t n_expert,
                     uint32_t nrows, const ggml_metal_kargs_mul_mm_id *args, magma_arg w, magma_arg x, magma_arg tpe,
                     magma_arg entries, magma_arg slots, magma_arg y, char *err, size_t err_len) {
    const magma_fc fc[] = {{FC_MUL_MM + 0, MAGMA_FC_BOOL, 0}};  // bc_inp: rows a multiple of 32
    const magma_arg bufs[] = {w, x, tpe, entries, slots, y};
    const magma_dispatch d = {
        .kernel = kernel,
        .fc = fc,
        .n_fc = 1,
        .consts = args,
        .consts_len = sizeof *args,
        .args = bufs,
        .n_args = 6,
        .grid = {(uint32_t)mm_id_max_tiles(n_tok, n_used, n_expert), (nrows + MM_NR0 - 1) / MM_NR0, 1},
        .group = {32, MM_NSG, 1},
        .shmem = 8192,
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_matmul_id(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                    uint64_t expert_bytes, uint32_t n_tok, uint32_t n_used, uint32_t n_expert, int shared_x,
                    magma_arg w, magma_arg x, magma_arg slots, magma_arg scratch, magma_arg y, char *err,
                    size_t err_len) {
    const mv_type *t;
    ggml_metal_kargs_mul_mm_id args;
    magma_arg tpe, entries;
    if (mm_id_prepare("matmul_id", type, ncols, nrows, n_slot, expert_bytes, n_tok, n_used, n_expert, shared_x,
                      sizeof(float), sizeof(float), &w, 1, x, slots, scratch, y, &t, &args, &tpe, &entries, err,
                      err_len) != 0)
        return -1;
    return mm_id_add(b, t->kernel_mm_id, n_tok, n_used, n_expert, nrows, &args, w, x, tpe, entries, slots, y, err,
                     err_len);
}

// The gathered products over an f16 input, by weight type (ggml_mm.metal): kernel_mul_mm_id's f16
// variant, and kernel_mul_mm_id_h's down kernel where built.
static const struct {
    uint32_t type;
    const char *kernel;
    const char *tile;  // NULL when not built
} MM_ID_H[] = {
    {MAGMA_T_IQ2_XS, "kernel_mul_mm_id_iq2_xs_f16", "kernel_mul_mm_id_h_iq2_xs"},
    {MAGMA_T_IQ3_XXS, "kernel_mul_mm_id_iq3_xxs_f16", "kernel_mul_mm_id_h_iq3_xxs"},
    {MAGMA_T_IQ3_S, "kernel_mul_mm_id_iq3_s_f16", "kernel_mul_mm_id_h_iq3_s"},
    {MAGMA_T_IQ2_XXS, "kernel_mul_mm_id_iq2_xxs_f16", "kernel_mul_mm_id_h_iq2_xxs"},
    {MAGMA_T_IQ2_S, "kernel_mul_mm_id_iq2_s_f16", "kernel_mul_mm_id_h_iq2_s"},
    {MAGMA_T_IQ1_S, "kernel_mul_mm_id_iq1_s_f16", "kernel_mul_mm_id_h_iq1_s"},
    {MAGMA_T_IQ1_M, "kernel_mul_mm_id_iq1_m_f16", "kernel_mul_mm_id_h_iq1_m"},
    {MAGMA_T_IQ4_XS, "kernel_mul_mm_id_iq4_xs_f16", "kernel_mul_mm_id_h_iq4_xs"},
    {MAGMA_T_Q4_0, "kernel_mul_mm_id_q4_0_f16", NULL},
    {MAGMA_T_Q4_K, "kernel_mul_mm_id_q4_K_f16", "kernel_mul_mm_id_h_q4_K"},
    {MAGMA_T_Q2_K, "kernel_mul_mm_id_q2_K_f16", "kernel_mul_mm_id_h_q2_K"},
};

// The down kernel's tile: MM_H_NSG simdgroups of 32 matrix rows, each staging 32 inputs of its rows
// (MM_GU_LD halves an input); the format's grid is the kernel's own threadgroup array.
#define MM_H_NSG  4  // MM_H_NSG in ggml_mm.metal
#define MM_H_ROWS (32 * MM_H_NSG)

static int mm_id_h_at(uint32_t type) {
    for (size_t i = 0; i < sizeof MM_ID_H / sizeof MM_ID_H[0]; i++)
        if (MM_ID_H[i].type == type) return (int)i;
    return -1;
}

int magma_k_matmul_id_h_has(uint32_t type) { return mm_id_h_at(type) >= 0; }

int magma_k_matmul_id_h(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t nrows, uint32_t n_slot,
                        uint64_t expert_bytes, uint32_t n_tok, uint32_t n_used, uint32_t n_expert, int shared_x,
                        magma_arg w, magma_arg xh, magma_arg slots, magma_arg scratch, magma_arg y, char *err,
                        size_t err_len) {
    const int at = mm_id_h_at(type);
    if (at < 0) {
        snprintf(err, err_len, "matmul_id_h: type %u has no f16 gathered kernel", type);
        return -1;
    }
    const mv_type *t;
    ggml_metal_kargs_mul_mm_id args;
    magma_arg tpe, entries;
    if (mm_id_prepare("matmul_id_h", type, ncols, nrows, n_slot, expert_bytes, n_tok, n_used, n_expert, shared_x,
                      sizeof(uint16_t), sizeof(float), &w, 1, xh, slots, scratch, y, &t, &args, &tpe, &entries, err,
                      err_len) != 0)
        return -1;
    // The down kernel reads whole blocks a row and has no partial tile of rows.
    if (!MM_ID_H[at].tile || nrows % MM_H_ROWS || ncols % t->qk)
        return mm_id_add(b, MM_ID_H[at].kernel, n_tok, n_used, n_expert, nrows, &args, w, xh, tpe, entries, slots, y,
                         err, err_len);
    const magma_arg bufs[] = {w, xh, tpe, entries, slots, y};
    const magma_dispatch d = {
        .kernel = MM_ID_H[at].tile,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 6,
        .grid = {(uint32_t)mm_id_max_tiles(n_tok, n_used, n_expert), nrows / MM_H_ROWS, 1},
        .group = {32, MM_H_NSG, 1},
        .shmem = MM_H_NSG * 32 * 40 * 2,
    };
    return magma_batch_add(b, &d, err, err_len);
}

// The fused gate and up kernels (ggml_mm.metal, kernel_mul_mm_id_swiglu): one for every gate and up
// pair of these weight types, MM_ID_SWIGLU[gate's index][up's index].
static const uint32_t MM_GU_TYPES[] = {MAGMA_T_IQ2_XS,  MAGMA_T_IQ2_S, MAGMA_T_IQ2_XXS, MAGMA_T_IQ3_S, MAGMA_T_IQ3_XXS,
                                       MAGMA_T_IQ4_XS, MAGMA_T_IQ1_S, MAGMA_T_IQ1_M,   MAGMA_T_Q2_K,  MAGMA_T_Q4_K};
#define MM_GU_N (sizeof MM_GU_TYPES / sizeof MM_GU_TYPES[0])
#define MM_GU_PAIR(g, u) "kernel_mul_mm_id_swiglu_" #g "_" #u
#define MM_GU_PAIRS(g)                                                                                        \
    {MM_GU_PAIR(g, iq2_xs), MM_GU_PAIR(g, iq2_s), MM_GU_PAIR(g, iq2_xxs), MM_GU_PAIR(g, iq3_s),               \
     MM_GU_PAIR(g, iq3_xxs), MM_GU_PAIR(g, iq4_xs), MM_GU_PAIR(g, iq1_s), MM_GU_PAIR(g, iq1_m),               \
     MM_GU_PAIR(g, q2_K), MM_GU_PAIR(g, q4_K)}
static const char *const MM_ID_SWIGLU[MM_GU_N][MM_GU_N] = {
    MM_GU_PAIRS(iq2_xs), MM_GU_PAIRS(iq2_s), MM_GU_PAIRS(iq2_xxs), MM_GU_PAIRS(iq3_s), MM_GU_PAIRS(iq3_xxs),
    MM_GU_PAIRS(iq4_xs), MM_GU_PAIRS(iq1_s), MM_GU_PAIRS(iq1_m),   MM_GU_PAIRS(q2_K),  MM_GU_PAIRS(q4_K)};

// The kernel's tile: 64 matrix rows a threadgroup of two pairs of simdgroups (MM_GU_THREADS), each
// simdgroup staging 32 inputs of its projection's 32 rows (MM_GU_LD halves an input); each pair's
// gate sums, 32 by 32 fp32, then cover the stages. The formats' grids (one when gate and up share
// it) are the kernel's own threadgroup arrays, outside this length.
#define MM_GU_ROWS  64
#define MM_GU_SHMEM (4 * 32 * 40 * 2)

static const char *mm_id_swiglu_kernel(uint32_t type_g, uint32_t type_u) {
    size_t g = 0, u = 0;
    while (g < MM_GU_N && MM_GU_TYPES[g] != type_g) g++;
    while (u < MM_GU_N && MM_GU_TYPES[u] != type_u) u++;
    return g < MM_GU_N && u < MM_GU_N ? MM_ID_SWIGLU[g][u] : NULL;
}

int magma_k_matmul_id_swiglu_has(uint32_t type_g, uint32_t type_u, uint32_t ncols, uint32_t nrows) {
    const mv_type *tg = mv_type_of(type_g), *tu = mv_type_of(type_u);
    return tg && tu && mm_id_swiglu_kernel(type_g, type_u) && nrows > 0 && nrows % MM_GU_ROWS == 0 && ncols > 0 &&
           ncols % tg->qk == 0 && ncols % tu->qk == 0;
}

int magma_k_matmul_id_swiglu(magma_batch *b, uint32_t type_g, uint32_t type_u, uint32_t ncols, uint32_t nrows,
                             uint32_t n_slot, uint64_t expert_bytes_g, uint64_t expert_bytes_u, uint32_t n_tok,
                             uint32_t n_used, uint32_t n_expert, magma_arg wg, magma_arg wu, magma_arg xh,
                             magma_arg slots, magma_arg scratch, magma_arg y, char *err, size_t err_len) {
    if (!magma_k_matmul_id_swiglu_has(type_g, type_u, ncols, nrows)) {
        snprintf(err, err_len, "matmul_id_swiglu: types %u and %u, %u x %u have no fused kernel", type_g, type_u,
                 nrows, ncols);
        return -1;
    }
    _Static_assert(MM_GU_SHMEM >= 2 * 32 * 32 * sizeof(float), "both pairs' gate sums fit the stages");
    const mv_type *t;
    ggml_metal_kargs_mul_mm_id args_u;
    magma_kargs_mul_mm_id_gu gu;
    magma_arg tpe, entries;
    // Each projection's own checks and strides; the up's other arguments are the gate's.
    if (mm_id_prepare("matmul_id_swiglu gate", type_g, ncols, nrows, n_slot, expert_bytes_g, n_tok, n_used, n_expert,
                      1, sizeof(uint16_t), sizeof(uint16_t), &wg, 1, xh, slots, scratch, y, &t, &gu.mm, &tpe, &entries,
                      err, err_len) != 0 ||
        mm_id_prepare("matmul_id_swiglu up", type_u, ncols, nrows, n_slot, expert_bytes_u, n_tok, n_used, n_expert, 1,
                      sizeof(uint16_t), sizeof(uint16_t), &wu, 1, xh, slots, scratch, y, &t, &args_u, &tpe, &entries,
                      err, err_len) != 0)
        return -1;
    gu.nb01u = args_u.nb01;
    gu.nb02u = args_u.nb02;
    const magma_arg bufs[] = {wg, wu, xh, tpe, entries, slots, y};
    const magma_dispatch d = {
        .kernel = mm_id_swiglu_kernel(type_g, type_u),
        .consts = &gu,
        .consts_len = sizeof gu,
        .args = bufs,
        .n_args = 7,
        .grid = {(uint32_t)mm_id_max_tiles(n_tok, n_used, n_expert), nrows / MM_GU_ROWS, 1},
        .group = {32, 4, 1},  // MM_GU_THREADS in ggml_mm.metal
        .shmem = MM_GU_SHMEM,
    };
    return magma_batch_add(b, &d, err, err_len);
}

// A norm kernel over `rows` rows of n values in groups of `group` contiguous rows, group_stride
// floats apart (magma_kargs_norm), `split` threadgroups per row (grid split x rows); the shapes are
// checked.
static int row_norm(magma_batch *b, const char *kernel, uint32_t n, uint32_t rows, uint32_t split, uint32_t group,
                    uint32_t group_stride, uint32_t w_rows, float eps, const magma_arg *bufs, uint32_t n_bufs, char *err,
                    size_t err_len) {
    const magma_kargs_norm args = {.n = (int32_t)n,
                                 .eps = eps,
                                 .group = (int32_t)group,
                                 .group_stride = (int32_t)group_stride,
                                 .w_rows = (int32_t)w_rows};
    const magma_dispatch d = {
        .kernel = kernel,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = n_bufs,
        .grid = {split, rows, 1},
        .group = {256, 1, 1},  // a multiple of 32, at most 32 simdgroups: one partial sum per lane
        .shmem = 32 * sizeof(float),
    };
    return magma_batch_add(b, &d, err, err_len);
}

// Below this many rows rms_norm_mul spreads each row over several threadgroups: Qwen4's 4
// hyper-connection branches would otherwise run on 4 of the M1 Pro's 16 GPU cores.
#define RMS_SPLIT_ROWS 16

int magma_k_rms_norm_rows(magma_batch *b, uint32_t n, uint32_t rows, uint32_t w_rows, float eps, magma_arg x, magma_arg w,
                        magma_arg y, char *err, size_t err_len) {
    if (n == 0 || rows == 0 || w_rows == 0 || n > INT32_MAX || rows > INT32_MAX || w_rows > rows) {
        snprintf(err, err_len, "rms_norm: %u rows of %u values, %u rows of weights", rows, n, w_rows);
        return -1;
    }
    if (!fits(x, (uint64_t)rows * n * sizeof(float), "rms_norm input", err, err_len) ||
        !fits(w, (uint64_t)w_rows * n * sizeof(float), "rms_norm weight", err, err_len) ||
        !fits(y, (uint64_t)rows * n * sizeof(float), "rms_norm output", err, err_len))
        return -1;
    // Few rows spread over more GPU cores: each row's threadgroups write slices of 512 values and
    // each reads the whole row for its sum, which a write into x would race.
    const uint64_t bytes = (uint64_t)rows * n * sizeof(float);
    const int overlap = x.buf == y.buf && x.offset < y.offset + bytes && y.offset < x.offset + bytes;
    const uint32_t split = rows < RMS_SPLIT_ROWS && !overlap ? (n + 511) / 512 : 1;
    const magma_arg bufs[] = {x, w, y};
    return row_norm(b, "rms_norm_mul", n, rows, split, rows, 0, w_rows, eps, bufs, 3, err, err_len);
}

int magma_k_rms_norm(magma_batch *b, uint32_t n, uint32_t rows, float eps, magma_arg x, magma_arg w, magma_arg y,
                   char *err, size_t err_len) {
    return magma_k_rms_norm_rows(b, n, rows, 1, eps, x, w, y, err, err_len);
}

int magma_k_rms_norm_gate(magma_batch *b, uint32_t n, uint32_t rows, float eps, int silu, magma_arg x, magma_arg w,
                        magma_arg g, magma_arg y, char *err, size_t err_len) {
    if (n == 0 || n > MAGMA_NORM_GATE_MAX || rows == 0 || rows > INT32_MAX / n) {
        snprintf(err, err_len, "rms_norm_gate: %u rows of %u values (at most %d)", rows, n, MAGMA_NORM_GATE_MAX);
        return -1;
    }
    const uint64_t bytes = (uint64_t)rows * n * sizeof(float);
    if (!fits(x, bytes, "rms_norm_gate input", err, err_len) ||
        !fits(w, (uint64_t)n * sizeof(float), "rms_norm_gate weight", err, err_len) ||
        !fits(g, bytes, "rms_norm_gate gate", err, err_len) || !fits(y, bytes, "rms_norm_gate output", err, err_len))
        return -1;
    const magma_kargs_norm_gate args = {.n = (int32_t)n, .eps = eps, .rows = (int32_t)rows};
    const magma_arg bufs[] = {x, w, g, y};
    const magma_dispatch d = {
        .kernel = silu ? "rms_norm_silu" : "rms_norm_sigmoid",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 4,
        .grid = {(rows + 7) / 8, 1, 1},
        .group = {256, 1, 1},  // 8 simdgroups, a row each
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_l2_norm(magma_batch *b, uint32_t n, uint32_t rows, uint32_t n_tok, uint32_t tok_stride, float eps, magma_arg x,
                  magma_arg y, char *err, size_t err_len) {
    // A token's rows must not overlap the next token's.
    if (n == 0 || rows == 0 || n_tok == 0 || n > INT32_MAX || (uint64_t)rows * n_tok > INT32_MAX ||
        tok_stride > INT32_MAX || (n_tok > 1 && tok_stride < (uint64_t)rows * n)) {
        snprintf(err, err_len, "l2_norm: %u tokens of %u rows of %u values, tokens %u values apart", n_tok, rows, n,
                 tok_stride);
        return -1;
    }
    const uint64_t bytes = ((uint64_t)(n_tok - 1) * tok_stride + (uint64_t)rows * n) * sizeof(float);
    if (!fits(x, bytes, "l2_norm input", err, err_len) || !fits(y, bytes, "l2_norm output", err, err_len)) return -1;
    const magma_arg bufs[] = {x, y};
    return row_norm(b, "l2_norm", n, rows * n_tok, 1, rows, tok_stride, 1, eps, bufs, 2, err, err_len);
}

// deltanet_conv for magma_k_conv_steps (n_pend 0, untaped) and magma_k_conv_tape (n_snap 1).
static int conv_launch(magma_batch *b, uint32_t n_ch, uint32_t d_conv, uint32_t n_tok, uint32_t n_snap, uint32_t n_pend,
                       int taped, magma_arg x, magma_arg w, magma_arg state_in, magma_arg state, magma_arg tape,
                       magma_arg y, char *err, size_t err_len) {
    // d_conv >= 2: the kernel keeps d_conv - 1 inputs, in registers up to MAGMA_CONV_MAX_DC; the
    // bound keeps every index in 32 bits. No tokens: a fold alone, which keeps the window after it.
    const uint64_t tape_rows = n_pend > n_tok || !taped ? n_pend : n_tok;
    if (n_ch == 0 || d_conv < 2 || d_conv > MAGMA_CONV_MAX_DC || n_ch > INT32_MAX / d_conv || n_tok > INT32_MAX ||
        (n_tok == 0 && (n_pend == 0 || taped)) || n_snap == 0 || n_snap > (n_tok ? n_tok : 1) ||
        (n_snap > 1 && (n_pend || taped)) || (uint64_t)n_snap * (d_conv - 1) * n_ch > INT32_MAX ||
        tape_rows * n_ch > INT32_MAX) {
        snprintf(err, err_len, "conv: %u tokens of %u channels with windows of %u, %u windows kept, %u rows folded%s",
                 n_tok, n_ch, d_conv, n_snap, n_pend, taped ? ", taped" : "");
        return -1;
    }
    const uint64_t io_bytes = (uint64_t)n_tok * n_ch * sizeof(float), window = (uint64_t)n_ch * (d_conv - 1) * sizeof(float);
    if (!fits(x, io_bytes, "conv input", err, err_len) ||
        !fits(w, (uint64_t)n_ch * d_conv * sizeof(float), "conv weights", err, err_len) ||
        !fits(state_in, window, "conv state read", err, err_len) ||
        !fits(state, n_snap * window, "conv state", err, err_len) || !fits(y, io_bytes, "conv output", err, err_len) ||
        !fits(tape, tape_rows * n_ch * sizeof(float), "conv tape", err, err_len))
        return -1;
    const magma_kargs_conv args = {.n_ch = (int32_t)n_ch,
                                 .d_conv = (int32_t)d_conv,
                                 .n_tok = (int32_t)n_tok,
                                 .n_snap = (int32_t)n_snap,
                                 .n_pend = (int32_t)n_pend,
                                 .taped = taped != 0};
    const magma_fc fc[] = {{FC_DELTANET_TAPE, MAGMA_FC_BOOL, n_pend || taped}};  // false: no fold or tape code
    const magma_arg bufs[] = {x, w, state, y, state_in, tape};
    const magma_dispatch d = {
        .kernel = "deltanet_conv",
        .fc = fc,
        .n_fc = 1,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 6,
        .grid = {n_ch, 1, 1},
        .group = {256, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_conv_steps(magma_batch *b, uint32_t n_ch, uint32_t d_conv, uint32_t n_tok, uint32_t n_snap, magma_arg x,
                     magma_arg w, magma_arg state_in, magma_arg state, magma_arg y, char *err, size_t err_len) {
    return conv_launch(b, n_ch, d_conv, n_tok, n_snap, 0, 0, x, w, state_in, state, state, y, err, err_len);
}

int magma_k_conv_tape(magma_batch *b, uint32_t n_ch, uint32_t d_conv, uint32_t n_tok, uint32_t n_pend, int taped,
                      magma_arg x, magma_arg w, magma_arg state, magma_arg tape, magma_arg y, char *err, size_t err_len) {
    return conv_launch(b, n_ch, d_conv, n_tok, 1, n_pend, taped, x, w, state, state, tape, y, err, err_len);
}

_Static_assert(MAGMA_CONV_L2_RUN >= MAGMA_CONV_MAX_DC - 1, "conv_l2: only run 0 may read the window before the batch");

int magma_k_conv_l2(magma_batch *b, uint32_t n_ch, uint32_t head, uint32_t n_norm, uint32_t d_conv, uint32_t n_tok,
                    float eps, magma_arg x, magma_arg w, magma_arg state_in, magma_arg state, magma_arg y, char *err,
                    size_t err_len) {
    // conv_steps's bounds, heads of whole simdgroups up to row_dot's 256 threads, and y apart from x:
    // a run's window reads the inputs of the run before.
    if (head == 0 || head % 32 || head > 256 || n_ch == 0 || n_ch % head || n_norm > n_ch / head || d_conv < 2 ||
        d_conv > MAGMA_CONV_MAX_DC || n_ch > INT32_MAX / d_conv || n_tok == 0 || n_tok > INT32_MAX / n_ch ||
        (uint64_t)(d_conv - 1) * n_ch > INT32_MAX) {
        snprintf(err, err_len, "conv_l2: %u tokens of %u channels in heads of %u (%u normed), windows of %u", n_tok, n_ch,
                 head, n_norm, d_conv);
        return -1;
    }
    const uint64_t io_bytes = (uint64_t)n_tok * n_ch * sizeof(float), window = (uint64_t)n_ch * (d_conv - 1) * sizeof(float);
    if (!fits(x, io_bytes, "conv_l2 input", err, err_len) ||
        !fits(w, (uint64_t)n_ch * d_conv * sizeof(float), "conv_l2 weights", err, err_len) ||
        !fits(state_in, window, "conv_l2 state read", err, err_len) || !fits(state, window, "conv_l2 state", err, err_len) ||
        !fits(y, io_bytes, "conv_l2 output", err, err_len))
        return -1;
    if (x.buf == y.buf && x.offset < y.offset + io_bytes && y.offset < x.offset + io_bytes) {
        snprintf(err, err_len, "conv_l2: the output overlaps the input");
        return -1;
    }
    const magma_kargs_conv_l2 args = {.n_ch = (int32_t)n_ch,
                                    .head = (int32_t)head,
                                    .n_norm = (int32_t)n_norm,
                                    .d_conv = (int32_t)d_conv,
                                    .n_tok = (int32_t)n_tok,
                                    .eps = eps};
    const magma_arg bufs[] = {x, w, state, y, state_in};
    const magma_dispatch d = {
        .kernel = "conv_l2",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 5,
        .grid = {n_ch / head, (n_tok + MAGMA_CONV_L2_RUN - 1) / MAGMA_CONV_L2_RUN, 1},
        .group = {head, 1, 1},
        .shmem = 32 * sizeof(float),
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_conv(magma_batch *b, uint32_t n_ch, uint32_t d_conv, uint32_t n_tok, magma_arg x, magma_arg w, magma_arg state,
               magma_arg y, char *err, size_t err_len) {
    return magma_k_conv_steps(b, n_ch, d_conv, n_tok, 1, x, w, state, state, y, err, err_len);
}

// The gated delta rule with lanes threads per state row (8 or 4), 32 / lanes rows per simdgroup.
static int gated_delta_net(magma_batch *b, uint32_t head, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t n_tok,
                           uint32_t tok_stride, uint32_t n_snap, magma_arg q, magma_arg k, magma_arg v, magma_arg alpha,
                           magma_arg beta, magma_arg dt_bias, magma_arg a, magma_arg state_in, magma_arg state,
                           magma_arg y, uint32_t lanes, char *err, size_t err_len) {
    // A head of 32 * nsg values; only nsg 4 is built (ggml_metal_library_get_pipeline_gated_delta_net
    // takes nsg = head / 32). The kernel counts tokens in a short.
    const short nsg = 4;
    if (head != 32u * nsg || n_k_heads == 0 || n_v_heads == 0 || n_k_heads > 65535 || n_v_heads > 65535 ||
        n_tok == 0 || n_tok > INT16_MAX || tok_stride > INT32_MAX || n_snap == 0 || n_snap > n_tok ||
        n_snap > INT16_MAX || (uint64_t)n_snap * head * head * n_v_heads > UINT32_MAX) {
        snprintf(err, err_len,
                 "gated_delta_net: %u tokens %u values apart, %u key and %u value heads of %u (heads of %d only), "
                 "%u states kept",
                 n_tok, tok_stride, n_k_heads, n_v_heads, head, 32 * nsg, n_snap);
        return -1;
    }
    const uint64_t f = sizeof(float);
    const uint64_t qk_bytes = (uint64_t)n_k_heads * head * f;
    const uint64_t v_bytes = (uint64_t)n_v_heads * head * f;
    const uint64_t g_bytes = (uint64_t)n_v_heads * f;
    const uint64_t skip = (uint64_t)(n_tok - 1) * tok_stride * f;  // to the last token's q, k and v
    if (!fits(q, skip + qk_bytes, "gated_delta_net q", err, err_len) ||
        !fits(k, skip + qk_bytes, "gated_delta_net k", err, err_len) ||
        !fits(v, skip + v_bytes, "gated_delta_net v", err, err_len) ||
        !fits(alpha, n_tok * g_bytes, "gated_delta_net alpha", err, err_len) ||
        !fits(beta, n_tok * g_bytes, "gated_delta_net beta", err, err_len) ||
        !fits(dt_bias, g_bytes, "gated_delta_net dt_bias", err, err_len) ||
        !fits(a, g_bytes, "gated_delta_net a", err, err_len) ||
        !fits(state_in, v_bytes * head, "gated_delta_net state read", err, err_len) ||
        !fits(state, n_snap * v_bytes * head, "gated_delta_net state", err, err_len) ||
        !fits(y, n_tok * v_bytes, "gated_delta_net output", err, err_len))
        return -1;
    // n_tok tokens of one sequence, as ggml_metal_op_gated_delta_net fills the arguments for the
    // views llama.cpp builds (q, k, v [head][heads][n_tok], the gates [heads][n_tok]); the state is
    // read from s, state_in, and written to dst_fuse (nb_out > 0), state, its K snapshots a
    // state's floats apart. Each thread reads its rows of the state before writing them and
    // touches no other, so state_in may be any snapshot of state.
    const int32_t hd = (int32_t)head, nk = (int32_t)n_k_heads, nv = (int32_t)n_v_heads, nt = (int32_t)n_tok;
    const uint64_t ts = (uint64_t)tok_stride * f;
    const ggml_metal_kargs_gated_delta_net args = {
        .ne00 = hd, .ne01 = nk, .ne02 = nt, .ne03 = 1,
        .nb00 = f, .nb01 = hd * f, .nb02 = ts, .nb03 = ts * n_tok,
        .ne10 = hd, .ne11 = nk, .ne12 = nt, .ne13 = 1,
        .nb10 = f, .nb11 = hd * f, .nb12 = ts, .nb13 = ts * n_tok,
        .ne20 = hd, .ne21 = nv, .ne22 = nt, .ne23 = 1,
        .nb20 = f, .nb21 = hd * f, .nb22 = ts, .nb23 = ts * n_tok,
        .ns02 = (int32_t)tok_stride, .ns12 = (int32_t)tok_stride, .ns22 = (int32_t)tok_stride,
        .ne0 = hd * nv, .ne1 = nt, .ne2 = 1, .ne3 = 1,
        .nb0 = f, .nb1 = v_bytes, .nb2 = v_bytes * n_tok, .nb3 = v_bytes * n_tok,
        .nb_out = (uint64_t)hd * hd * nv,
    };
    const magma_fc fc[] = {
        {FC_GATED_DELTA_NET + 0, MAGMA_FC_SHORT, hd},  // S_v
        {FC_GATED_DELTA_NET + 1, MAGMA_FC_SHORT, 1},   // G: one decay per head
        {FC_GATED_DELTA_NET + 2, MAGMA_FC_SHORT, (int32_t)n_snap},  // K: the states of the last K tokens
        {FC_GATED_DELTA_NET + 3, MAGMA_FC_BOOL, 0},    // no cache row indices
        {FC_GATED_DELTA_NET_WRITE_ROWS, MAGMA_FC_BOOL, 0},
        {FC_GATED_DELTA_NET_RAW_GATES, MAGMA_FC_BOOL, 1},  // sigmoid(beta), a * softplus(alpha + dt_bias)
    };
    // Order of ggml_metal_op_gated_delta_net; rows, write_rows and state_dst are never read with
    // these constants and get the state as upstream binds a placeholder.
    const magma_arg bufs[] = {q, k, v, alpha, beta, state_in, state, state, state, y, dt_bias, a, state};
    const char *kernel;
    switch (lanes) {
    case 8: kernel = "kernel_gated_delta_net_f32_4"; break;
    case 4: kernel = "kernel_gated_delta_net_f32_4_l4"; break;
    default: snprintf(err, err_len, "gated_delta_net: %u lanes a row, built for 8 and 4", lanes); return -1;
    }
    const magma_dispatch d = {
        .kernel = kernel,
        .fc = fc,
        .n_fc = 6,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 13,
        .grid = {head * lanes / (32u * nsg), n_v_heads, 1},  // 32 * nsg / lanes rows per threadgroup
        .group = {32, (uint32_t)nsg, 1},
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_gated_delta_net_steps(magma_batch *b, uint32_t head, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t n_tok,
                                uint32_t tok_stride, uint32_t n_snap, magma_arg q, magma_arg k, magma_arg v, magma_arg alpha,
                                magma_arg beta, magma_arg dt_bias, magma_arg a, magma_arg state_in, magma_arg state, magma_arg y,
                                char *err, size_t err_len) {
    // Eight lanes a row, as for one token: the sums of a row run in the same order.
    return gated_delta_net(b, head, n_k_heads, n_v_heads, n_tok, tok_stride, n_snap, q, k, v, alpha, beta, dt_bias, a,
                           state_in, state, y, 8, err, err_len);
}

int magma_k_gated_delta_net_l4(magma_batch *b, uint32_t head, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t n_tok,
                             uint32_t tok_stride, magma_arg q, magma_arg k, magma_arg v, magma_arg alpha, magma_arg beta,
                             magma_arg dt_bias, magma_arg a, magma_arg state_in, magma_arg state, magma_arg y, char *err,
                             size_t err_len) {
    // Four lanes a row: one shuffle fewer a token, faster over a batch;
    // with 2 lanes a thread holds 64 floats of state and the time doubles.
    return gated_delta_net(b, head, n_k_heads, n_v_heads, n_tok, tok_stride, 1, q, k, v, alpha, beta, dt_bias, a,
                           state_in, state, y, 4, err, err_len);
}

int magma_k_gated_delta_net_prompt(magma_batch *b, uint32_t head, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t n_tok,
                                 uint32_t tok_stride, magma_arg q, magma_arg k, magma_arg v, magma_arg alpha,
                                 magma_arg beta, magma_arg dt_bias, magma_arg a, magma_arg state_in, magma_arg state,
                                 magma_arg y, char *err, size_t err_len) {
    // gdn_scan's heads of 128 and float4 reads: q, k and v at 16 bytes and token rows a float4 apart.
    const uint32_t hd = 128;
    if (head != hd || n_k_heads == 0 || n_v_heads == 0 || n_v_heads > 65535 || n_tok == 0 || n_tok > INT32_MAX / 2 ||
        tok_stride % 4 || tok_stride > INT32_MAX || q.offset % 16 || k.offset % 16 || v.offset % 16) {
        snprintf(err, err_len,
                 "gdn_scan: %u tokens %u values apart, %u key and %u value heads of %u (heads of %u only, q, k and v "
                 "at 16 bytes)",
                 n_tok, tok_stride, n_k_heads, n_v_heads, head, hd);
        return -1;
    }
    const uint64_t f = sizeof(float), v_bytes = (uint64_t)n_v_heads * hd * f, g_bytes = (uint64_t)n_v_heads * f;
    const uint64_t skip = (uint64_t)(n_tok - 1) * tok_stride * f;  // to the last token's q, k and v
    if (!fits(q, skip + (uint64_t)n_k_heads * hd * f, "gdn_scan q", err, err_len) ||
        !fits(k, skip + (uint64_t)n_k_heads * hd * f, "gdn_scan k", err, err_len) ||
        !fits(v, skip + v_bytes, "gdn_scan v", err, err_len) ||
        !fits(alpha, n_tok * g_bytes, "gdn_scan alpha", err, err_len) ||
        !fits(beta, n_tok * g_bytes, "gdn_scan beta", err, err_len) ||
        !fits(dt_bias, g_bytes, "gdn_scan dt_bias", err, err_len) || !fits(a, g_bytes, "gdn_scan a", err, err_len) ||
        !fits(state_in, v_bytes * hd, "gdn_scan state read", err, err_len) ||
        !fits(state, v_bytes * hd, "gdn_scan state", err, err_len) ||
        !fits(y, n_tok * v_bytes, "gdn_scan output", err, err_len))
        return -1;
    const magma_kargs_gdn_scan args = {
        .n_tok = (int32_t)n_tok, .nk = (int32_t)n_k_heads, .nv = (int32_t)n_v_heads, .tok_stride = (int32_t)tok_stride};
    const magma_arg bufs[] = {q, k, v, alpha, beta, dt_bias, a, state_in, state, y};
    const uint32_t blk = MAGMA_GDN_SCAN_BLOCK;
    const magma_fc fc[] = {{FC_GATED_DELTA_NET + 0, MAGMA_FC_SHORT, (int32_t)hd}};  // the scale's S_v, as the impl's
    const magma_dispatch d = {
        .kernel = "gdn_scan",
        .fc = fc,
        .n_fc = 1,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 10,
        .grid = {hd / 32, n_v_heads, 1},  // 32 rows a threadgroup, four lanes a row
        .group = {32, 4, 1},
        .shmem = (2 * blk * 4 * (32 + 4) + blk * 32 + 2 * blk) * sizeof(float),  // gdn_scan's ks, qs, vs, gs, bs
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_gated_delta_net(magma_batch *b, uint32_t head, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t n_tok,
                          uint32_t tok_stride, magma_arg q, magma_arg k, magma_arg v, magma_arg alpha, magma_arg beta,
                          magma_arg dt_bias, magma_arg a, magma_arg state, magma_arg y, char *err, size_t err_len) {
    return magma_k_gated_delta_net_steps(b, head, n_k_heads, n_v_heads, n_tok, tok_stride, 1, q, k, v, alpha, beta,
                                       dt_bias, a, state, state, y, err, err_len);
}

int magma_k_dn_tail(magma_batch *b, uint32_t head, uint32_t n_k_heads, uint32_t n_v_heads, uint32_t n_tok,
                    uint32_t tok_stride, uint32_t z_stride, uint32_t n_pend, int taped, int silu_gate, float eps,
                    magma_arg conv, magma_arg alpha, magma_arg beta, magma_arg dt_bias, magma_arg a, magma_arg state_in,
                    magma_arg state, magma_arg tape, magma_arg w, magma_arg z, magma_arg y, char *err, size_t err_len) {
    // The kernel's layout is fixed: 16 simdgroups, each thread two state rows 64 apart, a row of 128
    // in 8 lanes. 1,024 threads of one row each exceed the pipeline's register budget (768). No
    // tokens: a fold alone, which keeps the state after it.
    const uint64_t vd = (uint64_t)n_v_heads * head, kd = (uint64_t)n_k_heads * head,
                   tape_rows = n_pend > n_tok || !taped ? n_pend : n_tok;
    if (head != 128 || n_k_heads == 0 || n_v_heads == 0 || n_v_heads % n_k_heads ||
        (n_tok == 0 && (n_pend == 0 || taped)) || n_tok > INT32_MAX / n_v_heads || n_pend > INT32_MAX - n_tok ||
        tok_stride < 2 * kd + vd || tok_stride > INT32_MAX || z_stride < vd || z_stride > INT32_MAX) {
        snprintf(err, err_len,
                 "dn_tail: %u tokens %u values apart, z %u apart, %u key and %u value heads of %u (heads of 128 only), "
                 "%u rows folded%s",
                 n_tok, tok_stride, z_stride, n_k_heads, n_v_heads, head, n_pend, taped ? ", taped" : "");
        return -1;
    }
    const uint64_t f = sizeof(float), st = vd * head, last = n_tok ? n_tok - 1 : 0;
    if (!fits(conv, (last * tok_stride + 2 * kd + vd) * f, "dn_tail convolution", err, err_len) ||
        !fits(alpha, (uint64_t)n_tok * n_v_heads * f, "dn_tail alpha", err, err_len) ||
        !fits(beta, (uint64_t)n_tok * n_v_heads * f, "dn_tail beta", err, err_len) ||
        !fits(dt_bias, n_v_heads * f, "dn_tail dt_bias", err, err_len) ||
        !fits(a, n_v_heads * f, "dn_tail a", err, err_len) ||
        !fits(state_in, st * f, "dn_tail state read", err, err_len) ||
        !fits(state, st * f, "dn_tail state", err, err_len) ||
        !fits(tape, tape_rows * MAGMA_DN_TAPE_ROW(n_v_heads, head) * f, "dn_tail tape", err, err_len) ||
        !fits(w, head * f, "dn_tail norm", err, err_len) ||
        !fits(z, (last * z_stride + vd) * f, "dn_tail z", err, err_len) ||
        !fits(y, n_tok * vd * f, "dn_tail output", err, err_len))
        return -1;
    const magma_kargs_dn_tail args = {
        .hd = (int32_t)head,
        .nk = (int32_t)n_k_heads,
        .nv = (int32_t)n_v_heads,
        .n_tok = (int32_t)n_tok,
        .tok_stride = (int32_t)tok_stride,
        .z_stride = (int32_t)z_stride,
        .n_pend = (int32_t)n_pend,
        .taped = taped != 0,
        .silu_gate = silu_gate != 0,
        .eps = eps,
    };
    // S_v as the delta rule's own launch sets it, so 1 / sqrt(S_v) folds the same way.
    const magma_fc fc[] = {{FC_GATED_DELTA_NET + 0, MAGMA_FC_SHORT, (int32_t)head},
                           {FC_DELTANET_TAPE, MAGMA_FC_BOOL, n_pend || taped}};
    const magma_arg bufs[] = {conv, alpha, beta, dt_bias, a, state_in, state, w, z, y, tape};
    const magma_dispatch d = {
        .kernel = "deltanet_tail",
        .fc = fc,
        .n_fc = 2,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 11,
        .grid = {n_v_heads, 1, 1},
        .group = {512, 1, 1},
        .shmem = 400 * sizeof(float),
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_head_norm_rope(magma_batch *b, uint32_t n, uint32_t n_head, uint32_t n_tok, uint32_t x_stride,
                         uint32_t y_stride, uint32_t n_rot, uint32_t pos, float base, float eps, int f16_out,
                         magma_arg x, magma_arg w, magma_arg y, char *err, size_t err_len) {
    return magma_k_head_norm_rope_step(b, n, n_head, n_tok, x_stride, y_stride, n_rot, pos, 1, base, eps, f16_out, x, w,
                                     y, err, err_len);
}

int magma_k_head_norm_rope_step(magma_batch *b, uint32_t n, uint32_t n_head, uint32_t n_tok, uint32_t x_stride,
                              uint32_t y_stride, uint32_t n_rot, uint32_t pos, uint32_t pos_step, float base, float eps,
                              int f16_out, magma_arg x, magma_arg w, magma_arg y, char *err, size_t err_len) {
    const uint64_t rows = (uint64_t)n_head * n_tok;
    if (n == 0 || n_head == 0 || n_tok == 0 || n_rot % 2 || n_rot > n || x_stride < n || y_stride < n ||
        rows > INT32_MAX || x_stride > INT32_MAX || y_stride > INT32_MAX || pos_step == 0 || pos_step > INT32_MAX ||
        pos + (uint64_t)(n_tok - 1) * pos_step > INT32_MAX || !(base > 0)) {
        snprintf(err, err_len,
                 "head_norm_rope: %u tokens of %u heads of %u, strides %u and %u, %u rotated from %u by %u, base %g",
                 n_tok, n_head, n, x_stride, y_stride, n_rot, pos, pos_step, base);
        return -1;
    }
    const uint64_t y_size = f16_out ? sizeof(uint16_t) : sizeof(float);
    if (!fits(x, ((rows - 1) * x_stride + n) * sizeof(float), "head_norm_rope input", err, err_len) ||
        !fits(w, (uint64_t)n * sizeof(float), "head_norm_rope weight", err, err_len) ||
        !fits(y, ((rows - 1) * y_stride + n) * y_size, "head_norm_rope output", err, err_len))
        return -1;
    const magma_kargs_head_rope args = {
        .n = (int32_t)n, .x_stride = (int32_t)x_stride, .y_stride = (int32_t)y_stride, .n_rot = (int32_t)n_rot,
        .pos = (int32_t)pos, .n_head = (int32_t)n_head, .pos_step = (int32_t)pos_step, .base = base, .eps = eps,
    };
    const magma_arg bufs[] = {x, w, y};
    const magma_dispatch d = {
        .kernel = f16_out ? "head_norm_rope_f16" : "head_norm_rope_f32",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {(uint32_t)rows, 1, 1},
        .group = {256, 1, 1},  // as row_norm
        .shmem = 32 * sizeof(float),
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_sigmoid_mul(magma_batch *b, uint32_t n, uint32_t n_head, uint32_t g_stride, magma_arg x, magma_arg g, magma_arg y,
                      char *err, size_t err_len) {
    if (n == 0 || n_head == 0 || g_stride < n || n > INT32_MAX / n_head || g_stride > INT32_MAX) {
        snprintf(err, err_len, "sigmoid_mul: %u heads of %u, gate stride %u", n_head, n, g_stride);
        return -1;
    }
    if (!fits(x, (uint64_t)n_head * n * sizeof(float), "sigmoid_mul input", err, err_len) ||
        !fits(g, ((uint64_t)(n_head - 1) * g_stride + n) * sizeof(float), "sigmoid_mul gate", err, err_len) ||
        !fits(y, (uint64_t)n_head * n * sizeof(float), "sigmoid_mul output", err, err_len))
        return -1;
    const magma_kargs_gate args = {.n = (int32_t)n, .n_head = (int32_t)n_head, .g_stride = (int32_t)g_stride};
    const magma_arg bufs[] = {x, g, y};
    const magma_dispatch d = {
        .kernel = "sigmoid_mul",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {n * n_head, 1, 1},
        .group = {256, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_to_f16(magma_batch *b, uint32_t n, magma_arg x, magma_arg y, char *err, size_t err_len) {
    if (n == 0 || n > INT32_MAX) {
        snprintf(err, err_len, "to_f16: %u values", n);
        return -1;
    }
    if (!fits(x, (uint64_t)n * sizeof(float), "to_f16 input", err, err_len) ||
        !fits(y, (uint64_t)n * sizeof(uint16_t), "to_f16 output", err, err_len))
        return -1;
    const magma_kargs_count args = {.n = (int32_t)n};
    const magma_arg bufs[] = {x, y};
    const magma_dispatch d = {
        .kernel = "to_f16",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 2,
        .grid = {n, 1, 1},
        .group = {256, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_kv_to_q8_0(magma_batch *b, uint32_t n_blocks, magma_arg k, magma_arg v, magma_arg kq, magma_arg vq, int v4,
                       char *err, size_t err_len) {
    if (n_blocks == 0 || n_blocks > INT32_MAX / (2 * MAGMA_Q8_BLOCK)) {
        snprintf(err, err_len, "kv_to_q8_0: %u blocks", n_blocks);
        return -1;
    }
    const uint64_t in = (uint64_t)n_blocks * MAGMA_Q8_BLOCK * sizeof(float), out = (uint64_t)n_blocks * MAGMA_Q8_BLOCK_BYTES;
    if (!fits(k, in, "kv_to_q8_0 keys", err, err_len) || !fits(v, in, "kv_to_q8_0 values", err, err_len) ||
        !fits(kq, out, "kv_to_q8_0 key blocks", err, err_len) || !fits(vq, out, "kv_to_q8_0 value blocks", err, err_len))
        return -1;
    const magma_kargs_count args = {.n = (int32_t)n_blocks};
    const magma_arg bufs[] = {k, v, kq, vq};
    const magma_dispatch d = {
        .kernel = v4 ? "kv_to_q8_0_v4" : "kv_to_q8_0",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 4,
        .grid = {2 * n_blocks, 1, 1},
        .group = {256, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_mean_rows_f16(magma_batch *b, uint32_t n, uint32_t n_rows, uint32_t n_out, magma_arg x, magma_arg y, char *err,
                        size_t err_len) {
    if (n == 0 || n_rows == 0 || n_out == 0 || (uint64_t)n * n_rows * n_out > INT32_MAX) {
        snprintf(err, err_len, "mean_rows_f16: %u means of %u rows of %u", n_out, n_rows, n);
        return -1;
    }
    if (!fits(x, (uint64_t)n * n_rows * n_out * sizeof(uint16_t), "mean_rows_f16 input", err, err_len) ||
        !fits(y, (uint64_t)n * n_out * sizeof(float), "mean_rows_f16 output", err, err_len))
        return -1;
    const magma_kargs_mean args = {.n = (int32_t)n, .n_rows = (int32_t)n_rows, .n_out = (int32_t)n_out};
    const magma_arg bufs[] = {x, y};
    const magma_dispatch d = {
        .kernel = "mean_rows_f16",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 2,
        .grid = {n * n_out, 1, 1},
        .group = {128, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

#define QSA_SCORE_STEP_TOK 64  // up to this many tokens, qsa_score_1

int magma_k_qsa_score(magma_batch *b, uint32_t n, uint32_t n_head, uint32_t pool, uint32_t pos, uint32_t n_tok, float scale,
                    magma_arg q, magma_arg k, magma_arg score, char *err, size_t err_len) {
    // The last token's pools: the most any token scores, the score rows' stride.
    const uint32_t n_pool = pool && n_tok && pos <= INT32_MAX - n_tok ? (pos + n_tok) / pool : 0;
    // The tiles take heads of whole runs of 32 values, the key rows' 16-byte loads an aligned start.
    if (n == 0 || n % 32 || n_head == 0 || n_head > MAGMA_QSA_MAX_HEAD || n_pool == 0 || n > MAGMA_QSA_MAX_Q / n_head ||
        n_pool > INT32_MAX / n || (uint64_t)n_tok * n_pool > INT32_MAX || !(scale > 0) || k.offset % 16) {
        snprintf(err, err_len,
                 "qsa_score: %u tokens from position %u, pools of %u, %u heads of %u, scale %g, keys at offset %llu",
                 n_tok, pos, pool, n_head, n, scale, (unsigned long long)k.offset);
        return -1;
    }
    if (!fits(q, (uint64_t)n * n_head * n_tok * sizeof(float), "qsa_score query", err, err_len) ||
        !fits(k, (uint64_t)n * n_pool * sizeof(uint16_t), "qsa_score keys", err, err_len) ||
        !fits(score, (uint64_t)n_pool * n_tok * sizeof(float), "qsa_score output", err, err_len))
        return -1;
    const magma_kargs_qsa_score args = {.n = (int32_t)n, .n_head = (int32_t)n_head, .n_pool = (int32_t)n_pool,
                                      .pos = (int32_t)pos, .pool = (int32_t)pool, .n_tok = (int32_t)n_tok,
                                      .scale = scale};
    const magma_arg bufs[] = {q, k, score};
    // A step's one row of 8-token tiles takes a tile of pools per simdgroup, four times the
    // threadgroups: four tiles would leave most of the GPU idle.
    const uint32_t pools = n_tok <= QSA_SCORE_STEP_TOK ? 8 : 32;
    const magma_dispatch d = {
        .kernel = n_tok <= QSA_SCORE_STEP_TOK ? "qsa_score_1" : "qsa_score",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {(n_pool + MAGMA_QSA_NSG * pools - 1) / (MAGMA_QSA_NSG * pools), (n_tok + 7) / 8, 1},
        .group = {32 * MAGMA_QSA_NSG, 1, 1},
        .shmem = (uint32_t)(8 * n * n_head * sizeof(uint16_t)),
    };
    return magma_batch_add(b, &d, err, err_len);
}

// ggml_metal_op_flash_attn_ext_n_kv_max_sparse's bound on the sparse path's index lists.
#define FA_SEL_MAX 4096

// n_sel cells rounded up to whole blocks of the vector kernel.
static uint32_t sel_padded(uint32_t n_sel) {
    return (n_sel + OP_FLASH_ATTN_EXT_VEC_NCPSG - 1) / OP_FLASH_ATTN_EXT_VEC_NCPSG * OP_FLASH_ATTN_EXT_VEC_NCPSG;
}

uint64_t magma_k_flash_attn_idx_bytes(uint32_t n_q, uint32_t n_sel) {
    return (uint64_t)n_q * sel_padded(n_sel) * sizeof(int32_t);
}

int magma_k_causal_mask(magma_batch *b, uint32_t pos, uint32_t n_tok, uint32_t n_kv, magma_arg mask, char *err,
                        size_t err_len) {
    if (n_tok == 0 || n_kv == 0 || n_kv % 4 || n_kv > INT32_MAX || pos > INT32_MAX - n_tok || pos + n_tok > n_kv) {
        snprintf(err, err_len, "causal_mask: %u tokens from position %u over %u cells (a multiple of 4)", n_tok, pos,
                 n_kv);
        return -1;
    }
    if (!fits(mask, (uint64_t)n_kv * n_tok * sizeof(uint16_t), "causal_mask output", err, err_len)) return -1;
    const magma_kargs_causal_mask args = {.pos = (int32_t)pos, .n_kv = (int32_t)n_kv};
    const magma_dispatch d = {
        .kernel = "causal_mask",
        .consts = &args,
        .consts_len = sizeof args,
        .args = &mask,
        .n_args = 1,
        .grid = {n_kv / 4, n_tok, 1},
        .group = {256, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

// qsa_list's threads per token; its 16-bit bucket counts hold up to 2047 pools per thread.
#define QSA_LIST_THREADS 1024
#define QSA_LIST_MAX_POOLS (2047u * QSA_LIST_THREADS)

int magma_k_qsa_list(magma_batch *b, uint32_t n_top, uint32_t pool, uint32_t pos, uint32_t n_tok, uint32_t n_sel,
                   magma_arg score, magma_arg idx, char *err, size_t err_len) {
    // The kernel writes every cell a row shows into its index list: n_sel must hold n_top pools and
    // an unfinished pool's tail.
    if (n_top == 0 || pool == 0 || n_tok == 0 || pos >= INT32_MAX || n_tok > INT32_MAX - pos ||
        (pos + n_tok) / pool > QSA_LIST_MAX_POOLS || pool > FA_SEL_MAX || n_top > FA_SEL_MAX / pool ||
        n_sel < n_top * pool + pool - 1 || n_sel > FA_SEL_MAX) {
        snprintf(err, err_len,
                 "qsa_list: the top %u pools of %u (at most %u pools) for %u tokens from position %u, index "
                 "lists of %u cells (the pools and a tail, at most %d)",
                 n_top, pool, QSA_LIST_MAX_POOLS, n_tok, pos, n_sel, FA_SEL_MAX);
        return -1;
    }
    const uint32_t n_pool = (pos + n_tok) / pool;  // the score rows' stride
    if (!fits(score, (uint64_t)(n_pool ? n_pool : 1) * n_tok * sizeof(float), "qsa_list scores", err, err_len) ||
        !fits(idx, magma_k_flash_attn_idx_bytes(n_tok, n_sel), "qsa_list index lists", err, err_len))
        return -1;
    const magma_kargs_qsa_list args = {.n_pool = (int32_t)n_pool, .n_top = (int32_t)n_top, .pool = (int32_t)pool,
                                     .pos = (int32_t)pos, .n_idx = (int32_t)sel_padded(n_sel)};
    const magma_arg bufs[] = {score, idx};
    const magma_dispatch d = {
        .kernel = "qsa_list",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 2,
        .grid = {n_tok, 1, 1},
        .group = {QSA_LIST_THREADS, 1, 1},
    };
    return magma_batch_add(b, &d, err, err_len);
}

// Heads of 256 and f16 caches only, as ggml_metal_op_flash_attn_ext picks its kernels: below
// FA_MAT_MIN_Q queries, and on the sparse path at any count, kernel_flash_attn_ext_vec, one token
// splitting the cache (or its index list) over 32 workgroups and a batch giving each query one
// workgroup that writes the output directly; from FA_MAT_MIN_Q up, the mask's block flags
// (kernel_flash_attn_ext_blk) and then kernel_flash_attn_ext, 8 queries per threadgroup.
#define FA_HEAD 256
#define FA_NWG 32
#define FA_MAT_MIN_Q 20  // ggml_metal_op_flash_attn_ext_use_vec
#define FA_MAT_NSG 4     // the matrix kernel's simdgroups for heads under 512
_Static_assert(MAGMA_FA_GQA_NWG == FA_NWG && MAGMA_FA_GQA_D == FA_HEAD, "fa_gqa writes the vector kernel's partials");

uint64_t magma_k_flash_attn_tmp_bytes(uint32_t n_q, uint32_t n_head) {
    // Per query head: each workgroup's FA_HEAD partial outputs, then its sum and maximum.
    return (uint64_t)n_q * n_head * (FA_HEAD + 2) * FA_NWG * sizeof(float);
}

uint64_t magma_k_flash_attn_blk_bytes(uint32_t n_q, uint32_t n_kv) {
    // A char per block of queries by cache items, padded as ggml_metal_op_flash_attn_ext_extra_blk.
    const uint64_t n = (uint64_t)((n_q + OP_FLASH_ATTN_EXT_NQPSG - 1) / OP_FLASH_ATTN_EXT_NQPSG) *
                       ((n_kv + OP_FLASH_ATTN_EXT_NCPSG - 1) / OP_FLASH_ATTN_EXT_NCPSG);
    return (n + 31) / 32 * 32;
}

// The matrix path of flash_attn, its arguments checked there: blk flags each block of the mask
// all hidden (skipped), mixed, or all visible (its mask not read), then the attention.
static int flash_attn_mat(magma_batch *b, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride, uint32_t n_q,
                          uint32_t n_kv, float scale, magma_arg q, magma_arg k, magma_arg v, magma_arg mask, magma_arg blk,
                          magma_arg y, char *err, size_t err_len) {
    const int32_t nqptg = OP_FLASH_ATTN_EXT_NQPSG, ncpsg = OP_FLASH_ATTN_EXT_NCPSG;
    const uint64_t f = sizeof(float), hf = sizeof(uint16_t);
    const uint64_t kv_row = (uint64_t)n_head_kv * FA_HEAD * hf, q_row = (uint64_t)n_head * q_stride * f,
                   mask_row = (uint64_t)n_kv * hf;
    const int32_t nq = (int32_t)n_q, nkv = (int32_t)n_kv, nblk1 = (nq + nqptg - 1) / nqptg, nblk0 = nkv / ncpsg;
    const ggml_metal_kargs_flash_attn_ext_blk args_blk = {
        .ne01 = nq, .ne30 = nkv, .ne31 = nq, .ne32 = 1, .ne33 = 1,
        .nb31 = mask_row, .nb32 = n_q * mask_row, .nb33 = n_q * mask_row,
    };
    const magma_fc fc_blk[] = {
        {FC_FLASH_ATTN_EXT_BLK + 24, MAGMA_FC_INT, nqptg},
        {FC_FLASH_ATTN_EXT_BLK + 25, MAGMA_FC_INT, ncpsg},
    };
    const magma_arg bufs_blk[] = {mask, blk};
    const magma_dispatch d_blk = {
        .kernel = "kernel_flash_attn_ext_blk",
        .fc = fc_blk,
        .n_fc = 2,
        .consts = &args_blk,
        .consts_len = sizeof args_blk,
        .args = bufs_blk,
        .n_args = 2,
        .grid = {(uint32_t)nblk0, (uint32_t)nblk1, 1},
        .group = {32, 1, 1},
    };
    // The same views as flash_attn's, without the sparse path's padded length.
    const ggml_metal_kargs_flash_attn_ext args = {
        .ne01 = nq, .ne02 = (int32_t)n_head, .ne03 = 1,
        .nb01 = q_row, .nb02 = (uint64_t)q_stride * f, .nb03 = n_q * q_row,
        .ne11 = nkv, .ne_12_2 = (int32_t)n_head_kv, .ne_12_3 = 1,
        .ns10 = (int32_t)(kv_row / hf), .nb11 = kv_row, .nb12 = (uint64_t)FA_HEAD * hf, .nb13 = n_kv * kv_row,
        .ns20 = (int32_t)(kv_row / hf), .nb21 = kv_row, .nb22 = (uint64_t)FA_HEAD * hf, .nb23 = n_kv * kv_row,
        .ne31 = nq, .ne32 = 1, .ne33 = 1,
        .nb31 = mask_row, .nb32 = n_q * mask_row, .nb33 = n_q * mask_row,
        .ne1 = (int32_t)n_head, .ne2 = nq, .ne3 = 1,
        .scale = scale, .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f, .n_head_log2 = 0, .logit_softcap = 0.0f,
    };
    const magma_fc fc[] = {
        {FC_FLASH_ATTN_EXT + 0, MAGMA_FC_BOOL, 1},               // mask
        {FC_FLASH_ATTN_EXT + 1, MAGMA_FC_BOOL, 0},               // sinks
        {FC_FLASH_ATTN_EXT + 2, MAGMA_FC_BOOL, 0},               // ALiBi
        {FC_FLASH_ATTN_EXT + 3, MAGMA_FC_BOOL, 0},               // softcap
        {FC_FLASH_ATTN_EXT + 4, MAGMA_FC_BOOL, 0},               // kvpad: whole blocks of ncpsg
        {FC_FLASH_ATTN_EXT + 10, MAGMA_FC_BOOL, n_q % nqptg != 0},  // the mask's rows end inside a block
        {FC_FLASH_ATTN_EXT + 20, MAGMA_FC_INT, args.ns10},
        {FC_FLASH_ATTN_EXT + 21, MAGMA_FC_INT, args.ns20},
        {FC_FLASH_ATTN_EXT + 22, MAGMA_FC_INT, FA_MAT_NSG},
    };
    // Order of ggml_metal_op_flash_attn_ext; sinks and pad are never read with these constants.
    const magma_arg bufs[] = {q, k, v, mask, q, q, blk, y};
    const magma_dispatch d = {
        .kernel = "kernel_flash_attn_ext_f16_dk256_dv256",
        .fc = fc,
        .n_fc = 9,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 8,
        .grid = {(uint32_t)nblk1, n_head, 1},
        .group = {32, FA_MAT_NSG, 1},
        // halves: per query the head, the output twice (padded to 64) and 4 per cache item, then
        // rounded to 16 bytes (fa_smem)
        .shmem = (uint32_t)((nqptg * (FA_HEAD + 2 * FA_HEAD + 4 * ncpsg) * hf + 15) / 16 * 16),
    };
    return magma_batch_add(b, &d_blk, err, err_len) || magma_batch_add(b, &d, err, err_len) ? -1 : 0;
}

static magma_arg fa_at(magma_arg a, uint64_t offset) {
    a.offset += offset;
    return a;
}

// The attention's gate of n_q queries of n_head heads in q: the FA_HEAD values after each query
// row, q_stride floats apart. 0 when q holds it.
static int fa_gate_fits(uint32_t n_head, uint32_t n_q, magma_arg q, uint32_t q_stride, char *err, size_t err_len) {
    if (q_stride < 2 * FA_HEAD) {
        snprintf(err, err_len, "flash_attn: a gate needs query rows of %d", 2 * FA_HEAD);
        return -1;
    }
    return fits(fa_at(q, FA_HEAD * sizeof(float)), ((uint64_t)(n_q * n_head - 1) * q_stride + FA_HEAD) * sizeof(float),
                "flash_attn gate", err, err_len)
               ? 0
               : -1;
}

// The FA_NWG workgroups' partials of n_q queries of n_head heads in tmp, reduced into y: row
// query * n_head + head's partial outputs, then every row's sums and maxima (the vector kernel's rid).
// With gated, y's rows are then multiplied by sigmoid of the gate's, the FA_HEAD values after each
// query row of q, q_stride floats apart (flash_attn_ext_vec_reduce_gate).
static int fa_reduce(magma_batch *b, uint32_t n_head, uint32_t n_q, magma_arg tmp, magma_arg y, int gated, magma_arg q,
                     uint32_t q_stride, char *err, size_t err_len) {
    const ggml_metal_kargs_flash_attn_ext_vec_reduce args_r = {.nrows = (int32_t)(n_q * n_head)};
    const magma_kargs_fa_reduce_gate args_g = {.nrows = (int32_t)(n_q * n_head), .g_stride = (int32_t)q_stride};
    const magma_fc fc_r[] = {
        {FC_FLASH_ATTN_EXT_VEC_REDUCE + 0, MAGMA_FC_INT, FA_HEAD},
        {FC_FLASH_ATTN_EXT_VEC_REDUCE + 1, MAGMA_FC_INT, FA_NWG},
    };
    const magma_arg gate = fa_at(q, FA_HEAD * sizeof(float));
    if (gated && fa_gate_fits(n_head, n_q, q, q_stride, err, err_len)) return -1;
    const magma_arg bufs_r[] = {tmp, y, gate};
    const magma_dispatch d_r = {
        .kernel = gated ? "flash_attn_ext_vec_reduce_gate" : "kernel_flash_attn_ext_vec_reduce",
        .fc = fc_r,
        .n_fc = 2,
        .consts = gated ? (const void *)&args_g : (const void *)&args_r,
        .consts_len = gated ? sizeof args_g : sizeof args_r,
        .args = bufs_r,
        .n_args = gated ? 3 : 2,
        .grid = {n_q * n_head, 1, 1},
        .group = {32 * FA_NWG, 1, 1},
    };
    return magma_batch_add(b, &d_r, err, err_len);
}

// The vector kernel over n_q queries whose mask rows are mask_row bytes apart, each query's chunks
// of the cache (or of its index list) running over walk positions; with nwg FA_NWG the chunks are
// split over the workgroups into tmp and reduced into y, with 1 the workgroup writes y. A chunk
// whose mask hides every position is skipped, so positions past a query's own blocks add nothing.
// With q8, k and v hold q8_0 blocks, read through the kernel's dequantizing path.
static int fa_vec(magma_batch *b, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride, uint32_t n_q, uint64_t mask_row,
                  int32_t walk, int sparse, int q8, int32_t nwg, int32_t nsg, float scale, magma_arg q, magma_arg k,
                  magma_arg v, magma_arg mask, magma_arg idx, magma_arg tmp, magma_arg y, int gated, char *err,
                  size_t err_len) {
    const int32_t ncpsg = OP_FLASH_ATTN_EXT_VEC_NCPSG;
    const uint64_t f = sizeof(float), hf = sizeof(uint16_t);
    // one head and one position of the cache
    const uint64_t kv_head = q8 ? magma_k_q8_bytes(FA_HEAD) : (uint64_t)FA_HEAD * hf, kv_row = n_head_kv * kv_head;
    const uint64_t q_row = (uint64_t)n_head * q_stride * f;
    // As ggml_metal_op_flash_attn_ext fills the arguments for the permuted views llama.cpp builds:
    // q [head][n_q][n_head], the caches [head][n_kv][n_head_kv], the mask [n_kv][n_q], the output
    // [head][n_head][n_q]. No ALiBi, softcap or sinks. The sparse path walks the index lists, so
    // its ne11 is their padded length.
    const int32_t nh = (int32_t)n_head, nq = (int32_t)n_q, hkv = (int32_t)n_head_kv;
    const ggml_metal_kargs_flash_attn_ext_vec args = {
        .ne01 = nq, .ne02 = nh, .ne03 = 1,
        .nb01 = q_row, .nb02 = (uint64_t)q_stride * f, .nb03 = n_q * q_row,
        .ne11 = walk, .ne_12_2 = hkv, .ne_12_3 = 1,
        .ns10 = (int32_t)(kv_row / hf), .nb11 = kv_row, .nb12 = kv_head, .nb13 = mask_row / hf * kv_row,
        .ns20 = (int32_t)(kv_row / hf), .nb21 = kv_row, .nb22 = kv_head, .nb23 = mask_row / hf * kv_row,
        .ne31 = nq, .ne32 = 1, .ne33 = 1,
        .nb31 = mask_row, .nb32 = n_q * mask_row, .nb33 = n_q * mask_row,
        .ne1 = nh, .ne2 = nq, .ne3 = 1,
        .scale = scale, .max_bias = 0.0f, .m0 = 0.0f, .m1 = 0.0f, .n_head_log2 = 0, .logit_softcap = 0.0f,
        .n_kv_max_padded = sparse ? walk : 0,  // read by the sparse path only
    };
    const magma_fc fc[] = {
        {FC_FLASH_ATTN_EXT_VEC + 0, MAGMA_FC_BOOL, 1},       // mask
        {FC_FLASH_ATTN_EXT_VEC + 1, MAGMA_FC_BOOL, 0},       // sinks
        {FC_FLASH_ATTN_EXT_VEC + 2, MAGMA_FC_BOOL, 0},       // ALiBi
        {FC_FLASH_ATTN_EXT_VEC + 3, MAGMA_FC_BOOL, 0},       // softcap
        {FC_FLASH_ATTN_EXT_VEC + 4, MAGMA_FC_BOOL, 0},       // kvpad
        {FC_FLASH_ATTN_EXT_VEC + 5, MAGMA_FC_BOOL, sparse},  // sparse
        {FC_FLASH_ATTN_EXT_VEC + 20, MAGMA_FC_INT, args.ns10},
        {FC_FLASH_ATTN_EXT_VEC + 21, MAGMA_FC_INT, args.ns20},
        {FC_FLASH_ATTN_EXT_VEC + 22, MAGMA_FC_INT, nsg},
        {FC_FLASH_ATTN_EXT_VEC + 23, MAGMA_FC_INT, nwg},
    };
    // Order of ggml_metal_op_flash_attn_ext; sinks and pad are never read with these constants and
    // get q as a placeholder, as does idx off the sparse path (upstream binds src0 there). One
    // workgroup writes y itself.
    const magma_arg bufs[] = {q, k, v, mask, q, q, nwg > 1 ? tmp : y, sparse ? idx : q};
    const magma_dispatch d = {
        .kernel = q8 ? "kernel_flash_attn_ext_vec_q8_0_dk256_dv256" : "kernel_flash_attn_ext_vec_f16_dk256_dv256",
        .fc = fc,
        .n_fc = 10,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 8,
        .grid = {n_q, n_head, (uint32_t)nwg},
        .group = {32, (uint32_t)nsg, 1},
        // halves: the query, the scores and mask of C positions, the output twice; then, on the
        // sparse path, each simdgroup's C indices (fa_vec_smem; a multiple of 16 bytes either way)
        .shmem = (uint32_t)((FA_HEAD + 4 * ncpsg + 2 * FA_HEAD) * nsg * hf +
                            (sparse ? (uint64_t)nsg * ncpsg * sizeof(int32_t) : 0)),
    };
    if (gated && nwg == 1) {
        snprintf(err, err_len, "flash_attn: the gate is applied by the reduction only");
        return -1;
    }
    if (nwg == 1) return magma_batch_add(b, &d, err, err_len);
    if (magma_batch_add(b, &d, err, err_len)) return -1;
    return fa_reduce(b, n_head, n_q, tmp, y, gated, q, q_stride, err, err_len);
}

// fa_gqa over n_q queries (1, or a draft's verification) walking walk positions of a dense cache,
// each query's mask row in see hiding what it must not see, then the reduction. With idx_row
// (fa_gqa_sparse) see holds index lists instead and each query walks its own, idx_row entries after
// the previous query's, walk entries long, every listed cell visible; with q8 (fa_gqa_sparse_q8) k
// and v hold q8_0 blocks. With whole (sparse only,
// fa_gqa_sparse_p and _p_q8) one workgroup a query and cache head walks the whole list and writes
// y, no split and no reduction: a prompt's queries fill the GPU, and tmp is not read. gated as
// fa_reduce's, applied there or, with whole, in the write of y.
static int fa_gqa(magma_batch *b, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride, uint32_t n_q,
                  uint64_t mask_row, int32_t walk, int32_t idx_row, int q8, int whole, float scale, magma_arg q,
                  magma_arg k, magma_arg v, magma_arg see, magma_arg tmp, magma_arg y, int gated, char *err,
                  size_t err_len) {
    const int sparse = idx_row > 0;
    if (gated && whole && fa_gate_fits(n_head, n_q, q, q_stride, err, err_len)) return -1;
    if ((q8 || whole) && !sparse) {  // fa_gqa loads halves straight from the cache, split along it
        snprintf(err, err_len, "flash_attn: fa_gqa reads no q8_0 blocks and walks no whole cache outside a sparse read");
        return -1;
    }
    const magma_kargs_fa_gqa args = {
        .n_kv = walk,
        .n_head = (int32_t)n_head,
        .q_stride = (int32_t)q_stride,
        .q_row = (int32_t)(n_head * q_stride),
        .kv_row = (int32_t)(q8 ? n_head_kv * magma_k_q8_bytes(FA_HEAD) : n_head_kv * FA_HEAD),
        .mask_row = (int32_t)(mask_row / sizeof(uint16_t)),
        .idx_row = idx_row,
        .scale = scale,
        .gated = whole && gated,
    };
    const magma_arg bufs[] = {q, k, v, see, whole ? y : tmp};
    static const char *const sparse_name[2][2] = {{"fa_gqa_sparse", "fa_gqa_sparse_q8"},
                                                  {"fa_gqa_sparse_p", "fa_gqa_sparse_p_q8"}};
    const magma_dispatch d = {
        .kernel = !sparse ? "fa_gqa" : sparse_name[whole != 0][q8 != 0],
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 5,
        .grid = {whole ? 1 : MAGMA_FA_GQA_NWG, n_head_kv, n_q},
        .group = {32, MAGMA_FA_GQA_NSG, 1},
        .shmem = sparse ? MAGMA_FA_GQA_SPARSE_SHMEM : MAGMA_FA_GQA_SHMEM,
    };
    if (magma_batch_add(b, &d, err, err_len)) return -1;
    return whole ? 0 : fa_reduce(b, n_head, n_q, tmp, y, gated, q, q_stride, err, err_len);
}

// The vector kernel's simdgroups per threadgroup, doubled while each covers under half of the walk.
static int32_t fa_vec_nsg(int32_t nwg, int32_t walk) {
    int32_t nsg = 1;
    while (2 * nwg * nsg * OP_FLASH_ATTN_EXT_VEC_NCPSG < walk && nsg < 4) nsg *= 2;
    return nsg;
}


// magma_k_flash_attn with n_sel 0, every block of the cache read; magma_k_flash_attn_sparse otherwise.
// With steps, magma_k_flash_attn_steps: query r at position pos + r takes the split of one query
// alone over its own blocks. With q8 (the 8-bit KV cache, sparse reads only), the sparse queries
// read the q8_0 blocks of kq and vq; k and v, halves, serve a step's n_dense first queries and
// hold the positions up to those queries' blocks.
static int flash_attn(magma_batch *b, uint32_t head, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                      uint32_t n_q, uint32_t n_kv, uint32_t n_sel, uint32_t n_dense, int steps, uint32_t pos, float scale,
                      magma_arg q, magma_arg k, magma_arg v, magma_arg kq, magma_arg vq, int q8, magma_arg mask,
                      magma_arg idx, magma_arg tmp, magma_arg y, int gated, char *err, size_t err_len) {
    const int mat = !steps && n_sel == 0 && n_q >= FA_MAT_MIN_Q;
    // A prompt's sparse queries (two or more, not a step's), 8 query heads a cache head: fa_gqa_sparse_p.
    const int gqa_whole = !steps && n_sel > 0 && n_q > 1 && n_head == n_head_kv * MAGMA_FA_GQA_G;
    // Every step's output goes through fa_reduce and fa_gqa_sparse_p writes its own, the two launches
    // that apply the gate.
    if (gated && !steps && !gqa_whole) {
        snprintf(err, err_len, "flash_attn: a gate on the steps' path or a prompt's sparse queries only");
        return -1;
    }
    const int32_t ncpsg = mat ? OP_FLASH_ATTN_EXT_NCPSG : OP_FLASH_ATTN_EXT_VEC_NCPSG;
    // n_kv whole blocks: without the kvpad path the kernels read every row of the last block.
    // Heads and queries index ushorts in the kernels.
    if (head != FA_HEAD || n_head == 0 || n_head_kv == 0 || n_head % n_head_kv || n_head > 65535 || q_stride < head ||
        q_stride % 4 || q_stride > INT32_MAX / n_head || n_q == 0 || n_q > 65535 || n_kv == 0 || n_kv % ncpsg ||
        n_kv > INT32_MAX / (n_head_kv * head) || n_sel > FA_SEL_MAX || n_sel > n_kv) {
        snprintf(err, err_len,
                 "flash_attn: %u queries, %u query and %u KV heads of %u (%d only), query stride %u, %u cached "
                 "positions (whole blocks of %d), %u visible (at most %d and the cache, 0 for all)",
                 n_q, n_head, n_head_kv, head, FA_HEAD, q_stride, n_kv, ncpsg, n_sel, FA_SEL_MAX);
        return -1;
    }
    if (q8 && n_sel == 0) {  // no dense kernel reads q8_0 blocks: fa_gqa and the matrix kernel load halves
        snprintf(err, err_len, "flash_attn: the q8_0 caches serve sparse reads only");
        return -1;
    }
    if (n_dense && (!steps || !n_sel || n_dense >= n_q)) {
        snprintf(err, err_len, "flash_attn_steps: %u dense queries of %u, %u visible: a sparse step's first ones only",
                 n_dense, n_q, n_sel);
        return -1;
    }
    // The last query's own blocks are the cache's.
    if (steps && (n_q > MAGMA_FA_MAX_STEP || pos > n_kv - n_q || (pos + n_q - 1) / ncpsg * ncpsg + ncpsg != n_kv)) {
        snprintf(err, err_len, "flash_attn_steps: %u queries (at most %d) from position %u, %u cached positions",
                 n_q, MAGMA_FA_MAX_STEP, pos, n_kv);
        return -1;
    }
    const uint64_t f = sizeof(float), hf = sizeof(uint16_t);
    const uint64_t kv_row = (uint64_t)n_head_kv * head * hf;  // one position of the cache
    const uint64_t q_row = (uint64_t)n_head * q_stride * f, mask_row = (uint64_t)n_kv * hf;
    if (mat) {
        if (!fits(q, (n_q - 1) * q_row + ((uint64_t)(n_head - 1) * q_stride + head) * f, "flash_attn q", err,
                  err_len) ||
            !fits(k, n_kv * kv_row, "flash_attn k", err, err_len) ||
            !fits(v, n_kv * kv_row, "flash_attn v", err, err_len) ||
            !fits(mask, n_q * mask_row, "flash_attn mask", err, err_len) ||
            !fits(tmp, magma_k_flash_attn_blk_bytes(n_q, n_kv), "flash_attn block flags", err, err_len) ||
            !fits(y, (uint64_t)n_q * n_head * head * f, "flash_attn output", err, err_len))
            return -1;
        return flash_attn_mat(b, n_head, n_head_kv, q_stride, n_q, n_kv, scale, q, k, v, mask, tmp, y, err, err_len);
    }
    const int sparse = n_sel > 0;
    const int32_t padded = sparse ? (int32_t)sel_padded(n_sel) : 0;
    const int32_t nwg = n_q == 1 || steps ? FA_NWG : 1;
    // A dense cache with MAGMA_FA_GQA_G query heads per cache head: fa_gqa reads each position once per
    // cache head. Its simdgroups are fixed and the chunks past a query's own blocks hidden, so a
    // draft's queries walk the last one's blocks in one launch and each gets what it gets alone.
    // fa_gqa_sparse does the same over the index lists of a sparse read (fa_gqa_sparse_q8 from the
    // 8-bit cache's blocks): a query's sums follow from its own list alone, so a step's sparse
    // queries go in one launch too. A prompt's sparse queries (two or more, not a step's) take
    // fa_gqa_sparse_p, each walking its whole list in one workgroup. The sparse kernels read no mask.
    const int gqa_heads = n_head == n_head_kv * MAGMA_FA_GQA_G;
    const int gqa = nwg > 1 && gqa_heads, gqa_sparse = gqa && sparse;
    const uint32_t mask_rows = gqa_sparse || gqa_whole ? n_dense : n_q;
    // The halves the dense queries read: the whole cache, or with q8 the first n_dense queries' blocks.
    const uint64_t f16_rows = !q8 ? n_kv : n_dense ? (pos + n_dense - 1) / ncpsg * ncpsg + ncpsg : 0;
    const uint64_t q8_row = (uint64_t)n_head_kv * magma_k_q8_bytes(head);
    if (!fits(q, (n_q - 1) * q_row + ((uint64_t)(n_head - 1) * q_stride + head) * f, "flash_attn q", err, err_len) ||
        (f16_rows && (!fits(k, f16_rows * kv_row, "flash_attn k", err, err_len) ||
                      !fits(v, f16_rows * kv_row, "flash_attn v", err, err_len))) ||
        (q8 && (!fits(kq, n_kv * q8_row, "flash_attn q8_0 k", err, err_len) ||
                !fits(vq, n_kv * q8_row, "flash_attn q8_0 v", err, err_len))) ||
        (mask_rows && !fits(mask, mask_rows * mask_row, "flash_attn mask", err, err_len)) ||
        (sparse && !fits(idx, magma_k_flash_attn_idx_bytes(n_q, n_sel), "flash_attn index lists", err, err_len)) ||
        (nwg > 1 && !fits(tmp, magma_k_flash_attn_tmp_bytes(n_q, n_head), "flash_attn tmp", err, err_len)) ||
        !fits(y, (uint64_t)n_q * n_head * head * f, "flash_attn output", err, err_len))
        return -1;
    const magma_arg ks = q8 ? kq : k, vs = q8 ? vq : v;  // what the sparse queries read
    const uint64_t ks_align = q8 ? sizeof(uint16_t) : 16;  // a q8_0 block's f16 step, or 8 halves a lane
    if ((gqa_sparse || gqa_whole) && (ks.offset % ks_align || vs.offset % ks_align)) {
        snprintf(err, err_len, "flash_attn: the sparse read's caches at offsets %llu and %llu, not %llu-byte aligned",
                 (unsigned long long)ks.offset, (unsigned long long)vs.offset, (unsigned long long)ks_align);
        return -1;
    }
    if (!sparse && gqa)
        return fa_gqa(b, n_head, n_head_kv, q_stride, n_q, mask_row, (int32_t)n_kv, 0, 0, 0, scale, q, k, v, mask, tmp,
                      y, gated, err, err_len);
    if (gqa_whole || (!steps && gqa_sparse))
        return fa_gqa(b, n_head, n_head_kv, q_stride, n_q, 0, padded, padded, q8, gqa_whole, scale, q, ks, vs, idx, tmp,
                      y, gated, err, err_len);
    if (!steps) {
        const int32_t walk = sparse ? padded : (int32_t)n_kv;
        return fa_vec(b, n_head, n_head_kv, q_stride, n_q, mask_row, walk, sparse, q8, nwg, fa_vec_nsg(nwg, walk), scale,
                      q, q8 ? kq : k, q8 ? vq : v, mask, idx, tmp, y, gated, err, err_len);
    }
    // A query alone walks its own blocks (or its index list) with the simdgroups that length gets,
    // the simdgroup and workgroup of each chunk following from them: the queries go in runs of
    // equal simdgroups, each run walking its last query's blocks, the others' extra chunks hidden.
    // A sparse step's first n_dense queries, before the indexer's first sparse position, attend
    // through their mask rows over their own blocks as each alone does there (fa_gqa's walk ending
    // at the last of them); the runs below then start at the first sparse query.
    const uint64_t tmp_q = magma_k_flash_attn_tmp_bytes(1, n_head), y_q = (uint64_t)n_head * head * f;
    uint32_t r0 = 0;
    if (n_dense && gqa) {
        const int32_t walk = (int32_t)((pos + n_dense - 1) / ncpsg * ncpsg + ncpsg);
        if (fa_gqa(b, n_head, n_head_kv, q_stride, n_dense, mask_row, walk, 0, 0, 0, scale, q, k, v, mask, tmp, y, gated,
                   err, err_len))
            return -1;
        r0 = n_dense;
    }
    if (gqa_sparse)
        return fa_gqa(b, n_head, n_head_kv, q_stride, n_q - r0, 0, padded, padded, q8, 0, scale, fa_at(q, r0 * q_row), ks,
                      vs, fa_at(idx, r0 * (uint64_t)padded * sizeof(int32_t)), fa_at(tmp, r0 * tmp_q),
                      fa_at(y, r0 * y_q), gated, err, err_len);
    for (uint32_t r1; r0 < n_q; r0 = r1) {
        const int sp = sparse && r0 >= n_dense;
        const int32_t own0 = sp ? padded : (int32_t)((pos + r0) / ncpsg * ncpsg + ncpsg);
        const int32_t nsg = fa_vec_nsg(nwg, own0);
        int32_t walk = own0;
        for (r1 = r0 + 1; r1 < n_q && (sparse && r1 >= n_dense) == sp; r1++) {
            const int32_t own = sp ? padded : (int32_t)((pos + r1) / ncpsg * ncpsg + ncpsg);
            if (fa_vec_nsg(nwg, own) != nsg) break;
            walk = own;
        }
        if (fa_vec(b, n_head, n_head_kv, q_stride, r1 - r0, mask_row, walk, sp, sp && q8, nwg, nsg, scale,
                   fa_at(q, r0 * q_row), sp && q8 ? kq : k, sp && q8 ? vq : v, fa_at(mask, r0 * mask_row),
                   fa_at(idx, sp ? r0 * (uint64_t)padded * sizeof(int32_t) : 0), fa_at(tmp, r0 * tmp_q),
                   fa_at(y, r0 * y_q), gated, err, err_len))
            return -1;
    }
    return 0;
}

int magma_k_flash_attn(magma_batch *b, uint32_t head, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                     uint32_t n_q, uint32_t n_kv, float scale, magma_arg q, magma_arg k, magma_arg v, magma_arg mask,
                     magma_arg tmp, magma_arg y, char *err, size_t err_len) {
    return flash_attn(b, head, n_head, n_head_kv, q_stride, n_q, n_kv, 0, 0, 0, 0, scale, q, k, v, k, v, 0, mask, q, tmp,
                      y, 0, err, err_len);
}

int magma_k_flash_attn_sparse(magma_batch *b, uint32_t head, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                            uint32_t n_q, uint32_t n_kv, uint32_t n_sel, float scale, magma_arg q, magma_arg k, magma_arg v,
                            magma_arg mask, magma_arg idx, magma_arg tmp, magma_arg y, int gated, char *err,
                            size_t err_len) {
    if (n_sel == 0) {
        snprintf(err, err_len, "flash_attn_sparse: no visible cell");
        return -1;
    }
    return flash_attn(b, head, n_head, n_head_kv, q_stride, n_q, n_kv, n_sel, 0, 0, 0, scale, q, k, v, k, v, 0, mask, idx,
                      tmp, y, gated, err, err_len);
}

int magma_k_flash_attn_sparse_q8(magma_batch *b, uint32_t head, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                                 uint32_t n_q, uint32_t n_kv, uint32_t n_sel, float scale, magma_arg q, magma_arg kq,
                                 magma_arg vq, magma_arg mask, magma_arg idx, magma_arg tmp, magma_arg y, int gated,
                                 char *err, size_t err_len) {
    return flash_attn(b, head, n_head, n_head_kv, q_stride, n_q, n_kv, n_sel, 0, 0, 0, scale, q, kq, vq, kq, vq, 1, mask,
                      idx, tmp, y, gated, err, err_len);
}

int magma_k_flash_attn_steps(magma_batch *b, uint32_t head, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                           uint32_t n_q, uint32_t pos, uint32_t n_kv, uint32_t n_sel, uint32_t n_dense, float scale,
                           magma_arg q, magma_arg k, magma_arg v, magma_arg mask, magma_arg idx, magma_arg tmp, magma_arg y,
                           int gated, char *err, size_t err_len) {
    return flash_attn(b, head, n_head, n_head_kv, q_stride, n_q, n_kv, n_sel, n_dense, 1, pos, scale, q, k, v, k, v, 0,
                      mask, idx, tmp, y, gated, err, err_len);
}

int magma_k_flash_attn_steps_q8(magma_batch *b, uint32_t head, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                                uint32_t n_q, uint32_t pos, uint32_t n_kv, uint32_t n_sel, uint32_t n_dense, float scale,
                                magma_arg q, magma_arg k, magma_arg v, magma_arg kq, magma_arg vq, magma_arg mask,
                                magma_arg idx, magma_arg tmp, magma_arg y, int gated, char *err, size_t err_len) {
    return flash_attn(b, head, n_head, n_head_kv, q_stride, n_q, n_kv, n_sel, n_dense, 1, pos, scale, q, k, v, kq, vq, 1,
                      mask, idx, tmp, y, gated, err, err_len);
}

int magma_k_swiglu(magma_batch *b, uint32_t n, magma_arg g, magma_arg u, magma_arg y, char *err, size_t err_len) {
    if (n == 0 || n > INT32_MAX) {
        snprintf(err, err_len, "swiglu: %u values", n);
        return -1;
    }
    if (!fits(g, (uint64_t)n * sizeof(float), "swiglu gate", err, err_len) ||
        !fits(u, (uint64_t)n * sizeof(float), "swiglu up", err, err_len) ||
        !fits(y, (uint64_t)n * sizeof(float), "swiglu output", err, err_len))
        return -1;
    const magma_kargs_swiglu args = {.n = (int32_t)n};
    const magma_arg bufs[] = {g, u, y};
    const magma_dispatch d = {
        .kernel = "swiglu",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {n, 1, 1},
        .group = {256, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

// One simdgroup holds every logit of a token in registers, and each of its lanes one chosen expert.
static int route_fits(uint32_t n_expert, uint32_t n_used, uint32_t n_norm, uint32_t n_tok, magma_arg logits,
                      magma_arg ids, magma_arg weights, char *err, size_t err_len) {
    if (n_expert == 0 || n_expert > MAGMA_ROUTE_MAX_EXPERTS || n_used == 0 || n_used > n_norm || n_norm > n_expert ||
        n_norm > 32 || n_tok == 0) {
        snprintf(err, err_len, "route: %u tokens, %u of %u experts over the sum of %u (at most 32 of %d)", n_tok,
                 n_used, n_expert, n_norm, MAGMA_ROUTE_MAX_EXPERTS);
        return 0;
    }
    return fits(logits, (uint64_t)n_tok * n_expert * sizeof(float), "route logits", err, err_len) &&
           fits(ids, (uint64_t)n_tok * n_used * sizeof(int32_t), "route ids", err, err_len) &&
           fits(weights, (uint64_t)n_tok * n_used * sizeof(float), "route weights", err, err_len);
}

static int route_launch(magma_batch *b, const char *kernel, uint32_t n_expert, uint32_t n_used, uint32_t n_norm,
                        uint32_t n_tok, uint32_t n_groups, const magma_arg *bufs, uint32_t n_bufs, char *err,
                        size_t err_len) {
    const magma_kargs_route args = {.n_expert = (int32_t)n_expert, .n_used = (int32_t)n_used,
                                  .min_sum = MAGMA_MOE_MIN_WEIGHT_SUM, .n_tok = (int32_t)n_tok,
                                  .n_norm = (int32_t)n_norm};
    const magma_dispatch d = {
        .kernel = kernel,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = n_bufs,
        .grid = {n_groups, 1, 1},
        .group = {32, 1, 1},
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_route(magma_batch *b, uint32_t n_expert, uint32_t n_used, uint32_t n_norm, uint32_t n_tok, magma_arg logits,
                magma_arg ids, magma_arg weights, char *err, size_t err_len) {
    if (!route_fits(n_expert, n_used, n_norm, n_tok, logits, ids, weights, err, err_len)) return -1;
    const magma_arg bufs[] = {logits, ids, weights};
    return route_launch(b, "moe_route", n_expert, n_used, n_norm, n_tok, n_tok, bufs, 3, err, err_len);
}

int magma_k_route_pair(magma_batch *b, uint32_t n_expert, uint32_t n_used, uint32_t n_norm, uint32_t n_tok,
                     magma_arg logits, magma_arg ids, magma_arg weights, magma_arg guess_logits, magma_arg guess_ids,
                     magma_arg guess_weights, uint32_t n_guess, char *err, size_t err_len) {
    if (n_guess != 1 && n_guess != n_tok) {
        snprintf(err, err_len, "route_pair: %u guesses for %u tokens, not 1 or one a token", n_guess, n_tok);
        return -1;
    }
    if (!route_fits(n_expert, n_used, n_norm, n_tok, logits, ids, weights, err, err_len) ||
        !route_fits(n_expert, n_used, n_norm, n_guess, guess_logits, guess_ids, guess_weights, err, err_len))
        return -1;
    const magma_arg bufs[] = {logits, ids, weights, guess_logits, guess_ids, guess_weights};
    return route_launch(b, "moe_route_pair", n_expert, n_used, n_norm, n_tok, n_tok + n_guess, bufs, 6, err, err_len);
}

// Threads per moe_combine threadgroup, 4 values each: 1,024 values, so a token of 2,048 spreads over 2
// threadgroups. A multiple of 32 (one partial sum per simdgroup), at most 1,024 (32 partial sums).
#define MOE_COMBINE_THREADS 256

int magma_k_moe_combine(magma_batch *b, uint32_t n, uint32_t n_used, uint32_t n_tok, magma_arg down, magma_arg weights,
                      magma_arg shared, magma_arg gate_inp, magma_arg x, magma_arg y, char *err, size_t err_len) {
    if (n == 0 || n % 4 != 0 || n_used == 0 || n_tok == 0 || (uint64_t)n * n_used > INT32_MAX) {
        snprintf(err, err_len, "moe_combine: %u tokens of %u slots of %u values (a multiple of 4)", n_tok, n_used, n);
        return -1;
    }
    // The kernel reads and writes float4: every buffer's rows start 16-byte aligned.
    const magma_arg vec4[] = {down, shared, gate_inp, x, y};
    for (size_t k = 0; k < sizeof vec4 / sizeof vec4[0]; k++)
        if (vec4[k].offset % 16 != 0) {
            snprintf(err, err_len, "moe_combine: buffer %zu at offset %llu, not 16-byte aligned", k,
                     (unsigned long long)vec4[k].offset);
            return -1;
        }
    const uint64_t row = (uint64_t)n * sizeof(float);
    if (!fits(down, (uint64_t)n_tok * n_used * row, "moe_combine experts", err, err_len) ||
        !fits(weights, (uint64_t)n_tok * n_used * sizeof(float), "moe_combine weights", err, err_len) ||
        !fits(shared, n_tok * row, "moe_combine shared expert", err, err_len) ||
        !fits(gate_inp, row, "moe_combine shared gate", err, err_len) ||
        !fits(x, n_tok * row, "moe_combine input", err, err_len) ||
        !fits(y, n_tok * row, "moe_combine output", err, err_len))
        return -1;
    const magma_kargs_moe_combine args = {.n = (int32_t)n, .n_used = (int32_t)n_used};
    const magma_arg bufs[] = {down, weights, shared, gate_inp, x, y};
    const magma_dispatch d = {
        .kernel = "moe_combine",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 6,
        .grid = {(n / 4 + MOE_COMBINE_THREADS - 1) / MOE_COMBINE_THREADS, n_tok, 1},
        .group = {MOE_COMBINE_THREADS, 1, 1},
        .shmem = 32 * sizeof(float),  // one partial sum of the gate per simdgroup
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_exl3_mcg(magma_batch *b, uint32_t ncols, uint32_t nrows, uint32_t n_vec, int levels, float scale2,
                     uint32_t nsg, magma_arg w, magma_arg w2, magma_arg x, magma_arg y, char *err, size_t err_len) {
    static const char *const names[2][9] = {
        {[1] = "kernel_mul_mv_exl3_mcg_q1", [4] = "kernel_mul_mv_exl3_mcg_q4", [8] = "kernel_mul_mv_exl3_mcg_q8"},
        {[1] = "kernel_mul_mv_exl3_mcg2_q1", [4] = "kernel_mul_mv_exl3_mcg2_q4", [8] = "kernel_mul_mv_exl3_mcg2_q8"},
    };
    if (ncols == 0 || nrows == 0 || ncols % MAGMA_EXL3_TILE || nrows % MAGMA_EXL3_TILE || ncols > INT32_MAX ||
        nrows > INT32_MAX || n_vec > 8 || !names[0][n_vec] || (levels != 1 && levels != 2) ||
        (nsg != 1 && nsg != 2 && nsg != 4)) {
        snprintf(err, err_len, "exl3: %u x %u, %u vectors, %d levels, %u simdgroups", nrows, ncols, n_vec, levels, nsg);
        return -1;
    }
    const uint64_t wbytes = (uint64_t)nrows / MAGMA_EXL3_TILE * (ncols / MAGMA_EXL3_TILE) * MAGMA_EXL3_TILE_WORDS * 4;
    if (!fits(w, wbytes, "exl3 weights", err, err_len) ||
        (levels == 2 && !fits(w2, wbytes, "exl3 second stream", err, err_len)) ||
        !fits(x, (uint64_t)n_vec * ncols * sizeof(float), "exl3 input", err, err_len) ||
        !fits(y, (uint64_t)n_vec * nrows * sizeof(float), "exl3 output", err, err_len))
        return -1;
    const magma_kargs_exl3 args = {.ncols = (int32_t)ncols, .nrows = (int32_t)nrows, .scale2 = scale2};
    const magma_arg bufs[] = {w, levels == 2 ? w2 : w, x, y};
    const uint32_t tile_rows = nrows / MAGMA_EXL3_TILE;
    const magma_dispatch d = {
        .kernel = names[levels - 1][n_vec],
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 4,
        .grid = {(tile_rows + nsg - 1) / nsg, 1, 1},
        .group = {32, nsg, 1},
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_had128(magma_batch *b, uint32_t n, uint32_t n_vec, magma_arg x, magma_arg sign, magma_arg y, char *err,
                   size_t err_len) {
    if (n == 0 || n % 128 || n > INT32_MAX || n_vec == 0 || n_vec > 65535) {
        snprintf(err, err_len, "had128: %u values, %u vectors", n, n_vec);
        return -1;
    }
    if (!fits(x, (uint64_t)n_vec * n * sizeof(float), "had128 input", err, err_len) ||
        !fits(sign, (uint64_t)n * 2, "had128 signs", err, err_len) ||
        !fits(y, (uint64_t)n_vec * n * sizeof(float), "had128 output", err, err_len))
        return -1;
    const magma_kargs_had128 args = {.n = (int32_t)n};
    const magma_arg bufs[] = {x, sign, y};
    const magma_dispatch d = {
        .kernel = "kernel_had128",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {n / 128, n_vec, 1},
        .group = {32, 1, 1},
    };
    return magma_batch_add(b, &d, err, err_len);
}

_Static_assert(MAGMA_EXL3_ROWS == MAGMA_EXL3_BLOCK, "a threadgroup turns whole blocks");

// The checks the EXL3 launchers share: m's shape and buffers, and n_tok tokens' x of x_size bytes a value.
static int exl3_fits(const char *what, const magma_k_exl3 *m, uint32_t n_tok, char *err, size_t err_len) {
    const uint64_t rows = m->n_expert, half = sizeof(uint16_t);
    uint64_t pool;
    if ((m->bits != 2 && m->bits != 3) || m->n_embd == 0 || m->n_ff == 0 || m->n_embd % MAGMA_EXL3_ROWS || m->n_ff % MAGMA_EXL3_ROWS ||
        (uint64_t)m->n_embd * m->n_expert > INT32_MAX || (uint64_t)m->n_ff * m->n_expert > INT32_MAX || m->n_expert == 0 ||
        m->n_expert > 1024 || m->n_used == 0 || m->n_used > MM_ID_MAX_USED || m->n_slot == 0 || m->n_slot > INT32_MAX ||
        n_tok == 0 || n_tok > INT32_MAX / m->n_used || m->expert_bytes % 4 ||
        m->expert_bytes < (uint64_t)m->n_embd * m->n_ff * m->bits / 8 ||
        __builtin_mul_overflow((uint64_t)m->n_slot, m->expert_bytes, &pool)) {
        snprintf(err, err_len, "%s: %u by %u at %u bits, %u of %u experts for %u tokens, %u slots of %llu bytes", what,
                 m->n_embd, m->n_ff, m->bits, m->n_used, m->n_expert, n_tok, m->n_slot, (unsigned long long)m->expert_bytes);
        return -1;
    }
    return fits(m->gate, pool, "exl3 gate", err, err_len) && fits(m->up, pool, "exl3 up", err, err_len) &&
                   fits(m->down, pool, "exl3 down", err, err_len) &&
                   fits(m->slots, rows * sizeof(int32_t), "exl3 slot table", err, err_len) &&
                   fits(m->su, m->n_embd * half, "exl3 input scales", err, err_len) &&
                   fits(m->sv_gate, rows * m->n_ff * half, "exl3 gate scales", err, err_len) &&
                   fits(m->sv_up, rows * m->n_ff * half, "exl3 up scales", err, err_len) &&
                   fits(m->su_down, rows * m->n_ff * half, "exl3 down input scales", err, err_len) &&
                   fits(m->sv_down, rows * m->n_embd * half, "exl3 down scales", err, err_len)
               ? 0
               : -1;
}

static magma_kargs_exl3_id exl3_args(const magma_k_exl3 *m, int down) {
    return (magma_kargs_exl3_id){
        .ncols = (int32_t)(down ? m->n_ff : m->n_embd),
        .nrows = (int32_t)(down ? m->n_embd : m->n_ff),
        .n_used = (int32_t)m->n_used,
        .n_expert = (int32_t)m->n_expert,
        .n_slot = (int32_t)m->n_slot,
        .words = m->expert_bytes / 4,
    };
}

int magma_k_exl3_in(magma_batch *b, const magma_k_exl3 *m, uint32_t n_tok, int half, magma_arg x, magma_arg y,
                    char *err, size_t err_len) {
    const uint64_t n = (uint64_t)n_tok * m->n_embd;
    if (exl3_fits("exl3 input", m, n_tok, err, err_len) || !fits(x, n * sizeof(float), "exl3 input", err, err_len) ||
        !fits(y, n * (half ? sizeof(uint16_t) : sizeof(float)), "exl3 turned input", err, err_len))
        return -1;
    const magma_kargs_exl3_id args = exl3_args(m, 0);
    const magma_arg bufs[] = {x, m->su, y};
    const magma_dispatch d = {
        .kernel = half ? "moe_exl3_in_h" : "moe_exl3_in",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {m->n_embd / MAGMA_EXL3_ROWS, n_tok, 1},
        .group = {32, 1, 1},
    };
    return magma_batch_add(b, &d, err, err_len);
}

// The kernels of a decode step by bits, 2 and 3, and by product: one token's, then a class of runs' each.
#define EXL3_STEP(k) {k "_1", k "_r1", k "_r2", k "_r3", k "_r4", k "_r6", k "_r8"}
// A layer at 2 bits with experts at 3 beside it (three).
static const char *const exl3_mixed[2][1 + MAGMA_MOE_CLASSES] = {EXL3_STEP("moe_exl3_gux"), EXL3_STEP("moe_exl3_downx")};
static const char *const exl3_kernel[2][2][1 + MAGMA_MOE_CLASSES] = {
    {EXL3_STEP("moe_exl3_gu"), EXL3_STEP("moe_exl3_down")}, {EXL3_STEP("moe_exl3_gu3"), EXL3_STEP("moe_exl3_down3")}};

// The gate and up, or the down, of a decode step: one launch for one token's ids, one a class of runs
// otherwise, together in a concurrent group.
static int exl3_step(magma_batch *b, const magma_k_exl3 *m, int down, uint32_t n_tok, const magma_arg *bufs,
                     uint32_t n_bufs, magma_arg runs, char *err, size_t err_len) {
    magma_kargs_exl3_id args = exl3_args(m, down);
    const uint32_t classes = n_tok == 1 ? 1 : MAGMA_MOE_CLASS(n_tok) + 1;
    int rc = 0;
    if (classes > 1) magma_batch_concurrent(b, 1);
    for (uint32_t left = classes; left > 0 && !rc; left--) {  // the widest first, as magma_k_matvec_id_runs
        const uint32_t c = left - 1;
        args.cls = (int32_t)c;
        const magma_arg grid = {runs.buf, runs.offset + offsetof(magma_moe_runs, grid) +
                                              (down * MAGMA_MOE_CLASSES + c) * 3 * sizeof(uint32_t)};
        const magma_dispatch d = {
            .kernel = (m->three[0].buf ? exl3_mixed[down] : exl3_kernel[m->bits - 2][down])[n_tok == 1 ? 0 : 1 + c],
            .consts = &args,
            .consts_len = sizeof args,
            .args = bufs,
            .n_args = n_bufs,
            .grid = {(uint32_t)args.nrows / MAGMA_EXL3_ROWS, n_tok * m->n_used, 1},
            .group = {32, 8, 1},
            .shmem = (down ? 1 : 2) * moe_run_width[c] * MAGMA_EXL3_ROWS * sizeof(float),
            .indirect = n_tok == 1 ? NULL : &grid,
        };
        rc = magma_batch_add(b, &d, err, err_len);
    }
    if (classes > 1) magma_batch_concurrent(b, 0);
    return rc;
}

int magma_k_exl3_step(magma_batch *b, const magma_k_exl3 *m, uint32_t n_tok, magma_arg xr, magma_arg ids, magma_arg runs,
                      magma_arg g, magma_arg y, char *err, size_t err_len) {
    if (exl3_fits("exl3 step", m, n_tok, err, err_len)) return -1;
    if (n_tok > MAGMA_MATVEC_MAX_TOK || n_tok * m->n_used > MAGMA_MOE_IDS) {
        snprintf(err, err_len, "exl3 step: %u tokens of %u experts", n_tok, m->n_used);
        return -1;
    }
    const uint64_t n = (uint64_t)n_tok * m->n_used;
    if (!fits(xr, (uint64_t)n_tok * m->n_embd * sizeof(float), "exl3 turned input", err, err_len) ||
        !fits(ids, n * sizeof(int32_t), "exl3 ids", err, err_len) ||
        (n_tok > 1 && !fits(runs, magma_k_moe_runs_bytes(), "exl3 runs", err, err_len)) ||
        !fits(g, n * m->n_ff * sizeof(float), "exl3 gate and up", err, err_len) ||
        !fits(y, n * m->n_embd * sizeof(float), "exl3 output", err, err_len))
        return -1;
    // One token's kernels read its ids; the others the list, whose head stands in the ids' place.
    const magma_arg list = n_tok == 1 ? ids : runs,
                    entries = n_tok == 1 ? ids : (magma_arg){runs.buf, runs.offset + sizeof(magma_moe_runs)};
    const magma_arg gu[] = {m->gate, m->up, m->sv_gate, m->sv_up, m->su_down, xr, m->slots, g, list, entries,
                            m->three[0], m->three[1], m->three[3]};
    const magma_arg down[] = {m->down, m->sv_down, g, m->slots, y, list, entries, m->three[2], m->three[3]};
    const uint32_t mix = m->three[0].buf != NULL;
    return exl3_step(b, m, 0, n_tok, gu, 10 + 3 * mix, runs, err, err_len) ||
                   exl3_step(b, m, 1, n_tok, down, 7 + 2 * mix, runs, err, err_len)
               ? -1
               : 0;
}

int magma_k_exl3_late(magma_batch *b, const magma_k_exl3 *m, uint32_t n_tok, magma_arg xr, magma_arg late, magma_arg g,
                      magma_arg y, char *err, size_t err_len) {
    if (exl3_fits("exl3 late", m, n_tok, err, err_len)) return -1;
    if (n_tok < 2 || n_tok > MAGMA_MATVEC_MAX_TOK || n_tok * m->n_used > MAGMA_MOE_IDS) {
        snprintf(err, err_len, "exl3 late: %u tokens of %u experts", n_tok, m->n_used);
        return -1;
    }
    const uint64_t n = (uint64_t)n_tok * m->n_used;
    if (!fits(xr, (uint64_t)n_tok * m->n_embd * sizeof(float), "exl3 turned input", err, err_len) ||
        !fits(late, magma_k_moe_runs_bytes(), "exl3 late runs", err, err_len) ||
        !fits(g, n * m->n_ff * sizeof(float), "exl3 gate and up", err, err_len) ||
        !fits(y, n * m->n_embd * sizeof(float), "exl3 output", err, err_len))
        return -1;
    const magma_arg entries = {late.buf, late.offset + sizeof(magma_moe_runs)};
    const magma_arg gu[] = {m->gate, m->up, m->sv_gate, m->sv_up, m->su_down, xr, m->slots, g, late, entries};
    const magma_arg down[] = {m->down, m->sv_down, g, m->slots, y, late, entries};
    for (int d = 0; d < 2; d++) {
        magma_kargs_exl3_id args = exl3_args(m, d);
        args.cls = 0;
        const magma_arg grid = {late.buf, late.offset + offsetof(magma_moe_runs, grid) +
                                              (uint64_t)d * MAGMA_MOE_CLASSES * 3 * sizeof(uint32_t)};
        const magma_dispatch k = {
            .kernel = exl3_kernel[m->bits - 2][d][1],
            .consts = &args,
            .consts_len = sizeof args,
            .args = d ? down : gu,
            .n_args = d ? 7 : 10,
            .grid = {(uint32_t)args.nrows / MAGMA_EXL3_ROWS, n_tok * m->n_used, 1},
            .group = {32, 8, 1},
            .shmem = (d ? 1 : 2) * moe_run_width[0] * MAGMA_EXL3_ROWS * sizeof(float),
            .indirect = &grid,
        };
        if (magma_batch_add(b, &k, err, err_len)) return -1;
    }
    return 0;
}

int magma_k_exl3_prompt(magma_batch *b, const magma_k_exl3 *m, uint32_t n_tok, magma_arg xr, magma_arg scratch,
                        magma_arg g, magma_arg y, char *err, size_t err_len) {
    if (exl3_fits("exl3 prompt", m, n_tok, err, err_len)) return -1;
    const uint64_t n = (uint64_t)n_tok * m->n_used;
    if (!fits(xr, (uint64_t)n_tok * m->n_embd * sizeof(uint16_t), "exl3 turned input", err, err_len) ||
        !fits(scratch, magma_k_matmul_id_scratch_bytes(n_tok, m->n_used, m->n_expert), "exl3 grouping", err, err_len) ||
        !fits(g, n * m->n_ff * sizeof(uint16_t), "exl3 gate and up", err, err_len) ||
        !fits(y, n * m->n_embd * sizeof(float), "exl3 output", err, err_len))
        return -1;
    const magma_arg entries = {scratch.buf, scratch.offset + mm_id_entries_at(n_tok, m->n_used, m->n_expert, NULL)};
    const uint32_t tiles = (uint32_t)mm_id_max_tiles(n_tok, m->n_used, m->n_expert);
    // One turned input a token for gate and up, one a token and slot for the down.
    ggml_metal_kargs_mul_mm_id args = {
        .ne00 = (int32_t)m->n_embd,
        .ne02 = (int32_t)m->n_slot,
        .nb02 = m->expert_bytes,
        .ne11 = 1,
        .nb11 = m->n_embd * sizeof(uint16_t),
        .nb12 = m->n_embd * sizeof(uint16_t),
        .ne20 = (int32_t)m->n_used,
        .ne0 = (int32_t)m->n_ff,
        .ne1 = (int32_t)m->n_used,
    };
    const magma_arg gu[] = {m->gate, m->up, m->sv_gate, m->sv_up, m->su_down, xr, scratch, entries, m->slots, g,
                            m->three[0], m->three[1], m->three[3]};
    const uint32_t mix = m->three[0].buf != NULL;
    const magma_dispatch d_gu = {
        .kernel = mix ? "moe_exl3_mm_gux" : m->bits == 3 ? "moe_exl3_mm_gu3" : "moe_exl3_mm_gu",
        .consts = &args,
        .consts_len = sizeof args,
        .args = gu,
        .n_args = 10 + 3 * mix,
        .grid = {tiles, m->n_ff / MAGMA_EXL3_ROWS, 1},
        .group = {32, 8, 1},
        .shmem = 8 * 32 * 40 * sizeof(uint16_t),  // MM_GU_LD halves a stage row; the 64 by 128 sums fit
    };
    if (magma_batch_add(b, &d_gu, err, err_len)) return -1;
    args.ne00 = (int32_t)m->n_ff, args.ne0 = (int32_t)m->n_embd;
    args.ne11 = (int32_t)m->n_used;
    args.nb11 = m->n_ff * sizeof(uint16_t), args.nb12 = args.nb11 * m->n_used;
    const magma_arg down[] = {m->down, m->sv_down, g, scratch, entries, m->slots, y, m->three[2], m->three[3]};
    const magma_dispatch d_down = {
        .kernel = mix ? "moe_exl3_mm_downx" : m->bits == 3 ? "moe_exl3_mm_down3" : "moe_exl3_mm_down",
        .consts = &args,
        .consts_len = sizeof args,
        .args = down,
        .n_args = 7 + 2 * mix,
        .grid = {tiles, m->n_embd / MAGMA_EXL3_ROWS, 1},
        .group = {32, 4, 1},
        .shmem = 32 * MAGMA_EXL3_ROWS * sizeof(float),  // the sums, over the stages
    };
    return magma_batch_add(b, &d_down, err, err_len);
}

int magma_k_add(magma_batch *b, uint32_t n, magma_arg x1, magma_arg x2, magma_arg y, char *err, size_t err_len) {
    if (n == 0 || n > INT32_MAX) {
        snprintf(err, err_len, "add: %u values", n);
        return -1;
    }
    if (!fits(x1, (uint64_t)n * sizeof(float), "add first input", err, err_len) ||
        !fits(x2, (uint64_t)n * sizeof(float), "add second input", err, err_len) ||
        !fits(y, (uint64_t)n * sizeof(float), "add output", err, err_len))
        return -1;
    const magma_kargs_add args = {.n = (int32_t)n};
    const magma_arg bufs[] = {x1, x2, y};
    const magma_dispatch d = {
        .kernel = "add",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 3,
        .grid = {n, 1, 1},
        .group = {256, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_copy_rows(magma_batch *b, uint32_t n, uint32_t rows, magma_arg x, uint32_t x_stride, magma_arg y,
                    uint32_t y_stride, char *err, size_t err_len) {
    const uint64_t last_x = (uint64_t)(rows - 1) * x_stride, last_y = (uint64_t)(rows - 1) * y_stride;
    if (n == 0 || rows == 0 || (uint64_t)n * rows > INT32_MAX || x_stride > INT32_MAX || y_stride > INT32_MAX ||
        (rows > 1 && y_stride < n)) {
        snprintf(err, err_len, "copy_rows: %u rows of %u values, strides %u and %u", rows, n, x_stride, y_stride);
        return -1;
    }
    if (!fits(x, (last_x + n) * sizeof(float), "copy_rows input", err, err_len) ||
        !fits(y, (last_y + n) * sizeof(float), "copy_rows output", err, err_len))
        return -1;
    // Overlapping rows would race: refused when x and y share a buffer and their spans meet.
    if (x.buf == y.buf && x.offset < y.offset + (last_y + n) * sizeof(float) &&
        y.offset < x.offset + (last_x + n) * sizeof(float)) {
        snprintf(err, err_len, "copy_rows: the input and output spans overlap");
        return -1;
    }
    const magma_kargs_copy_rows args = {
        .n = (int32_t)n, .rows = (int32_t)rows, .x_stride = (int32_t)x_stride, .y_stride = (int32_t)y_stride};
    const magma_arg bufs[] = {x, y};
    const magma_dispatch d = {
        .kernel = "copy_rows",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 2,
        .grid = {n * rows, 1, 1},
        .group = {256, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

// The shapes of qwen4exp's hyper-connection kernels: hc streams of n values, the bottleneck's
// rank and the down product's rows (rank, or rank + hc with the injection rows), for n_tok tokens;
// every thread index stays in 32 bits.
static int hc_shape(const char *what, uint32_t n, uint32_t hc, uint32_t rank, uint32_t rows, uint32_t n_tok,
                    char *err, size_t err_len) {
    if (n == 0 || hc == 0 || n_tok == 0 || (uint64_t)n * hc * n_tok > INT32_MAX || rank == 0 ||
        (rows != rank && rows != rank + hc) || (uint64_t)rows * n_tok > INT32_MAX) {
        snprintf(err, err_len, "%s: %u tokens of %u streams of %u values, rank %u, %u rows", what, n_tok, hc, n, rank,
                 rows);
        return -1;
    }
    return 0;
}

static int hc_dispatch(magma_batch *b, const char *kernel, const magma_kargs_hc *args, const magma_arg *bufs, uint32_t n_bufs,
                       uint32_t threads, char *err, size_t err_len) {
    const magma_dispatch d = {
        .kernel = kernel,
        .consts = args,
        .consts_len = sizeof *args,
        .args = bufs,
        .n_args = n_bufs,
        .grid = {threads, 1, 1},
        .group = {256, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

_Static_assert(MAGMA_K_RT_SPLIT <= MAGMA_HC_PARTS_MAX, "hc_bottleneck adds every partial sum the register tile leaves");
int magma_k_hc_bottleneck(magma_batch *b, uint32_t hc, uint32_t rank, uint32_t rows, uint32_t n_tok, uint32_t parts,
                        magma_arg lo, magma_arg bot, magma_arg inj, char *err, size_t err_len) {
    if (parts == 0 || parts > MAGMA_K_RT_SPLIT) {
        snprintf(err, err_len, "hc_bottleneck: %u partial sums, 1 to %d", parts, MAGMA_K_RT_SPLIT);
        return -1;
    }
    const uint64_t lo_len = (uint64_t)parts * rows * n_tok * sizeof(float),
                   bot_len = (uint64_t)rank * n_tok * sizeof(float),
                   inj_len = (uint64_t)(rows - rank) * n_tok * sizeof(float);
    if (hc_shape("hc_bottleneck", 1, hc, rank, rows, n_tok, err, err_len) ||
        !fits(lo, lo_len, "hc_bottleneck values", err, err_len) ||
        !fits(bot, bot_len, "hc_bottleneck output", err, err_len) ||
        !fits(inj, inj_len, "hc_bottleneck injections", err, err_len))
        return -1;
    // Past one token a thread's output lands where another thread reads its input.
    if (n_tok > 1 && (overlaps(lo, lo_len, bot, bot_len) || overlaps(lo, lo_len, inj, inj_len))) {
        snprintf(err, err_len, "hc_bottleneck: %u tokens in place", n_tok);
        return -1;
    }
    const magma_kargs_hc args = {.n = 1,
                                 .hc = (int32_t)hc,
                                 .rank = (int32_t)rank,
                                 .rows = (int32_t)rows,
                                 .n_tok = (int32_t)n_tok,
                                 .parts = (int32_t)parts};
    const magma_arg bufs[] = {lo, bot, inj};
    return hc_dispatch(b, "hc_bottleneck", &args, bufs, 3, rows * n_tok, err, err_len);
}

int magma_k_hc_mixed(magma_batch *b, uint32_t n, uint32_t hc, uint32_t n_tok, magma_arg x, magma_arg g, magma_arg y, char *err,
                   size_t err_len) {
    const uint64_t streams = (uint64_t)hc * n * n_tok * sizeof(float);
    if (hc_shape("hc_mixed", n, hc, 1, 1, n_tok, err, err_len) || !fits(x, streams, "hc_mixed streams", err, err_len) ||
        !fits(g, streams, "hc_mixed gate", err, err_len) ||
        !fits(y, (uint64_t)n * n_tok * sizeof(float), "hc_mixed output", err, err_len))
        return -1;
    const magma_kargs_hc args = {.n = (int32_t)n, .hc = (int32_t)hc, .rank = 1, .rows = 1, .n_tok = (int32_t)n_tok};
    const magma_arg bufs[] = {x, g, y};
    return hc_dispatch(b, "hc_mixed", &args, bufs, 3, n * n_tok, err, err_len);
}

// kernel_mul_mm64_hc_mixed (ops.metal): kernel_mul_mm64's tile whose 64 rows are MM64_HC_CH
// channels of each of MM64_HC streams, the mixed streams of its channels written in its epilogue.
#define MM64_HC 4
#define MM64_HC_CH 16

// The kernel_mul_mm64_hc_mixed instantiation for type, NULL for a type without one.
static const char *mm64_hc_mixed_kernel(uint32_t type) {
    return type == MAGMA_T_Q8_0 ? "kernel_mul_mm64_hc_mixed_q8_0_f32" : NULL;
}

int magma_k_matmul_hc_mixed_fused(uint32_t type, uint32_t n, uint32_t hc, uint32_t n_tok) {
    return mm64_hc_mixed_kernel(type) && hc == MM64_HC && n % MM64_HC_CH == 0 && n_tok >= MM64_MIN_TOK;
}

int magma_k_matmul_hc_mixed(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t n, uint32_t hc, uint32_t n_tok,
                            magma_arg w, magma_arg x, magma_arg xn, magma_arg g, magma_arg y, char *err,
                            size_t err_len) {
    const char *k = mm64_hc_mixed_kernel(type);
    if (!magma_k_matmul_hc_mixed_fused(type, n, hc, n_tok))
        return magma_k_matmul(b, type, ncols, hc * n, n_tok, w, x, g, err, err_len) ||
                       magma_k_hc_mixed(b, n, hc, n_tok, xn, g, y, err, err_len)
                   ? -1
                   : 0;
    const mv_type *t;
    ggml_metal_kargs_mul_mm args;
    const uint64_t y_len = (uint64_t)n * n_tok * sizeof(float);
    // the streams xn have the product's shape, [n_tok][hc * n], so they stand for its output here
    if (mm_prepare(type, ncols, hc * n, n_tok, w, x, xn, &t, &args, err, err_len) != 0 ||
        hc_shape("matmul_hc_mixed", n, hc, 1, 1, n_tok, err, err_len) ||
        !fits(y, y_len, "matmul_hc_mixed output", err, err_len))
        return -1;
    // Other threadgroups still read the vectors and the streams while one writes its outputs.
    if (overlaps(y, y_len, xn, hc * y_len) || overlaps(y, y_len, x, (uint64_t)ncols * n_tok * sizeof(float))) {
        snprintf(err, err_len, "matmul_hc_mixed: the output overlaps an input");
        return -1;
    }
    const magma_arg bufs[] = {w, x, xn, y};
    const magma_dispatch d = {
        .kernel = k,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 4,
        .grid = {(n_tok + MM64_NR1 - 1) / MM64_NR1, n / MM64_HC_CH, 1},
        .group = {32, MM_NSG, 1},
        .shmem = MM64_SHMEM_BC,
    };
    return magma_batch_add(b, &d, err, err_len);
}

// kernel_mul_mv_q8_0_hc_mixed_f32 (ops.metal): a simdgroup per channel, its rows the channel's in
// each of MM64_HC streams, computed as launch_of's q8_0_sg kernels compute theirs.
#define MV_HC_KERNEL "kernel_mul_mv_q8_0_hc_mixed_f32"
#define MV_HC_ROWS_KERNELS "kernel_mul_mv_q8_0_sg_"
// kernel_mul_mv_q6_K_hc_mixed_f32 (ops.metal): the same for Q6_K rows of
// one block, each simdgroup's 4 rows computed as kernel_mul_mv_q6_K_k256_f32 computes its 2 N_R0_Q6_K.
#define MV_HC_Q6_K_KERNEL "kernel_mul_mv_q6_K_hc_mixed_f32"
#define MV_HC_Q6_K_ROWS_KERNEL "kernel_mul_mv_q6_K_k256_f32"

int magma_k_matvec_hc_mixed(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t n, uint32_t hc, uint32_t n_tok,
                            magma_arg w, magma_arg x, magma_arg xn, magma_arg g, magma_arg y, char *err,
                            size_t err_len) {
    const mv_type *t;
    mv_launch l;
    uint64_t row_bytes, read_bytes;
    if (hc_shape("matvec_hc_mixed", n, hc, 1, 1, n_tok, err, err_len) ||
        mv_shape(type, ncols, hc * n, 0, n_tok, &t, &l, &row_bytes, &read_bytes, err, err_len) != 0)
        return -1;
    // The fused kernels read the rows as the q8_0_sg kernels and the Q6_K one-block kernel do, so
    // only where those are the launch.
    const int q8 = type == MAGMA_T_Q8_0 && strncmp(l.kernel, MV_HC_ROWS_KERNELS, strlen(MV_HC_ROWS_KERNELS)) == 0;
    const int q6 = type == MAGMA_T_Q6_K && strcmp(l.kernel, MV_HC_Q6_K_ROWS_KERNEL) == 0;
    if (n_tok != 1 || !(q8 || q6) || hc != MM64_HC || n % (uint32_t)l.nsg != 0)
        return magma_k_matvec_n(b, type, ncols, hc * n, n_tok, w, x, g, err, err_len) ||
                       magma_k_hc_mixed(b, n, hc, n_tok, xn, g, y, err, err_len)
                   ? -1
                   : 0;
    const uint64_t y_len = (uint64_t)n * sizeof(float), x_len = (uint64_t)ncols * sizeof(float);
    if (!fits(w, read_bytes, "matvec_hc_mixed weights", err, err_len) ||
        !fits(x, x_len, "matvec_hc_mixed input", err, err_len) ||
        !fits(xn, hc * y_len, "matvec_hc_mixed streams", err, err_len) ||
        !fits(y, y_len, "matvec_hc_mixed output", err, err_len))
        return -1;
    // Other simdgroups still read the vector and the streams while one writes its output.
    if (overlaps(y, y_len, xn, hc * y_len) || overlaps(y, y_len, x, x_len)) {
        snprintf(err, err_len, "matvec_hc_mixed: the output overlaps an input");
        return -1;
    }
    const ggml_metal_kargs_mul_mv args = mv_args(type, ncols, hc * n, 1, row_bytes, &l);
    magma_fc fc[MV_N_FC];
    mv_constants(&l, fc);
    const magma_arg bufs[] = {w, x, xn, y};
    const magma_dispatch d = {
        .kernel = q6 ? MV_HC_Q6_K_KERNEL : MV_HC_KERNEL,
        .fc = fc,
        .n_fc = MV_N_FC,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 4,
        .grid = {n / (uint32_t)l.nsg, 1, 1},
        .group = {32, (uint32_t)l.nsg, 1},
    };
    return magma_batch_add(b, &d, err, err_len);
}

// The tile's (rt8) and rt1's mixed-stream kernels, NULL for a type without them; *ch is the tile's
// channels a group, 2 NF of rtile.metal's instances (Q6_K's four fragments spill registers).
static const char *rt_hc_kernel(uint32_t type, int one, uint32_t *ch) {
    switch (type) {
    case MAGMA_T_Q6_K: *ch = 4; return one ? "kernel_mul_rt1_hc_mixed_q6_K_f32" : "kernel_mul_rt8_hc_mixed_q6_K_f32";
    case MAGMA_T_Q8_0: *ch = 8; return one ? "kernel_mul_rt1_hc_mixed_q8_0_f32" : "kernel_mul_rt8_hc_mixed_q8_0_f32";
    default: return NULL;
    }
}

// n a multiple of this for every fused launch: the tile's widest group (8 channels) and rt1's sets
#define RT_HC_CH 8

int magma_k_matmul_rt_hc_mixed(magma_batch *b, uint32_t type, uint32_t ncols, uint32_t n, uint32_t hc,
                               uint32_t n_tok, magma_arg w, magma_arg x, magma_arg xn, magma_arg g, magma_arg y,
                               char *err, size_t err_len) {
    if (hc_shape("matmul_rt_hc_mixed", n, hc, 1, 1, n_tok, err, err_len)) return -1;
    const uint32_t nrows = hc * n;
    uint32_t ch = 0;
    const char *kernel = rt_hc_kernel(type, n_tok == 1, &ch);
    // The fused kernels sum each gate as the plain launch of the whole matrix does (rt_plan_of), which
    // needs one sum a row.
    if (!kernel || hc != MM64_HC || n % RT_HC_CH != 0 || n_tok > MAGMA_K_RT_MAX_TOK ||
        magma_k_matmul_rt_parts(type, ncols, nrows) != 1)
        return magma_k_matmul_rt(b, type, ncols, nrows, nrows, n_tok, 1, w, x, g, err, err_len) ||
                       magma_k_hc_mixed(b, n, hc, n_tok, xn, g, y, err, err_len)
                   ? -1
                   : 0;
    rt_plan p;
    const mv_type *t;
    ggml_metal_kargs_mul_mm args;
    // the plain product's arguments, its output the gates' scratch g, which the kernels leave unwritten
    if (rt_plan_of(b, type, ncols, nrows, 1, &p, err, err_len) != 0 ||
        mm_prepare(type, ncols, nrows, n_tok, w, x, g, &t, &args, err, err_len) != 0)
        return -1;
    const uint64_t y_len = (uint64_t)n_tok * n * sizeof(float), x_len = (uint64_t)n_tok * ncols * sizeof(float);
    if (!fits(xn, hc * y_len, "matmul_rt_hc_mixed streams", err, err_len) ||
        !fits(y, y_len, "matmul_rt_hc_mixed output", err, err_len))
        return -1;
    // Other groups still read the vectors and the streams while one writes its channels.
    if (overlaps(y, y_len, xn, hc * y_len) || overlaps(y, y_len, x, x_len)) {
        snprintf(err, err_len, "matmul_rt_hc_mixed: the output overlaps an input");
        return -1;
    }
    const magma_arg bufs[] = {w, x, xn, y};
    if (n_tok == 1) return rt1_add(b, kernel, type, ncols, nrows, args.nb01, p.nsg, 1, RT_EPI_HC, bufs, err, err_len);
    // the tile's simdgroups split a row's blocks, so the group must hold the plain tile's
    const uint32_t max_threads = magma_batch_max_threads(b, kernel, err, err_len);
    if (max_threads < 32 * p.nsg) {
        if (max_threads) snprintf(err, err_len, "matmul_rt_hc_mixed: %s holds %u threads per group, the plain tile %u",
                                  kernel, max_threads, 32 * p.nsg);
        return -1;
    }
    const magma_dispatch d = {
        .kernel = kernel,
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 4,
        .grid = {n / ch, 1, 1},
        .group = {32, p.nsg, 1},
        .shmem = p.nsg * hc * ch * MAGMA_K_RT_MAX_TOK * sizeof(float),
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_hc_combine(magma_batch *b, uint32_t n, uint32_t hc, uint32_t n_tok, magma_arg block, magma_arg inject, magma_arg res,
                     char *err, size_t err_len) {
    if (hc_shape("hc_combine", n, hc, 1, 1, n_tok, err, err_len) ||
        !fits(block, (uint64_t)n * n_tok * sizeof(float), "hc_combine block", err, err_len) ||
        !fits(inject, (uint64_t)hc * n_tok * sizeof(float), "hc_combine injections", err, err_len) ||
        !fits(res, (uint64_t)hc * n * n_tok * sizeof(float), "hc_combine residual", err, err_len))
        return -1;
    const magma_kargs_hc args = {.n = (int32_t)n, .hc = (int32_t)hc, .rank = 1, .rows = 1, .n_tok = (int32_t)n_tok};
    const magma_arg bufs[] = {block, inject, res};
    return hc_dispatch(b, "hc_combine", &args, bufs, 3, hc * n * n_tok, err, err_len);
}

int magma_k_hc_combine_norm(magma_batch *b, uint32_t n, uint32_t hc, uint32_t n_tok, float eps, magma_arg block,
                            magma_arg inject, magma_arg res, magma_arg w, magma_arg y, char *err, size_t err_len) {
    const uint64_t streams = (uint64_t)hc * n * n_tok * sizeof(float);
    if (hc_shape("hc_combine_norm", n, hc, 1, 1, n_tok, err, err_len) ||
        !fits(block, (uint64_t)n * n_tok * sizeof(float), "hc_combine_norm block", err, err_len) ||
        !fits(inject, (uint64_t)hc * n_tok * sizeof(float), "hc_combine_norm injections", err, err_len) ||
        !fits(res, streams, "hc_combine_norm residual", err, err_len) ||
        !fits(w, (uint64_t)hc * n * sizeof(float), "hc_combine_norm weight", err, err_len) ||
        !fits(y, streams, "hc_combine_norm output", err, err_len))
        return -1;
    // A row's threads read back the residual values they wrote, which a write into y would overwrite.
    if (overlaps(res, streams, y, streams)) {
        snprintf(err, err_len, "hc_combine_norm: the output overlaps the residual");
        return -1;
    }
    const magma_arg bufs[] = {block, inject, res, w, y};
    return row_norm(b, "hc_combine_norm", n, hc * n_tok, 1, hc * n_tok, 0, hc, eps, bufs, 5, err, err_len);
}

int magma_k_ple_gate(magma_batch *b, uint32_t n, uint32_t hc, uint32_t n_tok, magma_arg key, magma_arg q, magma_arg value,
                   magma_arg y, char *err, size_t err_len) {
    const uint64_t streams = (uint64_t)hc * n * n_tok * sizeof(float);
    if (hc_shape("ple_gate", n, hc, 1, 1, n_tok, err, err_len) || !fits(key, streams, "ple_gate key", err, err_len) ||
        !fits(q, streams, "ple_gate query", err, err_len) ||
        !fits(value, (uint64_t)n * n_tok * sizeof(float), "ple_gate value", err, err_len) ||
        !fits(y, streams, "ple_gate output", err, err_len))
        return -1;
    const magma_kargs_hc args = {.n = (int32_t)n, .hc = (int32_t)hc, .rank = 1, .rows = 1, .n_tok = (int32_t)n_tok};
    const magma_arg bufs[] = {key, q, value, y};
    const magma_dispatch d = {
        .kernel = "ple_gate",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 4,
        .grid = {hc * n_tok, 1, 1},
        .group = {256, 1, 1},  // as row_norm: one partial sum per simdgroup
        .shmem = 32 * sizeof(float),
    };
    return magma_batch_add(b, &d, err, err_len);
}

int magma_k_ple_conv(magma_batch *b, uint32_t n_ch, uint32_t taps, uint32_t dil, uint32_t n_tok, magma_arg x, magma_arg w,
                   magma_arg state, magma_arg gated, magma_arg res, char *err, size_t err_len) {
    // taps >= 2 and dil >= 1: the kernel keeps (taps - 1) * dil inputs; the bound keeps every index in
    // 32 bits.
    if (n_ch == 0 || taps < 2 || dil == 0 || n_tok == 0 || (uint64_t)n_ch * taps * dil > INT32_MAX ||
        n_tok > INT32_MAX) {
        snprintf(err, err_len, "ple_conv: %u tokens of %u channels, %u taps %u apart", n_tok, n_ch, taps, dil);
        return -1;
    }
    const uint64_t ch_bytes = (uint64_t)n_ch * sizeof(float), io_bytes = ch_bytes * n_tok;
    if (!fits(x, io_bytes, "ple_conv input", err, err_len) ||
        !fits(w, (uint64_t)n_ch * taps * sizeof(float), "ple_conv weights", err, err_len) ||
        !fits(state, (uint64_t)(taps - 1) * dil * ch_bytes, "ple_conv state", err, err_len) ||
        !fits(gated, io_bytes, "ple_conv gated value", err, err_len) || !fits(res, io_bytes, "ple_conv residual", err, err_len))
        return -1;
    const magma_kargs_ple_conv args = {
        .n_ch = (int32_t)n_ch, .taps = (int32_t)taps, .dil = (int32_t)dil, .n_tok = (int32_t)n_tok};
    const magma_arg bufs[] = {x, w, state, gated, res};
    const magma_dispatch d = {
        .kernel = "ple_conv",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 5,
        .grid = {n_ch, 1, 1},
        .group = {256, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &d, err, err_len);
}

uint64_t magma_k_argmax_part_bytes(uint32_t n) {
    return ((uint64_t)n + MAGMA_ARGMAX_CHUNK - 1) / MAGMA_ARGMAX_CHUNK * 2 * sizeof(int32_t);
}

int magma_k_argmax(magma_batch *b, uint32_t n, magma_arg x, magma_arg part, magma_arg best, char *err, size_t err_len) {
    // Guard: chunk ends are computed in int32 on the GPU.
    if (n == 0 || n > INT32_MAX - MAGMA_ARGMAX_CHUNK) {
        snprintf(err, err_len, "argmax: %u values", n);
        return -1;
    }
    const uint32_t n_part = (n + MAGMA_ARGMAX_CHUNK - 1) / MAGMA_ARGMAX_CHUNK;  // every chunk non-empty
    if (!fits(x, (uint64_t)n * sizeof(float), "argmax input", err, err_len) ||
        !fits(part, magma_k_argmax_part_bytes(n), "argmax partials", err, err_len) ||
        !fits(best, sizeof(int32_t), "argmax output", err, err_len))
        return -1;
    const magma_kargs_argmax args = {.n = (int32_t)n, .chunk = MAGMA_ARGMAX_CHUNK, .n_part = (int32_t)n_part};
    const magma_arg part_bufs[] = {x, part}, final_bufs[] = {part, best};
    const magma_dispatch d_part = {
        .kernel = "argmax_part",
        .consts = &args,
        .consts_len = sizeof args,
        .args = part_bufs,
        .n_args = 2,
        .grid = {n_part, 1, 1},
        .group = {256, 1, 1},
    };
    const magma_dispatch d_final = {
        .kernel = "argmax_final",
        .consts = &args,
        .consts_len = sizeof args,
        .args = final_bufs,
        .n_args = 2,
        .grid = {1, 1, 1},
        .group = {32, 1, 1},
    };
    return magma_batch_add(b, &d_part, err, err_len) || magma_batch_add(b, &d_final, err, err_len) ? -1 : 0;
}

uint32_t magma_argmax(const float *x, uint32_t n) {
    uint32_t best = 0;
    int32_t best_key = MAGMA_ARGMAX_LOWEST;
    for (uint32_t i = 0; i < n; i++) {
        int32_t bits;
        memcpy(&bits, &x[i], sizeof bits);
        const int32_t key = MAGMA_ARGMAX_KEY(bits);
        if (i == 0 || key > best_key) {
            best_key = key;
            best = i;
        }
    }
    return best;
}

int magma_k_df_conv(magma_batch *b, uint32_t n, uint32_t n_rows, uint32_t group, uint32_t stage, magma_arg x,
                    magma_arg base, magma_arg d, const magma_arg *res, magma_arg y, char *err, size_t err_len) {
    if (n == 0 || n_rows == 0 || group == 0 || n % group || stage > 1 || (uint64_t)n * n_rows > INT32_MAX ||
        (x.buf == y.buf && x.offset == y.offset)) {
        snprintf(err, err_len, "df_conv: %u rows of %u in groups of %u, stage %u, output %s input", n_rows, n, group,
                 stage, x.buf == y.buf && x.offset == y.offset ? "on its" : "apart from its");
        return -1;
    }
    const uint64_t all = (uint64_t)n * n_rows * sizeof(float);
    if (!fits(x, all, "df_conv input", err, err_len) ||
        !fits(base, 4ull * n * sizeof(float), "df_conv base", err, err_len) ||
        !fits(d, 4ull * (n / group) * n_rows * sizeof(float), "df_conv projection", err, err_len) ||
        (res && !fits(*res, all, "df_conv residual", err, err_len)) || !fits(y, all, "df_conv output", err, err_len))
        return -1;
    const magma_kargs_df_conv args = {
        .n = (int32_t)n, .n_rows = (int32_t)n_rows, .group = (int32_t)group, .stage = (int32_t)stage, .add = res != NULL};
    const magma_arg bufs[] = {x, base, d, res ? *res : y, y};
    const magma_dispatch disp = {
        .kernel = "dflash_conv",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 5,
        .grid = {n * n_rows, 1, 1},
        .group = {256, 1, 1},
        .per_thread = 1,
    };
    return magma_batch_add(b, &disp, err, err_len);
}

int magma_k_df_qkv(magma_batch *b, uint32_t n_q, uint32_t n_kv, uint32_t n_rows, uint32_t row_stride, uint32_t k_off,
                   uint32_t v_off, uint32_t pos0, uint32_t slots, float eps, float theta, magma_arg x, magma_arg q_norm,
                   magma_arg k_norm, magma_arg q, magma_arg k, magma_arg v, char *err, size_t err_len) {
    const uint32_t D = MAGMA_DF_HEAD;
    const uint64_t need = (uint64_t)k_off > v_off ? k_off : v_off;
    if (n_kv == 0 || n_rows == 0 || (uint64_t)n_q * D > k_off || need + (uint64_t)n_kv * D > row_stride || (uint64_t)pos0 + n_rows > INT32_MAX ||
        (!slots && n_rows > MAGMA_DF_BLOCK) || (slots && n_rows > slots) || slots > INT32_MAX) {
        snprintf(err, err_len, "df_qkv: %u rows of %u of %u query and %u key heads, keys at %u, values at %u, %u slots",
                 n_rows, row_stride, n_q, n_kv, k_off, v_off, slots);
        return -1;
    }
    const uint64_t cells = (uint64_t)(slots ? slots : MAGMA_DF_BLOCK) * n_kv * D * sizeof(_Float16);
    if (!fits(x, ((uint64_t)(n_rows - 1) * row_stride + need + (uint64_t)n_kv * D) * sizeof(float), "df_qkv input",
              err, err_len) ||
        !fits(k_norm, D * sizeof(float), "df_qkv key norm", err, err_len) ||
        (n_q && (!fits(q_norm, D * sizeof(float), "df_qkv query norm", err, err_len) ||
                 !fits(q, (uint64_t)n_rows * n_q * D * sizeof(float), "df_qkv queries", err, err_len))) ||
        !fits(k, cells, "df_qkv keys", err, err_len) || !fits(v, cells, "df_qkv values", err, err_len))
        return -1;
    const magma_kargs_df_qkv args = {
        .n_q = (int32_t)n_q,
        .n_kv = (int32_t)n_kv,
        .row_stride = (int32_t)row_stride,
        .k_off = (int32_t)k_off,
        .v_off = (int32_t)v_off,
        .pos0 = (int32_t)pos0,
        .ring = slots != 0,
        .slots = (int32_t)(slots ? slots : 1),
        .eps = eps,
        .theta = theta,
    };
    const magma_arg bufs[] = {x, n_q ? q_norm : k_norm, k_norm, n_q ? q : x, k, v};
    const magma_dispatch disp = {
        .kernel = "dflash_qkv",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 6,
        .grid = {n_q + n_kv, n_rows, 1},
        .group = {D / 2, 1, 1},
        .shmem = 16,
    };
    return magma_batch_add(b, &disp, err, err_len);
}

int magma_k_df_attn(magma_batch *b, uint32_t n_q, uint32_t n_kv, uint32_t n_rows, uint32_t first, uint32_t n_ctx,
                    uint32_t window, uint32_t slots, float scale, magma_arg q, magma_arg kc, magma_arg vc, magma_arg kb,
                    magma_arg vb, magma_arg y, char *err, size_t err_len) {
    const uint32_t D = MAGMA_DF_HEAD;
    if (n_q == 0 || n_kv == 0 || n_q % n_kv || n_rows == 0 || n_rows > MAGMA_DF_BLOCK || window < n_rows ||
        slots < window || slots > INT32_MAX || n_ctx > INT32_MAX - MAGMA_DF_BLOCK || first > n_ctx) {
        snprintf(err, err_len, "df_attn: %u rows of %u query and %u key heads, %u to %u cached, window %u, %u slots",
                 n_rows, n_q, n_kv, first, n_ctx, window, slots);
        return -1;
    }
    // The kernel keeps a group of one key head's query heads in registers, a compile-time size.
    if ((n_q / n_kv) % MAGMA_DF_ATTN_GROUP) {
        snprintf(err, err_len, "df_attn: %u query heads over %u key heads, not in groups of %u", n_q, n_kv,
                 MAGMA_DF_ATTN_GROUP);
        return -1;
    }
    const uint64_t cached = (uint64_t)slots * n_kv * D * sizeof(_Float16),
                   block = (uint64_t)n_rows * n_kv * D * sizeof(_Float16),
                   rows = (uint64_t)n_rows * n_q * D * sizeof(float);
    if (!fits(q, rows, "df_attn queries", err, err_len) || !fits(kc, cached, "df_attn cached keys", err, err_len) ||
        !fits(vc, cached, "df_attn cached values", err, err_len) || !fits(kb, block, "df_attn keys", err, err_len) ||
        !fits(vb, block, "df_attn values", err, err_len) || !fits(y, rows, "df_attn output", err, err_len))
        return -1;
    const magma_kargs_df_attn args = {
        .n_q = (int32_t)n_q,
        .n_kv = (int32_t)n_kv,
        .first = (int32_t)first,
        .n_ctx = (int32_t)n_ctx,
        .window = (int32_t)window,
        .slots = (int32_t)slots,
        .scale = scale,
    };
    const magma_arg bufs[] = {q, kc, vc, kb, vb, y};
    const magma_dispatch disp = {
        .kernel = "dflash_attn",
        .consts = &args,
        .consts_len = sizeof args,
        .args = bufs,
        .n_args = 6,
        .grid = {n_q / MAGMA_DF_ATTN_GROUP, n_rows, 1},
        .group = {32 * MAGMA_DF_ATTN_NSG, 1, 1},
        .shmem = (2 * MAGMA_DF_ATTN_NSG + MAGMA_DF_ATTN_NSG * D) * sizeof(float),
    };
    return magma_batch_add(b, &disp, err, err_len);
}
