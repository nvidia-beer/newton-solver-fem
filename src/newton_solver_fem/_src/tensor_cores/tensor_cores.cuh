// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// The LayerNorm without gain and offset (layer_norm) is adapted from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
//
// The stored rows, the neighbour mean and the sum over all rows (store_rows, neighbour_mean, pool_rows) are adapted
// from the fused float16 kernels of NeDO as well.
//
// CUDA code for networks whose matrix products run on tensor cores. native.py places this file behind Warp's own
// headers in the CUDA source of a Warp module (cuda_preamble), so the code may use wp::half, wp::float_to_half and
// wp::half_to_float, and the native functions of that module may call what is defined here. stage.py writes one
// function per stage of a network out of the pieces below, one call per step.
//
// The matrix products are the instruction mma.sync.aligned.m16n8k16 with float16 operands, which PTX offers from
// sm_80 on. For an older target, and on the CPU, this file is empty and TENSOR_CORES_AVAILABLE stays undefined:
// code that uses it is written inside #ifdef TENSOR_CORES_AVAILABLE and compiles to nothing there.
//
// Layout. One product multiplies 16 rows by 16 inputs with 16 inputs by 8 outputs across the 32 lanes of a warp,
// so a warp owns 16 rows. Lane l is g = l >> 2 and t = l & 3; it holds, of the rows g and g + 8 of its warp, the
// columns 8 n + 2 t and 8 n + 2 t + 1 of every fragment n of eight columns. A sum of 16 rows by 8 columns is four
// float32 registers per lane: the two columns of row g, then those of row g + 8. Two neighbouring sums, rounded to
// float16 and packed in pairs, are the left operand of the next product without any exchange between lanes
// (to_operand). The kernels need the thread index to be the lane: a one-dimensional launch whose dimension is a
// multiple of 32.
//
// Sizes. A layer takes its inputs in KS steps of 16 and gives its outputs in NT fragments of 8, both padded with
// zeros to multiples of 16, so NT is even. A lane holds the sums of a layer as 4 NT floats (float acc[4 * NT]) and
// an operand as 4 KS words (u32 x[4 * KS]): per step the two float16 pairs of row g, then the two of row g + 8.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define TENSOR_CORES_AVAILABLE

namespace tensor_cores {

typedef unsigned int u32;
typedef unsigned long long u64;

// The architecture this file was compiled for, as CUDA counts it: 800 for sm_80.
__device__ __forceinline__ int compiled_architecture() { return __CUDA_ARCH__; }

// c += a * b for one fragment: a holds 16 rows x 16 inputs, b 16 inputs x 8 outputs, both float16 in pairs per
// word; c holds 16 rows x 8 outputs in float32. Each lane passes its share of the three.
__device__ __forceinline__ void mma(float& c0, float& c1, float& c2, float& c3, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Two float32 values rounded to float16 in one word.
__device__ __forceinline__ u32 pack(float lo, float hi)
{
    return (u32)wp::float_to_half(lo).u | ((u32)wp::float_to_half(hi).u << 16);
}

// The two float16 values of a word as float32.
__device__ __forceinline__ float lower(u32 word)
{
    wp::half h;
    h.u = (unsigned short)(word & 0xffffu);
    return wp::half_to_float(h);
}

__device__ __forceinline__ float upper(u32 word)
{
    wp::half h;
    h.u = (unsigned short)(word >> 16);
    return wp::half_to_float(h);
}

// Reciprocal as a single approximate instruction, like the inverse square root and the exponential of the code
// below. Their errors of a few float32 units in the last place lie far below the float16 rounding of what they
// feed; code that stays float32 throughout uses the exact functions.
__device__ __forceinline__ float reciprocal(float x)
{
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float silu(float x) { return x * reciprocal(1.0f + __expf(-x)); }
// max(x, 0) that returns a NaN x as it is; fmaxf returns zero for it.
__device__ __forceinline__ float relu(float x) { return x < 0.0f ? 0.0f : x; }

// GELU of COUNT values in place. 1 - erf(y) = (1 + a1 y + ... + a6 y^6)^-16 for y >= 0 with an absolute error
// below 3e-7 (Abramowitz and Stegun 7.1.28), so 1 + erf(x / sqrt 2) is that power for x < 0 and two minus it
// otherwise. Each step runs over all values, so that successive instructions do not wait for one another.
template <int COUNT>
__device__ __forceinline__ void gelu(float* a)
{
    float p[COUNT];
    #pragma unroll
    for (int i = 0; i < COUNT; ++i) {
        const float y = fabsf(a[i]) * 0.7071067811865476f;
        p[i] = 1.0f + y * (0.0705230784f + y * (0.0422820123f + y * (0.0092705272f + y * (0.0001520143f + y * (0.0002765672f + y * 0.0000430638f)))));
    }
    #pragma unroll
    for (int i = 0; i < COUNT; ++i)
        p[i] = p[i] * p[i];
    #pragma unroll
    for (int i = 0; i < COUNT; ++i)
        p[i] = p[i] * p[i];
    #pragma unroll
    for (int i = 0; i < COUNT; ++i)
        p[i] = p[i] * p[i];
    #pragma unroll
    for (int i = 0; i < COUNT; ++i)
        p[i] = reciprocal(p[i] * p[i]);
    #pragma unroll
    for (int i = 0; i < COUNT; ++i)
        a[i] = 0.5f * a[i] * (a[i] < 0.0f ? p[i] : 2.0f - p[i]);
}

// The weights of a kernel are one stream of 16-byte records per lane, in the order the kernel uses them: a lane
// starts at w = stream + lane, its record m is w[32 m], and the 32 lanes of a warp read 512 consecutive bytes per
// record.
//
// Per-column constants (biases, LayerNorm gain and offset) are a second, small table that only depends on the
// lane position t: a lane starts at p = table + t, and its record j is p[4 j], four floats for the columns
// (8 n + 2 t, + 1) of the fragments n = 2 j and n + 1.
template <int NT>
__device__ __forceinline__ void load_bias(float* acc, const float4* __restrict__ p)
{
    static_assert(NT % 2 == 0, "sizes are padded to multiples of 16: an even number of fragments of 8 columns");
    #pragma unroll
    for (int j = 0; j < NT / 2; ++j) {
        const float4 v = p[4 * j];
        acc[8 * j] = v.x;
        acc[8 * j + 1] = v.y;
        acc[8 * j + 2] = v.x;
        acc[8 * j + 3] = v.y;
        acc[8 * j + 4] = v.z;
        acc[8 * j + 5] = v.w;
        acc[8 * j + 6] = v.z;
        acc[8 * j + 7] = v.w;
    }
}

// acc += x * W for KS steps of 16 inputs and NT (even) fragments of 8 outputs: KS * NT / 2 records, each the two
// words of product (k, n) and the two of product (k, n + 1), read as two 64-bit values. The records of one input
// step are requested together, ahead of its products.
template <int KS, int NT>
__device__ __forceinline__ void linear(float* acc, const u32* x, const uint4* __restrict__ w)
{
    static_assert(NT % 2 == 0, "sizes are padded to multiples of 16: an even number of fragments of 8 columns");
    #pragma unroll
    for (int k = 0; k < KS; ++k) {
        uint4 b[NT / 2];
        #pragma unroll
        for (int j = 0; j < NT / 2; ++j) {
            const u64* q = (const u64*)(w + 32 * (k * (NT / 2) + j));
            const u64 q0 = q[0], q1 = q[1];
            b[j].x = (u32)q0;
            b[j].y = (u32)(q0 >> 32);
            b[j].z = (u32)q1;
            b[j].w = (u32)(q1 >> 32);
        }
        #pragma unroll
        for (int j = 0; j < NT / 2; ++j) {
            mma(acc[8 * j], acc[8 * j + 1], acc[8 * j + 2], acc[8 * j + 3], x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3], b[j].x, b[j].y);
            mma(acc[8 * j + 4], acc[8 * j + 5], acc[8 * j + 6], acc[8 * j + 7], x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3], b[j].z, b[j].w);
        }
    }
}

// The sums of 2 KS fragments, rounded to float16, as an operand of KS steps.
template <int KS>
__device__ __forceinline__ void to_operand(u32* x, const float* acc)
{
    #pragma unroll
    for (int k = 0; k < KS; ++k) {
        x[4 * k] = pack(acc[8 * k], acc[8 * k + 1]);
        x[4 * k + 1] = pack(acc[8 * k + 2], acc[8 * k + 3]);
        x[4 * k + 2] = pack(acc[8 * k + 4], acc[8 * k + 5]);
        x[4 * k + 3] = pack(acc[8 * k + 6], acc[8 * k + 7]);
    }
}

// Sum over the four lanes that share a row.
__device__ __forceinline__ float row_sum(float value)
{
    value += __shfl_xor_sync(0xffffffffu, value, 1);
    value += __shfl_xor_sync(0xffffffffu, value, 2);
    return value;
}

// LayerNorm without gain and offset over the 8 NT columns of the two rows of a lane; epsilon is added to the
// variance. Padded columns would count as units, so the size of a normed layer is a multiple of 16. A gain and an
// offset follow as the piece affine, or fold into the layer behind the norm: its weight times the gain per input,
// and its bias plus that weight times the offset.
template <int NT>
__device__ __forceinline__ void layer_norm(float* acc, const float epsilon)
{
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        s0 += acc[4 * n] + acc[4 * n + 1];
        s1 += acc[4 * n + 2] + acc[4 * n + 3];
    }
    const float m0 = row_sum(s0) * (1.0f / (float)(8 * NT));
    const float m1 = row_sum(s1) * (1.0f / (float)(8 * NT));
    float v0 = 0.0f, v1 = 0.0f;
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        acc[4 * n] -= m0;
        acc[4 * n + 1] -= m0;
        acc[4 * n + 2] -= m1;
        acc[4 * n + 3] -= m1;
        v0 += acc[4 * n] * acc[4 * n] + acc[4 * n + 1] * acc[4 * n + 1];
        v1 += acc[4 * n + 2] * acc[4 * n + 2] + acc[4 * n + 3] * acc[4 * n + 3];
    }
    const float q0 = rsqrtf(row_sum(v0) * (1.0f / (float)(8 * NT)) + epsilon);
    const float q1 = rsqrtf(row_sum(v1) * (1.0f / (float)(8 * NT)) + epsilon);
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        acc[4 * n] *= q0;
        acc[4 * n + 1] *= q0;
        acc[4 * n + 2] *= q1;
        acc[4 * n + 3] *= q1;
    }
}

// COUNT values in place as float16 can hold them: a value that would round to an infinity, 65520 or more in size,
// becomes NaN, as does an infinity. An infinite operand times a zero weight would be NaN in some sums of a row
// and leave others finite; a NaN operand makes every sum of its row NaN, so the fault shows in all its outputs.
template <int COUNT>
__device__ __forceinline__ void float16_or_nan(float* a)
{
    #pragma unroll
    for (int i = 0; i < COUNT; ++i)
        a[i] = fabsf(a[i]) < 65520.0f ? a[i] : nanf("");
}

// stage.py writes one function per stage out of the pieces of this file, above and below, in the order of the steps
// the stage was declared with. A value of 8 NT columns is 4 NT float32 sums per lane: the two columns of its row g
// and then those of its row g + 8, for every fragment.

// The activation functions a stage can name.
enum Activation { SILU, GELU, RELU, TANH };

// ACTIVATION of COUNT values in place.
template <int ACTIVATION, int COUNT>
__device__ __forceinline__ void activate(float* a)
{
    if (ACTIVATION == GELU) {
        gelu<COUNT>(a);
        return;
    }
    #pragma unroll
    for (int i = 0; i < COUNT; ++i)
        a[i] = ACTIVATION == SILU ? silu(a[i]) : (ACTIVATION == RELU ? relu(a[i]) : tanhf(a[i]));
}

// Steps "keep" and "add": a = b and a += b for COUNT values.
template <int COUNT>
__device__ __forceinline__ void copy(float* a, const float* b)
{
    #pragma unroll
    for (int i = 0; i < COUNT; ++i)
        a[i] = b[i];
}

template <int COUNT>
__device__ __forceinline__ void add(float* a, const float* b)
{
    #pragma unroll
    for (int i = 0; i < COUNT; ++i)
        a[i] += b[i];
}

// Step "input": the share of a lane in NT fragments of ``values``, which holds ``columns`` floats per row for
// ``rows`` rows. The columns from ``columns`` on are zero. A row from ``rows`` on, which only fills the last warp,
// reads the last row instead, so that no lane reads behind the array; no later step lets such a row leave the
// warp, which is why no output can tell whether that row was read.
template <int NT>
__device__ __forceinline__ void load_input(float* acc, const float* __restrict__ values, const int columns, const int rows, const int tid)
{
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = (tid >> 5) * 16 + g, r1 = r0 + 8;
    const float* row0 = values + (size_t)(r0 < rows ? r0 : rows - 1) * columns;
    const float* row1 = values + (size_t)(r1 < rows ? r1 : rows - 1) * columns;
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int c = 8 * n + 2 * t;
        acc[4 * n] = c < columns ? row0[c] : 0.0f;
        acc[4 * n + 1] = c + 1 < columns ? row0[c + 1] : 0.0f;
        acc[4 * n + 2] = c < columns ? row1[c] : 0.0f;
        acc[4 * n + 3] = c + 1 < columns ? row1[c + 1] : 0.0f;
    }
}

// Step "output": the first ``columns`` columns of the first ``rows`` rows, stored to ``values`` of ``columns``
// floats per row. Columns from ``columns`` on and rows from ``rows`` on are not stored.
template <int NT>
__device__ __forceinline__ void store_output(float* __restrict__ values, const int columns, const int rows, const int tid, const float* acc)
{
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = (tid >> 5) * 16 + g, r1 = r0 + 8;
    float* row0 = values + (size_t)r0 * columns;
    float* row1 = values + (size_t)r1 * columns;
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = 8 * n + 2 * t + i;
            if (c < columns && r0 < rows)
                row0[c] = acc[4 * n + i];
            if (c < columns && r1 < rows)
                row1[c] = acc[4 * n + 2 + i];
        }
    }
}

// Step "layer_norm" with a name: gain and offset per column behind the normalisation, as two tables of column
// records.
template <int NT>
__device__ __forceinline__ void affine(float* acc, const float4* __restrict__ gain, const float4* __restrict__ offset)
{
    static_assert(NT % 2 == 0, "sizes are padded to multiples of 16: an even number of fragments of 8 columns");
    #pragma unroll
    for (int j = 0; j < NT / 2; ++j) {
        const float4 scale = gain[4 * j], shift = offset[4 * j];
        acc[8 * j] = acc[8 * j] * scale.x + shift.x;
        acc[8 * j + 1] = acc[8 * j + 1] * scale.y + shift.y;
        acc[8 * j + 2] = acc[8 * j + 2] * scale.x + shift.x;
        acc[8 * j + 3] = acc[8 * j + 3] * scale.y + shift.y;
        acc[8 * j + 4] = acc[8 * j + 4] * scale.z + shift.z;
        acc[8 * j + 5] = acc[8 * j + 5] * scale.w + shift.w;
        acc[8 * j + 6] = acc[8 * j + 6] * scale.z + shift.z;
        acc[8 * j + 7] = acc[8 * j + 7] * scale.w + shift.w;
    }
}

// Rows kept between two stages. A row of 8 NT float16 columns is stored as four quarters, one per lane position t:
// quarter t holds the columns (8 n + 2 t, 8 n + 2 t + 1) for n = 0 .. NT - 1 as NT words, so a lane reads and
// writes its share of a row as NT / 4 aligned 128-bit values. NT is a multiple of four: rows of 32 columns.
template <int NT>
__device__ __forceinline__ void load_quarter(u32* words, const u32* __restrict__ quarter)
{
    static_assert(NT % 4 == 0, "a stored row holds a multiple of 32 columns");
    const uint4* p = (const uint4*)quarter;
    #pragma unroll
    for (int i = 0; i < NT / 4; ++i) {
        const uint4 value = p[i];
        words[4 * i] = value.x;
        words[4 * i + 1] = value.y;
        words[4 * i + 2] = value.z;
        words[4 * i + 3] = value.w;
    }
}

template <int NT>
__device__ __forceinline__ void store_quarter(u32* quarter, const u32* words)
{
    static_assert(NT % 4 == 0, "a stored row holds a multiple of 32 columns");
    uint4* p = (uint4*)quarter;
    #pragma unroll
    for (int i = 0; i < NT / 4; ++i) {
        uint4 value;
        value.x = words[4 * i];
        value.y = words[4 * i + 1];
        value.z = words[4 * i + 2];
        value.w = words[4 * i + 3];
        p[i] = value;
    }
}

// Writes the sixteen rows of a warp, which its lanes hold as two quarters of NT words each, to ``rows`` through
// the 16 NT 128-bit values of ``staging`` in shared memory, so that every store of the warp covers 512 consecutive
// bytes.
template <int NT>
__device__ __forceinline__ void store_rows(uint4* __restrict__ rows, uint4* staging, const u32* words0, const u32* words1, const int lane)
{
    const int g = lane >> 2, t = lane & 3;
    store_quarter<NT>((u32*)staging + g * (4 * NT) + NT * t, words0);
    store_quarter<NT>((u32*)staging + (g + 8) * (4 * NT) + NT * t, words1);
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < NT / 2; ++i)
        rows[32 * i + lane] = staging[32 * i + lane];
    __syncwarp();
}

// Step "store": the sixteen rows of the warp, rounded to float16, to ``slot``, which holds 4 NT words per row.
template <int NT>
__device__ __forceinline__ void store_sums(u32* __restrict__ slot, uint4* staging, const float* acc, const int tid)
{
    u32 words0[NT], words1[NT];
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        words0[n] = pack(acc[4 * n], acc[4 * n + 1]);
        words1[n] = pack(acc[4 * n + 2], acc[4 * n + 3]);
    }
    store_rows<NT>((uint4*)(slot + (size_t)(tid >> 5) * (64 * NT)), staging, words0, words1, tid & 31);
}

// Step "add" with a slot: acc += the two rows of the lane as another stage stored them in ``slot``.
template <int NT>
__device__ __forceinline__ void add_rows(float* acc, const u32* __restrict__ slot, const int tid)
{
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = (tid >> 5) * 16 + g, r1 = r0 + 8;
    u32 words0[NT], words1[NT];
    load_quarter<NT>(words0, slot + r0 * (4 * NT) + NT * t);
    load_quarter<NT>(words1, slot + r1 * (4 * NT) + NT * t);
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        acc[4 * n] += lower(words0[n]);
        acc[4 * n + 1] += upper(words0[n]);
        acc[4 * n + 2] += lower(words1[n]);
        acc[4 * n + 3] += upper(words1[n]);
    }
}

// Step "neighbour_mean": per row the mean of the rows of ``slot`` that its list names. ``neighbours`` holds
// ``slots`` (even) entries per row, unused ones naming the row of zeros behind the last row of the slot; ``trips``
// per warp half the largest number of neighbours of its rows, rounded up; ``inverse_degree`` one entry per row.
// Every lane of the warp runs the same number of iterations, two entries of both of its rows each.
template <int NT>
__device__ __forceinline__ void neighbour_mean(
    float* acc, const u32* __restrict__ slot, const int* __restrict__ neighbours, const int* __restrict__ trips,
    const float* __restrict__ inverse_degree, const int slots, const int tid)
{
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int warp = tid >> 5;
    const int r0 = warp * 16 + g, r1 = r0 + 8;
    #pragma unroll
    for (int i = 0; i < 4 * NT; ++i)
        acc[i] = 0.0f;
    const u64* list0 = (const u64*)(neighbours + r0 * slots);
    const u64* list1 = (const u64*)(neighbours + r1 * slots);
    const int trip = trips[warp];
    for (int pair = 0; pair < trip; ++pair) {
        const u64 sources0 = list0[pair], sources1 = list1[pair];
        u32 words[2][2][NT];
        load_quarter<NT>(words[0][0], slot + (u32)sources0 * (4 * NT) + NT * t);
        load_quarter<NT>(words[0][1], slot + (u32)(sources0 >> 32) * (4 * NT) + NT * t);
        load_quarter<NT>(words[1][0], slot + (u32)sources1 * (4 * NT) + NT * t);
        load_quarter<NT>(words[1][1], slot + (u32)(sources1 >> 32) * (4 * NT) + NT * t);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc[4 * n + 2 * half] += lower(words[half][0][n]);
                acc[4 * n + 2 * half + 1] += upper(words[half][0][n]);
                acc[4 * n + 2 * half] += lower(words[half][1][n]);
                acc[4 * n + 2 * half + 1] += upper(words[half][1][n]);
            }
        }
    }
    const float i0 = inverse_degree[r0], i1 = inverse_degree[r1];
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        acc[4 * n] *= i0;
        acc[4 * n + 1] *= i0;
        acc[4 * n + 2] *= i1;
        acc[4 * n + 3] *= i1;
    }
}

// Step "pool": adds the first ``rows`` rows to their sum over all rows, which stage.py reads as a mean. The sums
// are 64-bit integers, ``scale`` of them to one, so that atomic additions give the same sum in any order; the
// warps spread them over SHARDS copies of 8 NT entries. stage.py names both numbers, 2^32 and 16, and reads the
// copies with them. Such an integer holds no NaN and no sum of 2^31 or more, so stage.py takes this step only
// right behind a LayerNorm without gain and bounds the rows: a normalised row is at most sqrt(8 NT) in size, and a
// row that held a NaN or an infinity is NaN in every column. A warp whose sum of column 0 is NaN then counts
// itself in one more entry behind the copies, and nothing else of it is used. A row from ``rows`` on is
// multiplied by zero, which leaves a NaN in it a NaN: what fills the last warp has to be finite.
template <int NT, int SHARDS>
__device__ __forceinline__ void pool_rows(const float* acc, u64* __restrict__ pool, const float scale, const int rows, const int tid)
{
    const int lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int warp = tid >> 5;
    const int r0 = warp * 16 + g, r1 = r0 + 8;
    const float keep0 = r0 < rows ? 1.0f : 0.0f, keep1 = r1 < rows ? 1.0f : 0.0f;
    u64* shard = pool + (8 * NT) * (warp % SHARDS);
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        float lo = keep0 * acc[4 * n] + keep1 * acc[4 * n + 2];
        float hi = keep0 * acc[4 * n + 1] + keep1 * acc[4 * n + 3];
        #pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
            lo += __shfl_xor_sync(0xffffffffu, lo, mask);
            hi += __shfl_xor_sync(0xffffffffu, hi, mask);
        }
        if (g == 0) {
            atomicAdd(shard + 8 * n + 2 * t, (u64)(long long)(lo * scale));
            atomicAdd(shard + 8 * n + 2 * t + 1, (u64)(long long)(hi * scale));
            if (n == 0 && t == 0 && lo != lo)
                atomicAdd(pool + (8 * NT) * SHARDS, (u64)1);
        }
    }
}

// Step "clear_pool": sets the SIZE entries of the sums of a "pool" to zero, every entry by one thread.
template <int SIZE>
__device__ __forceinline__ void clear_pool(u64* __restrict__ pool, const int rows, const int tid)
{
    for (int entry = tid; entry < SIZE; entry += 32 * ((rows + 15) / 16))
        pool[entry] = 0;
}

}  // namespace tensor_cores

#endif
