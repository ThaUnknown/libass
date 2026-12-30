/*
 * Copyright (C) 2021-2022 libass contributors
 *
 * This file is part of libass.
 *
 * Permission to use, copy, modify, and distribute this software for any
 * purpose with or without fee is hereby granted, provided that the above
 * copyright notice and this permission notice appear in all copies.
 *
 * THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
 * WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
 * MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
 * ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
 * WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
 * ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
 * OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
 */

#ifndef LIBASS_BITMAP_ENGINE_H
#define LIBASS_BITMAP_ENGINE_H

#include <stddef.h>
#include <stdint.h>

/*
 * All of these routines require some basic preconditions about their args:
 * - Widths and heights must be > 0
 * - For be_blur, width and height must be > 1
 * - All strides must be multiples of the engine alignment
 * - All buffers, except for BitmapBlendFunc and sources of BitmapMulFunc,
 *   must be aligned to the engine alignment
 */

struct segment;
typedef void FillSolidTileFunc(uint8_t *buf, ptrdiff_t stride, int set);
typedef void FillHalfplaneTileFunc(uint8_t *buf, ptrdiff_t stride,
                                   int32_t a, int32_t b, int64_t c, int32_t scale);
typedef void FillGenericTileFunc(uint8_t *restrict buf, ptrdiff_t stride,
                                 const struct segment *restrict line, size_t n_lines,
                                 int winding);
typedef void MergeTileFunc(uint8_t *restrict buf, ptrdiff_t stride, const uint8_t *restrict tile);

typedef void BitmapBlendFunc(uint8_t *restrict dst, ptrdiff_t dst_stride,
                             const uint8_t *restrict src, ptrdiff_t src_stride,
                             size_t width, size_t height);
typedef void BitmapMulFunc(uint8_t *restrict dst, ptrdiff_t dst_stride,
                           const uint8_t *restrict src1, ptrdiff_t src1_stride,
                           const uint8_t *restrict src2, ptrdiff_t src2_stride,
                           size_t width, size_t height);

// shift by shift/64 of a pixel to the right/bottom
typedef void BitmapShiftFunc(uint8_t *buf, ptrdiff_t stride,
                             size_t width, size_t height, int shift);

typedef void BeBlurFunc(uint8_t *restrict buf, ptrdiff_t stride,
                        size_t width, size_t height, uint16_t *restrict tmp);

// intermediate bitmaps represented as sets of vertical stripes of int16_t[alignment / 2]
typedef void Convert8to16Func(int16_t *restrict dst, const uint8_t *restrict src,
                              ptrdiff_t src_stride, size_t width, size_t height);
typedef void Convert16to8Func(uint8_t *restrict dst, ptrdiff_t dst_stride,
                              const int16_t *restrict src, size_t width, size_t height);
typedef void FilterFunc(int16_t *restrict dst, const int16_t *restrict src,
                        size_t src_width, size_t src_height);
typedef void ParamFilterFunc(int16_t *restrict dst, const int16_t *restrict src,
                             size_t src_width, size_t src_height,
                             const int16_t *restrict param);

typedef struct {
    int align_order;  // log2(alignment)

    // rasterizer functions
    int tile_order;  // log2(tile_size)
    FillSolidTileFunc *fill_solid;
    FillHalfplaneTileFunc *fill_halfplane;
    FillGenericTileFunc *fill_generic;
    MergeTileFunc *merge;

    // blend functions
    BitmapBlendFunc *add_bitmaps, *imul_bitmaps;
    BitmapMulFunc *mul_bitmaps;

    // outline and shadow functions
    BitmapBlendFunc *fix_outline;
    BitmapShiftFunc *shift_horz, *shift_vert;

    // be blur function
    BeBlurFunc *be_blur;

    // gaussian blur functions
    Convert8to16Func *stripe_unpack;
    Convert16to8Func *stripe_pack;
    FilterFunc *shrink_horz, *shrink_vert;
    FilterFunc *expand_horz, *expand_vert;
    ParamFilterFunc *blur_horz[5], *blur_vert[5];
} BitmapEngine;

enum {
    ASS_CPU_FLAG_NONE          = 0x0000,
#if ARCH_X86
    ASS_CPU_FLAG_X86_SSE2      = 0x0001,
    ASS_CPU_FLAG_X86_SSSE3     = 0x0002,
    ASS_CPU_FLAG_X86_AVX2      = 0x0004,
#elif ARCH_AARCH64
    ASS_CPU_FLAG_ARM_NEON      = 0x0001,
#endif
    ASS_CPU_FLAG_ALL           = 0x0FFF,
    ASS_FLAG_LARGE_TILES       = 0x1000,
    ASS_FLAG_WIDE_STRIPE       = 0x2000,  // for C version only
};

unsigned ass_get_cpu_flags(unsigned mask);

BitmapEngine ass_bitmap_engine_init(unsigned mask);

// the first row from which a chunk of pixels and its taps all have this value
typedef struct {
    int since, value;
} FlatChunk;

// Without SIMD, one 64-bit multiply filters two pixels of 32 bits
#if defined(__wasm_simd128__)
typedef int16_t BlurPixel;
#else
typedef uint32_t BlurPixel;
#endif

typedef struct {
    int nx, ny;     // taps per side
    const int16_t *param_x, *param_y;
    size_t width, stride;   // width is a multiple of 16, stride of BLUR_CHUNK
    int y;
    FlatChunk *flat;
    uint8_t *used;  // all output rows combined
    BlurPixel *line, *result, *taps[17], *rows[34];
} BlurRows;

#define BLUR_CHUNK 64

#define ASS_BLUR_ROWS_TMP(stride, ny)  ((2 * (ny) + 3) * (stride) + 16)
void ass_blur_next_row(BlurRows *blur, uint8_t *restrict dst,
                       const uint8_t *restrict src);

/*
 * ENGINE_CALL(engine, func, args...) calls engine->func(args...).
 * There is no runtime CPU dispatch on wasm, but a call through the engine
 * is a call_indirect that also keeps LTO from inlining the kernel. So if the
 * slot holds the SIMD128 kernel, that kernel is called directly; otherwise
 * (C tile16 rasterizer without large tiles, wide-stripe C blur) the slot is
 * called as usual, which leaves the engine selection unchanged.
 * Every slot used with ENGINE_CALL needs an ENGINE_WASM_<slot> entry below.
 */
#if defined(__wasm_simd128__)
FillSolidTileFunc     ass_fill_solid_tile32_wasm;
FillHalfplaneTileFunc ass_fill_halfplane_tile32_wasm;
FillGenericTileFunc   ass_fill_generic_tile32_wasm;
MergeTileFunc         ass_merge_tile32_wasm;
BitmapBlendFunc       ass_add_bitmaps_wasm, ass_imul_bitmaps_wasm;
BitmapBlendFunc       ass_fix_outline_wasm;
BitmapMulFunc         ass_mul_bitmaps_wasm;
BitmapShiftFunc       ass_shift_horz_wasm, ass_shift_vert_wasm;
BeBlurFunc            ass_be_blur_wasm;
Convert8to16Func      ass_stripe_unpack16_wasm;
Convert16to8Func      ass_stripe_pack16_wasm;
FilterFunc            ass_shrink_horz16_wasm, ass_shrink_vert16_wasm;
FilterFunc            ass_expand_horz16_wasm, ass_expand_vert16_wasm;

#define ENGINE_WASM_fill_solid      ass_fill_solid_tile32_wasm
#define ENGINE_WASM_fill_halfplane  ass_fill_halfplane_tile32_wasm
#define ENGINE_WASM_fill_generic    ass_fill_generic_tile32_wasm
#define ENGINE_WASM_merge           ass_merge_tile32_wasm
#define ENGINE_WASM_add_bitmaps     ass_add_bitmaps_wasm
#define ENGINE_WASM_imul_bitmaps    ass_imul_bitmaps_wasm
#define ENGINE_WASM_fix_outline     ass_fix_outline_wasm
#define ENGINE_WASM_mul_bitmaps     ass_mul_bitmaps_wasm
#define ENGINE_WASM_shift_horz      ass_shift_horz_wasm
#define ENGINE_WASM_shift_vert      ass_shift_vert_wasm
#define ENGINE_WASM_be_blur         ass_be_blur_wasm
#define ENGINE_WASM_stripe_unpack   ass_stripe_unpack16_wasm
#define ENGINE_WASM_stripe_pack     ass_stripe_pack16_wasm
#define ENGINE_WASM_shrink_horz     ass_shrink_horz16_wasm
#define ENGINE_WASM_shrink_vert     ass_shrink_vert16_wasm
#define ENGINE_WASM_expand_horz     ass_expand_horz16_wasm
#define ENGINE_WASM_expand_vert     ass_expand_vert16_wasm

#define ENGINE_CALL(engine, func, ...)                  \
    ((engine)->func == ENGINE_WASM_ ## func ?           \
        ENGINE_WASM_ ## func(__VA_ARGS__) :             \
        (engine)->func(__VA_ARGS__))
#else
#define ENGINE_CALL(engine, func, ...)  ((engine)->func(__VA_ARGS__))
#endif

#endif /* LIBASS_BITMAP_ENGINE_H */
