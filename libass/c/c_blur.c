/*
 * Copyright (C) 2015-2022 libass contributors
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

#include "config.h"
#include "ass_compat.h"
#include "ass_utils.h"
#include "ass_bitmap_engine.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <memory.h>


static int16_t zero_line[16];
static int16_t dither_line[32] = {
     8, 40,  8, 40,  8, 40,  8, 40,  8, 40,  8, 40,  8, 40,  8, 40,
    56, 24, 56, 24, 56, 24, 56, 24, 56, 24, 56, 24, 56, 24, 56, 24,
};

inline static const int16_t *get_line(const int16_t *ptr, size_t offs, size_t size)
{
    return offs < size ? ptr + offs : zero_line;
}

static inline int16_t shrink_func(int16_t p1p, int16_t p1n,
                                  int16_t z0p, int16_t z0n,
                                  int16_t n1p, int16_t n1n)
{
    /*
    return (1 * p1p + 5 * p1n + 10 * z0p + 10 * z0n + 5 * n1p + 1 * n1n + 16) >> 5;
    */
    int32_t r = (p1p + p1n + n1p + n1n) >> 1;
    r = (r + z0p + z0n) >> 1;
    r = (r + p1n + n1p) >> 1;
    return (r + z0p + z0n + 2) >> 2;
}

static inline void expand_func(int16_t *rp, int16_t *rn,
                               int16_t p1, int16_t z0, int16_t n1)
{
    /*
    *rp = (5 * p1 + 10 * z0 + 1 * n1 + 8) >> 4;
    *rn = (1 * p1 + 10 * z0 + 5 * n1 + 8) >> 4;
    */
    uint16_t r = (uint16_t) (((uint16_t) (p1 + n1) >> 1) + z0) >> 1;
    *rp = (uint16_t) (((uint16_t) (r + p1) >> 1) + z0 + 1) >> 1;
    *rn = (uint16_t) (((uint16_t) (r + n1) >> 1) + z0 + 1) >> 1;
}


#define ALIGNMENT     16
#define SUFFIX(name)  name ## 16_c
#include "blur_template.h"
#undef ALIGNMENT
#undef SUFFIX

#define ALIGNMENT     32
#define SUFFIX(name)  name ## 32_c
#include "blur_template.h"
#undef ALIGNMENT
#undef SUFFIX

#if defined(__wasm__) && !defined(__wasm_simd128__)
// See the SIMD version of these functions in ass_bitmap_engine.c
static inline uint64_t load_pair(const BlurPixel *pixels)
{
    uint64_t pair;
    memcpy(&pair, pixels, sizeof(pair));
    return pair;
}

static inline __attribute__((always_inline))
void blur_chunk_n(BlurPixel *restrict dst, BlurPixel *const *taps, size_t x, size_t end,
                  const int16_t *param, const int n, const bool horz)
{
#define TAP(i) load_pair((horz ? taps[0] + (i) : taps[i]) + x)
    uint32_t weight = 0x10000;
    for (int i = 0; i < n; i++)
        weight -= 2 * param[i];
    for (; x < end; x += 2) {
        // a sum is less than 32 bits, so the two pixels do not mix
        uint64_t sum = UINT64_C(0x800000008000) + TAP(n) * weight;
        for (int i = 1; i <= n; i++)
            sum += (TAP(n - i) + TAP(n + i)) * param[i - 1];
        sum = sum >> 16 & UINT64_C(0xFFFF0000FFFF);
        memcpy(dst + x, &sum, sizeof(sum));
    }
#undef TAP
}

static inline __attribute__((always_inline))
void blur_chunk(BlurPixel *restrict dst, BlurPixel *const *taps, size_t x, size_t end,
                const int16_t *param, int n, const bool horz)
{
    switch (n) {
    case 2:  blur_chunk_n(dst, taps, x, end, param, 2, horz); break;
    case 4:  blur_chunk_n(dst, taps, x, end, param, 4, horz); break;
    case 5:  blur_chunk_n(dst, taps, x, end, param, 5, horz); break;
    case 6:  blur_chunk_n(dst, taps, x, end, param, 6, horz); break;
    case 7:  blur_chunk_n(dst, taps, x, end, param, 7, horz); break;
    default: blur_chunk_n(dst, taps, x, end, param, 8, horz); break;
    }
}

static inline int16_t unpack(uint8_t pixel)
{
    return (((pixel << 7) | (pixel >> 1)) + 1) >> 1;
}

void ass_blur_next_row(BlurRows *blur, uint8_t *restrict dst, const uint8_t *restrict src)
{
    const uint64_t dither = blur->y & 1 ? UINT64_C(24) << 32 | 56 : UINT64_C(40) << 32 | 8;
    BlurPixel **rows = blur->rows + blur->y % (2 * blur->ny + 1);
    BlurPixel *row = rows[2 * blur->ny], *result = blur->result;

    for (size_t start = 0; start < blur->stride; start += BLUR_CHUNK) {
        size_t end = FFMIN(start + BLUR_CHUNK, blur->width);
        FlatChunk *flat = &blur->flat[start / BLUR_CHUNK];
        uint8_t value = src ? src[start] : 0;
        uint64_t diff = 0, pixels;
        for (int i = -16; src && i < BLUR_CHUNK; i += 8) {
            memcpy(&pixels, src + start + i, 8);
            diff |= pixels ^ value * UINT64_C(0x0101010101010101);
        }
        if (diff) {
            flat->since = blur->y + 1;
            for (int i = -16; i < BLUR_CHUNK; i++)
                blur->line[start + i] = unpack(src[start + i]);
            blur_chunk(row, blur->taps, start, end, blur->param_x, blur->nx, true);
        } else {
            if (flat->value != value)
                *flat = (FlatChunk) { blur->y, value };
            for (int i = 0; blur->y - flat->since <= 2 * blur->ny && i < BLUR_CHUNK; i++)
                row[start + i] = unpack(value);
        }

        if (blur->y - flat->since >= 2 * blur->ny) {
            if (value) {
                memset(dst + start, value, BLUR_CHUNK);
                memset(blur->used + start, value, BLUR_CHUNK);
            }
            continue;
        }
        blur_chunk(result, rows, start, end, blur->param_y, blur->ny, false);
        for (size_t x = start; x < end; x += 2) {
            uint64_t pair = load_pair(result + x);
            pair = (pair - (pair >> 8 & UINT64_C(0xFF000000FF)) + dither) >> 6;
            blur->used[x]     |= dst[x]     = pair;
            blur->used[x + 1] |= dst[x + 1] = pair >> 32;
        }
    }
    blur->y++;
}
#endif
