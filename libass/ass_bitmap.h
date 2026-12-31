/*
 * Copyright (C) 2006 Evgeniy Stepanov <eugeni.stepanov@gmail.com>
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

#ifndef LIBASS_BITMAP_H
#define LIBASS_BITMAP_H

#include <stdbool.h>
#include <ft2build.h>
#include FT_GLYPH_H

#include "ass.h"
#include "ass_outline.h"
#include "ass_bitmap_engine.h"
#include "ass_utils.h"

typedef struct bitmap {
    int32_t left, top;
    int32_t w, h;         // width, height
    ptrdiff_t stride;
    uint8_t *buffer;      // h * stride buffer
    // If there are any, only these areas have pixels. They are relative to this
    // bitmap, and own their buffers if this bitmap has none.
    struct bitmap *parts;
    size_t n_parts;
    bool shared;          // another bitmap owns the memory
    bool too_large;       // it is empty, because it needs a window
    int32_t full_left, full_top;    // left and top without the window
} Bitmap;

// A bitmap at a position in a larger one
typedef struct {
    const Bitmap *bm;
    int32_t x, y;
} BitmapPiece;

bool ass_alloc_bitmap(const BitmapEngine *engine, Bitmap *bm, int32_t w, int32_t h, bool zero);
bool ass_realloc_bitmap(const BitmapEngine *engine, Bitmap *bm, int32_t w, int32_t h);
bool ass_copy_bitmap(const BitmapEngine *engine, Bitmap *dst, const Bitmap *src);
void ass_free_bitmap(Bitmap *bm);
void ass_add_bitmap(const BitmapEngine *engine, uint8_t *rows, ptrdiff_t stride, int32_t n_rows,
                    const Bitmap *bm, int32_t x, int32_t y);
int32_t ass_split_height(int32_t w, int32_t h);
bool ass_split_rows(const BitmapEngine *engine, Bitmap *bm, uint8_t *rows, ptrdiff_t stride,
                    int32_t y, int32_t y_max, const void *used_pixels);
void ass_split_bitmap(const BitmapEngine *engine, Bitmap *bm, ASS_ScratchBuffer *scratch);

struct render_context;

bool ass_outline_to_bitmap(struct render_context *state, Bitmap *bm,
                           ASS_Outline *outline1, ASS_Outline *outline2,
                           const ASS_Rect *window);

void ass_synth_blur(const BitmapEngine *engine, Bitmap *bm,
                    int be, double blur_r2x, double blur_r2y, ASS_ScratchBuffer *scratch);

bool ass_blur_pieces(const BitmapEngine *engine, Bitmap *bm, const BitmapPiece *pieces,
                     size_t count, double r2x, double r2y, bool split, ASS_ScratchBuffer *scratch);
bool ass_gaussian_blur(const BitmapEngine *engine, Bitmap *bm,
                       double r2x, double r2y, ASS_ScratchBuffer *scratch);
void ass_shift_bitmap(const BitmapEngine *engine, Bitmap *bm,
                      int shift_x, int shift_y);
void ass_fix_outline(const BitmapEngine *engine, Bitmap *bm_g, Bitmap *bm_o);

#endif                          /* LIBASS_BITMAP_H */
