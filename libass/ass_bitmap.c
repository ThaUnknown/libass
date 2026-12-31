/*
 * Copyright (C) 2006 Evgeniy Stepanov <eugeni.stepanov@gmail.com>
 * Copyright (C) 2011 Grigori Goronzy <greg@chown.ath.cx>
 * Copyright (c) 2011-2014, Yu Zhuohuang <yuzhuohuang@qq.com>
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

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include <assert.h>
#include <ft2build.h>
#include FT_GLYPH_H
#include FT_OUTLINE_H

#include "ass_utils.h"
#include "ass_outline.h"
#include "ass_bitmap.h"
#include "ass_render.h"


static void be_blur_pre(uint8_t *buf, intptr_t stride, intptr_t width, intptr_t height)
{
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            // This is equivalent to (value * 64 + 127) / 255 for all
            // values from 0 to 256 inclusive. Assist vectorizing
            // compilers by noting that all temporaries fit in 8 bits.
            buf[y * stride + x] =
                (uint8_t) ((buf[y * stride + x] >> 1) + 1) >> 1;
        }
    }
}

static void be_blur_post(uint8_t *buf, intptr_t stride, intptr_t width, intptr_t height)
{
    for (int y = 0; y < height; ++y)
    {
        for (int x = 0; x < width; ++x)
        {
            // This is equivalent to (value * 255 + 32) / 64 for all values
            // from 0 to 96 inclusive, and we only care about 0 to 64.
            uint8_t value = buf[y * stride + x];
            buf[y * stride + x] = (value << 2) - (value > 32);
        }
    }
}

void ass_synth_blur(const BitmapEngine *engine, Bitmap *bm,
                    int be, double blur_r2x, double blur_r2y, ASS_ScratchBuffer *scratch)
{
    if (!bm->buffer)
        return;

    // Apply gaussian blur
    if (blur_r2x > 0.001 || blur_r2y > 0.001)
        ass_gaussian_blur(engine, bm, blur_r2x, blur_r2y, scratch);

    if (!be)
        return;

    // Apply box blur (multiple passes, if requested)
    size_t size = sizeof(uint16_t) * bm->stride * 2;
    uint16_t *tmp = ass_scratch_alloc(scratch, size);
    if (!tmp)
        return;

    int32_t w = bm->w;
    int32_t h = bm->h;
    ptrdiff_t stride = bm->stride;
    uint8_t *buf = bm->buffer;
    if (--be) {
        be_blur_pre(buf, stride, w, h);
        do {
            ENGINE_CALL(engine, be_blur, buf, stride, w, h, tmp);
        } while (--be);
        be_blur_post(buf, stride, w, h);
    }
    ENGINE_CALL(engine, be_blur, buf, stride, w, h, tmp);
}

bool ass_alloc_bitmap(const BitmapEngine *engine, Bitmap *bm,
                      int32_t w, int32_t h, bool zero)
{
    unsigned align = 1 << engine->align_order;
    size_t s = ass_align(align, w);
    // Too often we use ints as offset for bitmaps => use INT_MAX.
    if (s > (INT_MAX - align) / FFMAX(h, 1))
        return false;
    uint8_t *buf = ass_aligned_alloc(align, s * h + align, zero);
    if (!buf)
        return false;
    bm->w = w;
    bm->h = h;
    bm->stride = s;
    bm->buffer = buf;
    bm->parts = NULL;
    bm->n_parts = 0;
    bm->shared = false;
    bm->too_large = false;
    return true;
}

bool ass_realloc_bitmap(const BitmapEngine *engine, Bitmap *bm, int32_t w, int32_t h)
{
    uint8_t *old = bm->buffer;
    if (!ass_alloc_bitmap(engine, bm, w, h, false))
        return false;
    ass_aligned_free(old);
    return true;
}

void ass_free_bitmap(Bitmap *bm)
{
    if (bm->shared)
        return;
    for (size_t i = 0; !bm->buffer && i < bm->n_parts; i++)
        ass_aligned_free(bm->parts[i].buffer);
    ass_aligned_free(bm->buffer);
    free(bm->parts);
}

enum { SPLIT_ROWS = 64, SPLIT_BLOCK = 16, SPLIT_GAP = 3 };     // GAP is in blocks

int32_t ass_split_height(int32_t w, int32_t h)
{
    return (int64_t) w * h < 512 * 512 ? h : SPLIT_ROWS;
}

/**
 * \brief Add a bitmap to rows of pixels
 * \param x, y position of the bitmap, it can start above and end below the rows
 */
void ass_add_bitmap(const BitmapEngine *engine, uint8_t *rows, ptrdiff_t stride, int32_t n_rows,
                    const Bitmap *bm, int32_t x, int32_t y)
{
    int32_t top = FFMAX(-y, 0), h = FFMIN(n_rows - y, bm->h) - top;
    if (h <= 0 || bm->w <= 0)
        return;
    for (size_t i = 0; i < bm->n_parts; i++)
        ass_add_bitmap(engine, rows, stride, n_rows, &bm->parts[i],
                       x + bm->parts[i].left, y + bm->parts[i].top);
    if (!bm->n_parts)
        ENGINE_CALL(engine, add_bitmaps, rows + (y + top) * stride + x, stride,
                    bm->buffer + top * bm->stride, bm->stride, bm->w, h);
}

// Make the part above higher if the last one continues it. A solid shape would
// be drawn in many parts otherwise, once for each clip.
static void merge_last_part(Bitmap *bm)
{
    Bitmap *last = bm->parts + bm->n_parts - 1;
    if (bm->n_parts > 1 && last[-1].left == last->left && last[-1].w == last->w &&
            last[-1].top + last[-1].h == last->top) {
        last[-1].h += last->h;
        bm->n_parts--;
    }
}

/**
 * \brief Add the parts of some rows that are not empty to a bitmap
 * Most of a rotated line or a large outline is empty. Without these areas there
 * is less to store, clip, upload and draw.
 * \param rows row y of the bitmap, copied if the bitmap has no buffer
 * \param used_pixels the rows combined
 */
bool ass_split_rows(const BitmapEngine *engine, Bitmap *bm, uint8_t *rows, ptrdiff_t stride,
                    int32_t y, int32_t y_max, const void *used_pixels)
{
    int blocks = (bm->w + SPLIT_BLOCK - 1) / SPLIT_BLOCK;
    size_t max_parts = (bm->h / ass_split_height(bm->w, bm->h) + 1) * (blocks / SPLIT_GAP + 1);
    if (!bm->parts && !ASS_REALLOC_ARRAY(bm->parts, max_parts))
        return false;

    const uint64_t *used = used_pixels;
    for (int i = 0, end; i < blocks; i = end + 1) {
        end = i;
        if (!(used[2 * i] | used[2 * i + 1]))
            continue;
        for (int next = i; next < blocks && next - end < SPLIT_GAP; next++)
            if (used[2 * next] | used[2 * next + 1])
                end = next + 1;

        int32_t x = i * SPLIT_BLOCK, w = FFMIN(end * SPLIT_BLOCK, bm->w) - x;
        Bitmap part = { x, y, w, y_max - y, stride, rows + x };
        if (!bm->buffer) {
            if (!ass_alloc_bitmap(engine, &part, w, y_max - y, false))
                return false;
            // a constant size, because memcpy() of a short row is a slow call
            for (int row = 0; row < part.h; row++)
                for (int i = 0; i < part.stride; i += SPLIT_BLOCK)
                    memcpy(part.buffer + row * part.stride + i, rows + row * stride + x + i, SPLIT_BLOCK);
        }
        bm->parts[bm->n_parts++] = part;
    }
    if (bm->buffer)
        merge_last_part(bm);
    return true;
}

void ass_split_bitmap(const BitmapEngine *engine, Bitmap *bm, ASS_ScratchBuffer *scratch)
{
    uint64_t *used;
    ptrdiff_t stride = bm->stride;
    if (!bm->buffer || bm->shared || ass_split_height(bm->w, bm->h) == bm->h ||
            !(used = ass_scratch_alloc(scratch, stride)))
        return;
    for (int32_t y = 0, y_max; y < bm->h; y = y_max) {
        uint8_t *rows = bm->buffer + y * stride;
        y_max = FFMIN(y + SPLIT_ROWS, bm->h);
        memset(used, 0, stride);
        // 8 pixels at a time, the build without SIMD needs it
        for (ptrdiff_t i = 0; i < (y_max - y) * stride; i += stride)
            for (ptrdiff_t x = 0; x < stride / 8; x++) {
                uint64_t pixels;
                memcpy(&pixels, rows + i + x * 8, 8);
                used[x] |= pixels;
            }
        // without the list of parts, the whole bitmap is drawn
        if (!ass_split_rows(engine, bm, rows, stride, y, y_max, used))
            return;
    }
}

bool ass_copy_bitmap(const BitmapEngine *engine, Bitmap *dst, const Bitmap *src)
{
    if (!src->buffer) {
        memset(dst, 0, sizeof(*dst));
        return true;
    }
    if (!ass_alloc_bitmap(engine, dst, src->w, src->h, false))
        return false;
    dst->left = src->left;
    dst->top  = src->top;
    if (dst->stride == src->stride) {
        memcpy(dst->buffer, src->buffer, src->stride * src->h);
        return true;
    }
    // Rasterized bitmaps have the stride of their tiles
    for (int32_t y = 0; y < src->h; y++) {
        uint8_t *row = dst->buffer + y * dst->stride;
        memcpy(row, src->buffer + y * src->stride, src->w);
        memset(row + src->w, 0, dst->stride - src->w);
    }
    return true;
}

// Add the runs of tiles that are not empty. The buffer has no pixels outside of them.
static bool split_tiles(const BitmapEngine *engine, Bitmap *bm, const uint8_t *empty, size_t tiles)
{
    if (!ASS_REALLOC_ARRAY(bm->parts, tiles + 1))
        return false;
    int size = 1 << engine->tile_order, columns = bm->stride / size;
    // One part must exist, a bitmap without parts has pixels everywhere
    bm->parts[bm->n_parts++] = (Bitmap) { 0, 0, 0, FFMIN(2 * size, bm->h), bm->stride, bm->buffer };
    // Two rows of tiles have the same parts, because each part has a fixed cost
    for (int32_t y = 0; y < bm->h; y += 2 * size, empty += 2 * columns) {
        for (int32_t x = 0; x < bm->w; x += size) {
            uint8_t *tile = bm->buffer + y * bm->stride + x;
            bool empty0 = empty[x / size], empty1 = y + size >= bm->h || empty[x / size + columns];
            if (empty0 && empty1)
                continue;
            if (empty0)
                ENGINE_CALL(engine, fill_solid, tile, bm->stride, 0);
            if (empty1 && y + size < bm->h)
                ENGINE_CALL(engine, fill_solid, tile + size * bm->stride, bm->stride, 0);
            int32_t x_max = FFMIN(x + size, bm->w);
            Bitmap *last = &bm->parts[bm->n_parts - 1];
            if (last->top == y && last->left + last->w == x)
                last->w = x_max - last->left;
            else
                bm->parts[bm->n_parts++] = (Bitmap) {
                    x, y, x_max - x, FFMIN(2 * size, bm->h - y), bm->stride, tile
                };
        }
        merge_last_part(bm);
    }
    return true;
}

/**
 * \brief Rasterize outlines
 * The pixels of a large sparse bitmap are only in its parts.
 * \param window the part of a very large bitmap to render, or NULL. Without
 * pixels in the window the bitmap has no width, but it still has a position.
 */
bool ass_outline_to_bitmap(RenderContext *state, Bitmap *bm,
                           ASS_Outline *outline1, ASS_Outline *outline2,
                           const ASS_Rect *window)
{
    ASS_Renderer *render_priv = state->renderer;
    RasterizerData *rst = &state->rasterizer;
    if (outline1 && !ass_rasterizer_set_outline(rst, outline1, false)) {
        ass_msg(render_priv->library, MSGL_WARN, "Failed to process glyph outline!\n");
        return false;
    }
    if (outline2 && !ass_rasterizer_set_outline(rst, outline2, !!outline1)) {
        ass_msg(render_priv->library, MSGL_WARN, "Failed to process glyph outline!\n");
        return false;
    }
    if (rst->bbox.x_min > rst->bbox.x_max || rst->bbox.y_min > rst->bbox.y_max)
        return false;

    // enlarge by 1/64th of pixel to bypass slow rasterizer path, add 1 pixel for shift_bitmap
    int32_t x_min = (rst->bbox.x_min -   1) >> 6;
    int32_t y_min = (rst->bbox.y_min -   1) >> 6;
    int32_t x_max = (rst->bbox.x_max + 127) >> 6;
    int32_t y_max = (rst->bbox.y_max + 127) >> 6;
    int mask = (1 << render_priv->engine.tile_order) - 1;
    bm->full_left = x_min;
    bm->full_top  = y_min;
    if (window) {
        // Leave out whole tiles, so the other ones have the same pixels
        x_min += FFMAX(window->x_min - x_min, 0) & ~mask;
        y_min += FFMAX(window->y_min - y_min, 0) & ~mask;
        x_max = FFMIN(x_max, window->x_max);
        y_max = FFMIN(y_max, window->y_max);
        if (x_min >= x_max || y_min >= y_max) {
            bm->left = x_min;
            bm->top  = y_min;
            return ass_alloc_bitmap(&render_priv->engine, bm, 0, 0, false);
        }
    } else if ((int64_t) (x_max - x_min) * (y_max - y_min) > ass_max_bitmap_area(render_priv)) {
        *bm = (Bitmap) { .too_large = true };
        return true;
    }
    int32_t w = x_max - x_min;
    int32_t h = y_max - y_min;

    // XXX: is that possible to trigger at all?
    if (w < 0 || h < 0 || w > INT_MAX - mask || h > INT_MAX - mask) {
        ass_msg(render_priv->library, MSGL_WARN,
                "Glyph bounding box too large: %dx%dpx", w, h);
        return false;
    }

    int32_t tile_w = (w + mask) & ~mask;
    int32_t tile_h = (h + mask) & ~mask;
    if (!ass_alloc_bitmap(&render_priv->engine, bm, tile_w, tile_h, false))
        return false;
    bm->left = x_min;
    bm->top  = y_min;

    size_t tiles = (size_t) bm->stride * tile_h >> 2 * render_priv->engine.tile_order;
    rst->bitmap = bm->buffer;
    rst->empty = ass_split_height(w, h) != h ?
        ass_scratch_alloc(&state->scratch_buffer, tiles) : NULL;
    if (rst->empty)
        memset(rst->empty, 0, tiles);

    if (!ass_rasterizer_fill(&render_priv->engine, rst, bm->buffer,
                             x_min, y_min, bm->stride, tile_h, bm->stride)) {
        ass_msg(render_priv->library, MSGL_WARN, "Failed to rasterize glyph!\n");
        ass_free_bitmap(bm);
        return false;
    }

    // Leave out the tile padding, later steps process every pixel
    bm->w = w;
    bm->h = h;

    if (rst->empty && !split_tiles(&render_priv->engine, bm, rst->empty, tiles)) {
        ass_free_bitmap(bm);
        return false;
    }
    return true;
}

/**
 * \brief fix outline bitmap
 *
 * The glyph bitmap is subtracted from outline bitmap. This way looks much
 * better in some cases.
 */
void ass_fix_outline(const BitmapEngine *engine, Bitmap *bm_g, Bitmap *bm_o)
{
    if (!bm_g->buffer || !bm_o->buffer)
        return;

    int32_t l = FFMAX(bm_o->left, bm_g->left);
    int32_t t = FFMAX(bm_o->top,  bm_g->top);
    int32_t r = FFMIN(bm_o->left + bm_o->stride, bm_g->left + bm_g->stride);
    int32_t b = FFMIN(bm_o->top  + bm_o->h,      bm_g->top  + bm_g->h);
    if (l >= r || t >= b)
        return;

    const uint8_t *g = bm_g->buffer + (t - bm_g->top) * bm_g->stride + (l - bm_g->left);
    uint8_t *o = bm_o->buffer + (t - bm_o->top) * bm_o->stride + (l - bm_o->left);

    // bm_g and bm_o never share a buffer
    ENGINE_CALL(engine, fix_outline, o, bm_o->stride, g, bm_g->stride,
                r - l, b - t);
}

/**
 * \brief Shift a bitmap by the fraction of a pixel in x and y direction
 * expressed in 26.6 fixed point
 */
void ass_shift_bitmap(const BitmapEngine *engine, Bitmap *bm,
                      int shift_x, int shift_y)
{
    assert((shift_x & ~63) == 0 && (shift_y & ~63) == 0);

    if (!bm->buffer || bm->w <= 0 || bm->h <= 0)
        return;

    // Shift in x direction
    if (shift_x && bm->w > 1)
        ENGINE_CALL(engine, shift_horz, bm->buffer, bm->stride,
                    bm->w, bm->h, shift_x);

    // Shift in y direction
    if (shift_y && bm->h > 1)
        ENGINE_CALL(engine, shift_vert, bm->buffer, bm->stride,
                    bm->w, bm->h, shift_y);
}
