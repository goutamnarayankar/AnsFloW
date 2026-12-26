/* Anspectra native acceleration (optional).
 *
 * Buffer-protocol only: no NumPy C-API dependency, so building needs
 * just a C compiler and Python headers. All functions take contiguous
 * uint8 buffers plus explicit dimensions and return bytes / scalars.
 * Results are bit-exact with the pure-Python/NumPy implementations.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Checked h*w*c: absurd dimensions from a direct caller must raise,
 * never overflow Py_ssize_t (signed overflow is UB). */
static int checked_size(long h, long w, long c, Py_ssize_t *out) {
    if (h <= 0 || w <= 0 || c <= 0) return -1;
    if ((Py_ssize_t)h > PY_SSIZE_T_MAX / (Py_ssize_t)w) return -1;
    Py_ssize_t hw = (Py_ssize_t)h * (Py_ssize_t)w;
    if (hw > PY_SSIZE_T_MAX / (Py_ssize_t)c) return -1;
    *out = hw * (Py_ssize_t)c;
    return 0;
}

static int get_buffer(PyObject *obj, Py_buffer *view, Py_ssize_t expected) {
    if (PyObject_GetBuffer(obj, view, PyBUF_SIMPLE) < 0) return -1;
    if (view->len != expected) {
        PyBuffer_Release(view);
        PyErr_SetString(PyExc_ValueError, "buffer size does not match dimensions");
        return -1;
    }
    return 0;
}

/* scan(cur, ref, h, w, c, threshold, halo, block)
 * -> (dirty_bytes, changed_count, max_ignored)
 * A pixel is changed when max-channel |cur-ref| > threshold.
 * A block is dirty when a changed pixel lies within `halo` pixels
 * (Chebyshev) of the block rectangle: exactly dilate-then-block-any.
 * max_ignored is the largest residual among unchanged pixels.
 */
static PyObject *native_scan(PyObject *self, PyObject *args) {
    PyObject *cur_obj, *ref_obj;
    long h, w, c, threshold, halo, block;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOllllll", &cur_obj, &ref_obj,
                          &h, &w, &c, &threshold, &halo, &block))
        return NULL;
    if (h <= 0 || w <= 0 || c <= 0 || block <= 0 || halo < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions");
        return NULL;
    }
    if (halo > h && halo > w) halo = h > w ? h : w;  /* == whole frame */
    Py_buffer cur, ref;
    Py_ssize_t expected;
    if (checked_size(h, w, c, &expected) < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions");
        return NULL;
    }
    if (get_buffer(cur_obj, &cur, expected) < 0) return NULL;
    if (get_buffer(ref_obj, &ref, expected) < 0) {
        PyBuffer_Release(&cur);
        return NULL;
    }
    long by = (h + block - 1) / block;
    long bx = (w + block - 1) / block;
    unsigned char *dirty = calloc((size_t)by * bx, 1);
    if (!dirty) {
        PyBuffer_Release(&cur); PyBuffer_Release(&ref);
        return PyErr_NoMemory();
    }
    const unsigned char *a = cur.buf, *b = ref.buf;
    long long changed = 0;
    long max_ignored = 0;
    for (long y = 0; y < h; y++) {
        /* Mostly-static streams: identical rows skip in SIMD memcmp. */
        if (memcmp(a + (size_t)y * w * c, b + (size_t)y * w * c,
                   (size_t)w * c) == 0)
            continue;
        for (long x = 0; x < w; x++) {
            const unsigned char *pa = a + ((size_t)y * w + x) * c;
            const unsigned char *pb = b + ((size_t)y * w + x) * c;
            int residual = 0;
            for (long ch = 0; ch < c; ch++) {
                int d = (int)pa[ch] - (int)pb[ch];
                if (d < 0) d = -d;
                if (d > residual) residual = d;
            }
            if (residual > threshold) {
                changed++;
                long y0 = y - halo, y1 = y + halo;
                long x0 = x - halo, x1 = x + halo;
                if (y0 < 0) y0 = 0;
                if (x0 < 0) x0 = 0;
                if (y1 >= h) y1 = h - 1;
                if (x1 >= w) x1 = w - 1;
                for (long ty = y0 / block; ty <= y1 / block; ty++)
                    for (long tx = x0 / block; tx <= x1 / block; tx++)
                        dirty[ty * bx + tx] = 1;
            } else if (residual > max_ignored) {
                max_ignored = residual;
            }
        }
    }
    PyObject *dirty_bytes = PyByteArray_FromStringAndSize(
        (const char *)dirty, (Py_ssize_t)by * bx);
    free(dirty);
    PyBuffer_Release(&cur);
    PyBuffer_Release(&ref);
    if (!dirty_bytes) return NULL;
    PyObject *result = PyTuple_Pack(3, dirty_bytes,
                                    PyLong_FromLongLong(changed),
                                    PyLong_FromLong(max_ignored));
    Py_DECREF(dirty_bytes);
    return result;
}

/* tile_scores(cur, ref, h, w, c, tile) -> bytes of float32 (by*bx)
 * Mean absolute per-channel change per tile (Cortex surprise). */
static PyObject *native_tile_scores(PyObject *self, PyObject *args) {
    PyObject *cur_obj, *ref_obj;
    long h, w, c, tile;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOllll", &cur_obj, &ref_obj, &h, &w, &c, &tile))
        return NULL;
    if (h <= 0 || w <= 0 || c <= 0 || tile <= 0) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions");
        return NULL;
    }
    Py_buffer cur, ref;
    Py_ssize_t expected;
    if (checked_size(h, w, c, &expected) < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions");
        return NULL;
    }
    if (get_buffer(cur_obj, &cur, expected) < 0) return NULL;
    if (get_buffer(ref_obj, &ref, expected) < 0) {
        PyBuffer_Release(&cur);
        return NULL;
    }
    long by = (h + tile - 1) / tile;
    long bx = (w + tile - 1) / tile;
    /* Integer totals: max per tile 255*c*tile*tile fits uint64 for
     * any sane tile; segment loops avoid per-pixel division. */
    unsigned long long *totals =
        calloc((size_t)by * bx, sizeof(unsigned long long));
    if (!totals) {
        PyBuffer_Release(&cur); PyBuffer_Release(&ref);
        return PyErr_NoMemory();
    }
    const unsigned char *a = cur.buf, *b = ref.buf;
    for (long ty = 0; ty < by; ty++) {
        long y1 = ty * tile + tile < h ? ty * tile + tile : h;
        for (long tx = 0; tx < bx; tx++) {
            long x0 = tx * tile;
            long x1 = x0 + tile < w ? x0 + tile : w;
            unsigned long long total = 0;
            for (long y = ty * tile; y < y1; y++) {
                const unsigned char *pa =
                    a + ((size_t)y * w + x0) * c;
                const unsigned char *pb =
                    b + ((size_t)y * w + x0) * c;
                size_t n = (size_t)(x1 - x0) * c;
                if (memcmp(pa, pb, n) == 0) continue;
                for (size_t i = 0; i < n; i++) {
                    int d = (int)pa[i] - (int)pb[i];
                    total += (unsigned long long)(d < 0 ? -d : d);
                }
            }
            totals[ty * bx + tx] = total;
        }
    }
    PyObject *out = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)by * bx * 4);
    if (out) {
        float *scores = (float *)PyByteArray_AS_STRING(out);
        for (long ty = 0; ty < by; ty++) {
            long th = tile < h - ty * tile ? tile : h - ty * tile;
            for (long tx = 0; tx < bx; tx++) {
                long tw = tile < w - tx * tile ? tile : w - tx * tile;
                scores[ty * bx + tx] =
                    (float)(totals[ty * bx + tx] / ((double)th * tw * c));
            }
        }
    }
    free(totals);
    PyBuffer_Release(&cur);
    PyBuffer_Release(&ref);
    return out;
}

/* robust_scan(cur, ref, h, w, c, block, shift_scaled, strong, pixel_thr)
 * -> (bytes float32 by*bx*4, changed_count, max_residual)
 * Per-block noise-robust surprise statistics (see anspectra.noise),
 * computed on a half-resolution cell grid (2x2 cells) so the scan
 * costs a fraction of a dense pass:
 *   [0] coherent: max |3x3 box-smoothed cell luma diff - shift|
 *       (cell luma diff = mean over the 2x2 cell of d0+2*d1+d2,
 *        i.e. 4x luma diff; shift_scaled = shift*4, edge-replicated
 *        cell borders; coherent = |sum9 - 36*shift_scaled|/144)
 *   [1] mean_abs: mean max-channel |cur-ref| over sampled pixels
 *       (top-left pixel of each cell)
 *   [2] frac_strong: sampled fraction with residual > strong
 *   [3] max_residual: largest sampled residual in block
 * changed_count counts sampled pixels with residual > pixel_thr.
 * Matches the NumPy fallback in anspectra.noise to float32 rounding. */
static PyObject *native_robust_scan(PyObject *self, PyObject *args) {
    PyObject *cur_obj, *ref_obj;
    long h, w, c, block, shift_scaled, strong, pixel_thr;
    (void)self;
    if (!PyArg_ParseTuple(args, "OOlllllll", &cur_obj, &ref_obj,
                          &h, &w, &c, &block, &shift_scaled, &strong,
                          &pixel_thr))
        return NULL;
    if (h <= 0 || w <= 0 || c <= 0 || block <= 0) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions");
        return NULL;
    }
    Py_buffer cur, ref;
    Py_ssize_t expected;
    if (checked_size(h, w, c, &expected) < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions");
        return NULL;
    }
    if (get_buffer(cur_obj, &cur, expected) < 0) return NULL;
    if (get_buffer(ref_obj, &ref, expected) < 0) {
        PyBuffer_Release(&cur);
        return NULL;
    }
    long by = (h + block - 1) / block;
    long bx = (w + block - 1) / block;
    long ch = (h + 1) / 2, cw = (w + 1) / 2; /* cell grid */
    size_t ncells = (size_t)ch * (size_t)cw;
    size_t nblocks = (size_t)by * (size_t)bx;
    int16_t *cell = malloc(ncells * sizeof(int16_t));
    int32_t *hsum = malloc(ncells * sizeof(int32_t));
    double *sum_abs = calloc(nblocks, sizeof(double));
    long *strong_count = calloc(nblocks, sizeof(long));
    long *sample_count = calloc(nblocks, sizeof(long));
    int *block_max = calloc(nblocks, sizeof(int));
    float *coherent = calloc(nblocks, sizeof(float));
    if (!cell || !hsum || !sum_abs || !strong_count || !sample_count
            || !block_max || !coherent) {
        free(cell); free(hsum); free(sum_abs); free(strong_count);
        free(sample_count); free(block_max); free(coherent);
        PyBuffer_Release(&cur); PyBuffer_Release(&ref);
        return PyErr_NoMemory();
    }
    const unsigned char *a = cur.buf, *b = ref.buf;
    long long changed = 0;
    long max_residual = 0;
    /* Pass 1, parallel over block rows: cell luma means + sampled
     * residual statistics. Cell (cy, cx) covers pixels (2cy..2cy+1,
     * 2cx..2cx+1) clipped to the frame; it belongs to the block of its
     * top-left pixel. */
#pragma omp parallel for schedule(static) reduction(+:changed) \
    reduction(max:max_residual)
    for (long ty = 0; ty < by; ty++) {
        long cy0 = (ty * block + 1) / 2;
        long cy1 = ((ty + 1) * block + 1) / 2;
        if (cy1 > ch) cy1 = ch;
        for (long cy = cy0; cy < cy1; cy++) {
            long y = 2 * cy;
            long yb = y + 1 < h ? y + 1 : y;
            const unsigned char *ra0 = a + (size_t)y * w * c;
            const unsigned char *rb0 = b + (size_t)y * w * c;
            const unsigned char *ra1 = a + (size_t)yb * w * c;
            const unsigned char *rb1 = b + (size_t)yb * w * c;
            for (long tx = 0; tx < bx; tx++) {
                long cx0 = (tx * block + 1) / 2;
                long cx1 = ((tx + 1) * block + 1) / 2;
                if (cx1 > cw) cx1 = cw;
                size_t blk = (size_t)ty * bx + (size_t)tx;
                double blk_sum = 0.0;
                long blk_strong = 0, blk_samples = 0;
                int blk_max = 0;
                for (long cx = cx0; cx < cx1; cx++) {
                    long x = 2 * cx;
                    long xb = x + 1 < w ? x + 1 : x;
                    const unsigned char *pa = ra0 + (size_t)x * c;
                    const unsigned char *pb = rb0 + (size_t)x * c;
                    long luma_sum;
                    int residual;
                    if (c == 3) {
                        const unsigned char *pa_r = ra0 + (size_t)xb * 3;
                        const unsigned char *pb_r = rb0 + (size_t)xb * 3;
                        const unsigned char *pa_d = ra1 + (size_t)x * 3;
                        const unsigned char *pb_d = rb1 + (size_t)x * 3;
                        const unsigned char *pa_dr = ra1 + (size_t)xb * 3;
                        const unsigned char *pb_dr = rb1 + (size_t)xb * 3;
                        luma_sum =
                            ((int)pa[0] - pb[0]) + 2 * ((int)pa[1] - pb[1])
                            + ((int)pa[2] - pb[2])
                            + ((int)pa_r[0] - pb_r[0])
                            + 2 * ((int)pa_r[1] - pb_r[1])
                            + ((int)pa_r[2] - pb_r[2])
                            + ((int)pa_d[0] - pb_d[0])
                            + 2 * ((int)pa_d[1] - pb_d[1])
                            + ((int)pa_d[2] - pb_d[2])
                            + ((int)pa_dr[0] - pb_dr[0])
                            + 2 * ((int)pa_dr[1] - pb_dr[1])
                            + ((int)pa_dr[2] - pb_dr[2]);
                        int d0 = (int)pa[0] - pb[0];
                        int d1 = (int)pa[1] - pb[1];
                        int d2 = (int)pa[2] - pb[2];
                        if (d0 < 0) d0 = -d0;
                        if (d1 < 0) d1 = -d1;
                        if (d2 < 0) d2 = -d2;
                        residual = d0 > d1 ? d0 : d1;
                        if (d2 > residual) residual = d2;
                    } else {
                        const long ys[2] = {y, yb};
                        const long xs[2] = {x, xb};
                        luma_sum = 0;
                        for (int j = 0; j < 2; j++) {
                            for (int i = 0; i < 2; i++) {
                                const unsigned char *qa =
                                    a + ((size_t)ys[j] * w + xs[i]) * c;
                                const unsigned char *qb =
                                    b + ((size_t)ys[j] * w + xs[i]) * c;
                                if (c == 1) {
                                    luma_sum += 4 * ((int)qa[0] - qb[0]);
                                } else {
                                    luma_sum += ((int)qa[0] - qb[0])
                                        + 2 * ((int)qa[1] - qb[1])
                                        + ((int)qa[2] - qb[2]);
                                }
                            }
                        }
                        residual = 0;
                        for (long chn = 0; chn < c; chn++) {
                            int d = (int)pa[chn] - (int)pb[chn];
                            if (d < 0) d = -d;
                            if (d > residual) residual = d;
                        }
                    }
                    cell[(size_t)cy * cw + cx] = (int16_t)luma_sum;
                    blk_sum += (double)residual;
                    blk_samples++;
                    if (residual > strong) blk_strong++;
                    if (residual > blk_max) blk_max = residual;
                    if (residual > pixel_thr) changed++;
                    if (residual > max_residual) max_residual = residual;
                }
                sum_abs[blk] += blk_sum;
                strong_count[blk] += blk_strong;
                sample_count[blk] += blk_samples;
                if (blk_max > block_max[blk]) block_max[blk] = blk_max;
            }
        }
    }
    /* Pass 2: horizontal 3-tap sliding sums over cells. */
#pragma omp parallel for schedule(static)
    for (long cy = 0; cy < ch; cy++) {
        const int16_t *crow = cell + (size_t)cy * cw;
        int32_t *hrow = hsum + (size_t)cy * cw;
        long sum = (long)crow[0] + crow[0]
                 + (cw > 1 ? crow[1] : crow[0]);
        for (long cx = 0; cx < cw; cx++) {
            hrow[cx] = (int32_t)sum;
            long xout = cx - 1 < 0 ? 0 : cx - 1;
            long xin = cx + 2 >= cw ? cw - 1 : cx + 2;
            sum += (long)crow[xin] - (long)crow[xout];
        }
    }
    /* Pass 3, parallel over block rows: vertical 3-tap sum and the
     * per-block maximum coherent (illumination-compensated) score. */
#pragma omp parallel for schedule(static)
    for (long ty = 0; ty < by; ty++) {
        long cy0 = (ty * block + 1) / 2;
        long cy1 = ((ty + 1) * block + 1) / 2;
        if (cy1 > ch) cy1 = ch;
        for (long cy = cy0; cy < cy1; cy++) {
            const int32_t *rows[3];
            for (long dy = -1; dy <= 1; dy++) {
                long yy = cy + dy;
                if (yy < 0) yy = 0;
                if (yy >= ch) yy = ch - 1;
                rows[dy + 1] = hsum + (size_t)yy * cw;
            }
            for (long tx = 0; tx < bx; tx++) {
                long cx0 = (tx * block + 1) / 2;
                long cx1 = ((tx + 1) * block + 1) / 2;
                if (cx1 > cw) cx1 = cw;
                size_t blk = (size_t)ty * bx + (size_t)tx;
                long blk_best = (long)(coherent[blk] * 144.0f);
                for (long cx = cx0; cx < cx1; cx++) {
                    long sum = (long)rows[0][cx] + rows[1][cx]
                             + rows[2][cx];
                    long dev = sum - 36 * shift_scaled;
                    if (dev < 0) dev = -dev;
                    if (dev > blk_best) blk_best = dev;
                }
                coherent[blk] = (float)blk_best / 144.0f;
            }
        }
    }
    PyObject *out = PyByteArray_FromStringAndSize(
        NULL, (Py_ssize_t)nblocks * 4 * 4);
    if (out) {
        float *stats = (float *)PyByteArray_AS_STRING(out);
        for (size_t blk = 0; blk < nblocks; blk++) {
            double count = sample_count[blk] > 0
                         ? (double)sample_count[blk] : 1.0;
            stats[blk * 4 + 0] = coherent[blk];
            stats[blk * 4 + 1] = (float)(sum_abs[blk] / count);
            stats[blk * 4 + 2] = (float)(strong_count[blk] / count);
            stats[blk * 4 + 3] = (float)block_max[blk];
        }
    }
    free(cell); free(hsum); free(sum_abs); free(strong_count);
    free(sample_count); free(block_max); free(coherent);
    PyBuffer_Release(&cur);
    PyBuffer_Release(&ref);
    if (!out) return NULL;
    PyObject *result = PyTuple_Pack(3, out,
                                    PyLong_FromLongLong(changed),
                                    PyLong_FromLong(max_residual));
    Py_DECREF(out);
    return result;
}

static int gray_at(const unsigned char *p, long c) {
    if (c == 1) return p[0];
    float g = (float)p[0] * 0.299f + (float)p[1] * 0.587f
            + (float)p[2] * 0.114f;
    if (g < 0.0f) g = 0.0f;
    if (g > 255.0f) g = 255.0f;
    return (int)g; /* truncation, matching NumPy astype(uint8) */
}

/* sobel(data, h, w, c) -> bytes h*w : grayscale + Sobel magnitude,
 * edge-replicated borders, hypot clipped to 255, truncated. */
static PyObject *native_sobel(PyObject *self, PyObject *args) {
    PyObject *obj;
    long h, w, c;
    (void)self;
    if (!PyArg_ParseTuple(args, "Olll", &obj, &h, &w, &c)) return NULL;
    if (h <= 0 || w <= 0 || (c != 1 && c != 3 && c != 4)) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions");
        return NULL;
    }
    Py_buffer view;
    Py_ssize_t expected;
    if (checked_size(h, w, c, &expected) < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions");
        return NULL;
    }
    if (get_buffer(obj, &view, expected) < 0) return NULL;
    const unsigned char *a = view.buf;
    unsigned char *gray = malloc((size_t)h * w);
    PyObject *out = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)h * w);
    if (!gray || !out) {
        free(gray); Py_XDECREF(out); PyBuffer_Release(&view);
        return PyErr_NoMemory();
    }
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < h * w; i++) gray[i] = (unsigned char)gray_at(a + (size_t)i * c, c);
    unsigned char *dst = (unsigned char *)PyByteArray_AS_STRING(out);
#pragma omp parallel for schedule(static)
    for (long y = 0; y < h; y++) {
        long ym = y > 0 ? y - 1 : 0, yp = y < h - 1 ? y + 1 : h - 1;
        for (long x = 0; x < w; x++) {
            long xm = x > 0 ? x - 1 : 0, xp = x < w - 1 ? x + 1 : w - 1;
            int gx = (gray[ym * w + xp] + 2 * gray[y * w + xp] + gray[yp * w + xp])
                   - (gray[ym * w + xm] + 2 * gray[y * w + xm] + gray[yp * w + xm]);
            int gy = (gray[yp * w + xm] + 2 * gray[yp * w + x] + gray[yp * w + xp])
                   - (gray[ym * w + xm] + 2 * gray[ym * w + x] + gray[ym * w + xp]);
            int sq = gx * gx + gy * gy;
            dst[y * w + x] = (unsigned char)(
                sq >= 65025 ? 255 : (int)sqrtf((float)sq));
        }
    }
    free(gray);
    PyBuffer_Release(&view);
    return out;
}

/* ---- box blur -------------------------------------------------------
 * Separable box blur, edge replication, exact rational mean rounded to
 * nearest. Bit-exact with the pure-Python/NumPy fallback:
 *   - Horizontal and vertical sums are exact integers (int32: the
 *     largest possible sum is 255*(2*radius+1)^2, which fits for the
 *     radius <= 1024 accepted here; the Python API caps radius at 512).
 *   - denom = (2*radius+1)^2 is odd, so sum/denom is never exactly
 *     x.5 and round-half-even == round-half-up == trunc(v + 0.5).
 *     The reciprocal-multiply form below cannot cross a rounding
 *     boundary: the exact value is at least 1/(2*denom) from the
 *     nearest .5 boundary, while the float path (denom <= 1089) errs
 *     by < 3.1e-5 << 1/(2*1089) and the double path by ~1e-13.
 *
 * Performance vs the previous two-pass version:
 *   - Fused row bands: horizontal sums for a band of output rows (plus
 *     halo) live in a cache-sized per-thread buffer (uint16; a banded
 *     radius <= 32 sum fits) instead of a full h*w*c int32
 *     intermediate (25 MB at 1080p RGB, re-mmap'd and page-faulted on
 *     every call), and the vertical pass reads them back from cache
 *     in column blocks that keep the accumulator L1-resident. Bands
 *     are the OpenMP parallel unit.
 *   - int32 vertical accumulator (was int64) and reciprocal-multiply
 *     rounding (was a libm rint() call plus double division per
 *     element); both vertical kernels are simple restrict-pointer
 *     streaming loops that auto-vectorise, with AVX2 clones on
 *     GCC/x86_64 (runtime-dispatched, SSE2 elsewhere).
 *   - Horizontal pass: direct-tap widening sums for radius <= 4
 *     (vectorised over the element index), otherwise a
 *     channel-specialised (1 and 3) sliding window split into
 *     head/middle/tail segments with no per-pixel border clamps.
 *   - GIL released for the compute; large radii (> 32, where band halo
 *     recomputation would dominate) use column strips over a full
 *     intermediate, still with the int32/reciprocal kernels.
 */
#if defined(_MSC_VER)
#define ANS_RESTRICT __restrict
#else
#define ANS_RESTRICT restrict
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#define ANS_AVX2_CLONE __attribute__((target_clones("avx2", "default")))
#else
#define ANS_AVX2_CLONE
#endif

#ifndef ANSPECTRA_BLUR_BAND_BYTES
#define ANSPECTRA_BLUR_BAND_BYTES (768 * 1024)
#endif
#define ANSPECTRA_BLUR_BAND_MAX_RADIUS 32

ANS_AVX2_CLONE
static void blur_convert_f32(const int32_t *ANS_RESTRICT acc,
                             unsigned char *ANS_RESTRICT out,
                             long span, float scale) {
    for (long i = 0; i < span; i++)
        out[i] = (unsigned char)((float)acc[i] * scale + 0.5f);
}

ANS_AVX2_CLONE
static void blur_convert_f64(const int32_t *ANS_RESTRICT acc,
                             unsigned char *ANS_RESTRICT out,
                             long span, double scale) {
    for (long i = 0; i < span; i++)
        out[i] = (unsigned char)((double)acc[i] * scale + 0.5);
}

ANS_AVX2_CLONE
static void blur_acc_addsub(int32_t *ANS_RESTRICT acc,
                            const int32_t *ANS_RESTRICT rin,
                            const int32_t *ANS_RESTRICT rout, long span) {
    for (long i = 0; i < span; i++) acc[i] += rin[i] - rout[i];
}

ANS_AVX2_CLONE
static void blur_acc_add(int32_t *ANS_RESTRICT acc,
                         const int32_t *ANS_RESTRICT row, long span) {
    for (long i = 0; i < span; i++) acc[i] += row[i];
}

ANS_AVX2_CLONE
static void blur_acc_set_scaled(int32_t *ANS_RESTRICT acc,
                                const int32_t *ANS_RESTRICT row,
                                long span, int32_t mul) {
    for (long i = 0; i < span; i++) acc[i] = mul * row[i];
}

ANS_AVX2_CLONE
static void blur_acc_add_scaled(int32_t *ANS_RESTRICT acc,
                                const int32_t *ANS_RESTRICT row,
                                long span, int32_t mul) {
    for (long i = 0; i < span; i++) acc[i] += mul * row[i];
}

/* uint16-row variants for the banded path (radius <= 32, so a
 * horizontal sum is at most 65*255 = 16575 and fits in uint16).
 * Halving the intermediate's footprint keeps bands cache-resident
 * and halves vertical-pass read traffic. */
ANS_AVX2_CLONE
static void blur_acc_addsub_u16(int32_t *ANS_RESTRICT acc,
                                const uint16_t *ANS_RESTRICT rin,
                                const uint16_t *ANS_RESTRICT rout,
                                long span) {
    for (long i = 0; i < span; i++) acc[i] += rin[i] - rout[i];
}

ANS_AVX2_CLONE
static void blur_acc_add_u16(int32_t *ANS_RESTRICT acc,
                             const uint16_t *ANS_RESTRICT row, long span) {
    for (long i = 0; i < span; i++) acc[i] += row[i];
}

ANS_AVX2_CLONE
static void blur_acc_set_scaled_u16(int32_t *ANS_RESTRICT acc,
                                    const uint16_t *ANS_RESTRICT row,
                                    long span, int32_t mul) {
    for (long i = 0; i < span; i++) acc[i] = mul * row[i];
}

ANS_AVX2_CLONE
static void blur_acc_add_scaled_u16(int32_t *ANS_RESTRICT acc,
                                    const uint16_t *ANS_RESTRICT row,
                                    long span, int32_t mul) {
    for (long i = 0; i < span; i++) acc[i] += mul * row[i];
}

/* Horizontal sliding-window sums for one row. dst[x] (per channel) is
 * the exact sum of row[clamp(x-radius .. x+radius)]. */
static void blur_hsum_row_c1(const unsigned char *ANS_RESTRICT row,
                             int32_t *ANS_RESTRICT dst,
                             long w, long radius) {
    long hi = radius < w - 1 ? radius : w - 1;
    int32_t run = (int32_t)(radius + 1) * row[0];
    for (long k = 1; k <= hi; k++) run += row[k];
    if (radius > w - 1) run += (int32_t)(radius - (w - 1)) * row[w - 1];
    if (w > 2 * radius + 1) {
        const unsigned char *pin = row + radius + 1;
        const unsigned char *pout = row;
        long x = 0;
        for (; x < radius; x++) {          /* out index clamped to 0 */
            dst[x] = run;
            run += pin[x] - row[0];
        }
        for (; x < w - radius - 1; x++) {  /* no clamping either side */
            dst[x] = run;
            run += pin[x] - pout[x - radius];
        }
        for (; x < w; x++) {               /* in index clamped to w-1 */
            dst[x] = run;
            run += row[w - 1] - pout[x - radius];
        }
    } else {
        for (long x = 0; x < w; x++) {
            long xo = x - radius, xi = x + radius + 1;
            if (xo < 0) xo = 0;
            if (xi >= w) xi = w - 1;
            dst[x] = run;
            run += row[xi] - row[xo];
        }
    }
}

static void blur_hsum_row_c3(const unsigned char *ANS_RESTRICT row,
                             int32_t *ANS_RESTRICT dst,
                             long w, long radius) {
    long hi = radius < w - 1 ? radius : w - 1;
    int32_t run0 = (int32_t)(radius + 1) * row[0];
    int32_t run1 = (int32_t)(radius + 1) * row[1];
    int32_t run2 = (int32_t)(radius + 1) * row[2];
    for (long k = 1; k <= hi; k++) {
        run0 += row[3 * k];
        run1 += row[3 * k + 1];
        run2 += row[3 * k + 2];
    }
    if (radius > w - 1) {
        int32_t extra = (int32_t)(radius - (w - 1));
        run0 += extra * row[3 * (w - 1)];
        run1 += extra * row[3 * (w - 1) + 1];
        run2 += extra * row[3 * (w - 1) + 2];
    }
    int32_t *d = dst;
    if (w > 2 * radius + 1) {
        const unsigned char *pin = row + 3 * (radius + 1);
        const unsigned char *pout = row;
        long x = 0;
        for (; x < radius; x++, pin += 3, d += 3) {
            d[0] = run0; d[1] = run1; d[2] = run2;
            run0 += pin[0] - row[0];
            run1 += pin[1] - row[1];
            run2 += pin[2] - row[2];
        }
        for (; x < w - radius - 1; x++, pin += 3, pout += 3, d += 3) {
            d[0] = run0; d[1] = run1; d[2] = run2;
            run0 += pin[0] - pout[0];
            run1 += pin[1] - pout[1];
            run2 += pin[2] - pout[2];
        }
        const unsigned char *plast = row + 3 * (w - 1);
        for (; x < w; x++, pout += 3, d += 3) {
            d[0] = run0; d[1] = run1; d[2] = run2;
            run0 += plast[0] - pout[0];
            run1 += plast[1] - pout[1];
            run2 += plast[2] - pout[2];
        }
    } else {
        for (long x = 0; x < w; x++, d += 3) {
            long xo = x - radius, xi = x + radius + 1;
            if (xo < 0) xo = 0;
            if (xi >= w) xi = w - 1;
            d[0] = run0; d[1] = run1; d[2] = run2;
            run0 += row[3 * xi] - row[3 * xo];
            run1 += row[3 * xi + 1] - row[3 * xo + 1];
            run2 += row[3 * xi + 2] - row[3 * xo + 2];
        }
    }
}

static void blur_hsum_row_generic(const unsigned char *ANS_RESTRICT row,
                                  int32_t *ANS_RESTRICT dst,
                                  long w, long c, long radius) {
    long hi = radius < w - 1 ? radius : w - 1;
    int32_t run[4] = {0, 0, 0, 0};
    for (long ch = 0; ch < c; ch++) run[ch] = (int32_t)(radius + 1) * row[ch];
    for (long k = 1; k <= hi; k++)
        for (long ch = 0; ch < c; ch++) run[ch] += row[k * c + ch];
    if (radius > w - 1) {
        int32_t extra = (int32_t)(radius - (w - 1));
        for (long ch = 0; ch < c; ch++)
            run[ch] += extra * row[(w - 1) * c + ch];
    }
    for (long x = 0; x < w; x++) {
        long xo = x - radius, xi = x + radius + 1;
        if (xo < 0) xo = 0;
        if (xi >= w) xi = w - 1;
        for (long ch = 0; ch < c; ch++) {
            dst[x * c + ch] = run[ch];
            run[ch] += row[xi * c + ch] - row[xo * c + ch];
        }
    }
}

static void blur_hsum_row(const unsigned char *row, int32_t *dst,
                          long w, long c, long radius) {
    if (c == 3) blur_hsum_row_c3(row, dst, w, radius);
    else if (c == 1) blur_hsum_row_c1(row, dst, w, radius);
    else blur_hsum_row_generic(row, dst, w, c, radius);
}

static void blur_hsum_row_c1_u16(const unsigned char *ANS_RESTRICT row,
                             uint16_t *ANS_RESTRICT dst,
                             long w, long radius) {
    long hi = radius < w - 1 ? radius : w - 1;
    int32_t run = (int32_t)(radius + 1) * row[0];
    for (long k = 1; k <= hi; k++) run += row[k];
    if (radius > w - 1) run += (int32_t)(radius - (w - 1)) * row[w - 1];
    if (w > 2 * radius + 1) {
        const unsigned char *pin = row + radius + 1;
        const unsigned char *pout = row;
        long x = 0;
        for (; x < radius; x++) {          /* out index clamped to 0 */
            dst[x] = (uint16_t)run;
            run += pin[x] - row[0];
        }
        for (; x < w - radius - 1; x++) {  /* no clamping either side */
            dst[x] = (uint16_t)run;
            run += pin[x] - pout[x - radius];
        }
        for (; x < w; x++) {               /* in index clamped to w-1 */
            dst[x] = (uint16_t)run;
            run += row[w - 1] - pout[x - radius];
        }
    } else {
        for (long x = 0; x < w; x++) {
            long xo = x - radius, xi = x + radius + 1;
            if (xo < 0) xo = 0;
            if (xi >= w) xi = w - 1;
            dst[x] = (uint16_t)run;
            run += row[xi] - row[xo];
        }
    }
}

static void blur_hsum_row_c3_u16(const unsigned char *ANS_RESTRICT row,
                             uint16_t *ANS_RESTRICT dst,
                             long w, long radius) {
    long hi = radius < w - 1 ? radius : w - 1;
    int32_t run0 = (int32_t)(radius + 1) * row[0];
    int32_t run1 = (int32_t)(radius + 1) * row[1];
    int32_t run2 = (int32_t)(radius + 1) * row[2];
    for (long k = 1; k <= hi; k++) {
        run0 += row[3 * k];
        run1 += row[3 * k + 1];
        run2 += row[3 * k + 2];
    }
    if (radius > w - 1) {
        int32_t extra = (int32_t)(radius - (w - 1));
        run0 += extra * row[3 * (w - 1)];
        run1 += extra * row[3 * (w - 1) + 1];
        run2 += extra * row[3 * (w - 1) + 2];
    }
    uint16_t *d = dst;
    if (w > 2 * radius + 1) {
        const unsigned char *pin = row + 3 * (radius + 1);
        const unsigned char *pout = row;
        long x = 0;
        for (; x < radius; x++, pin += 3, d += 3) {
            d[0] = (uint16_t)run0; d[1] = (uint16_t)run1; d[2] = (uint16_t)run2;
            run0 += pin[0] - row[0];
            run1 += pin[1] - row[1];
            run2 += pin[2] - row[2];
        }
        for (; x < w - radius - 1; x++, pin += 3, pout += 3, d += 3) {
            d[0] = (uint16_t)run0; d[1] = (uint16_t)run1; d[2] = (uint16_t)run2;
            run0 += pin[0] - pout[0];
            run1 += pin[1] - pout[1];
            run2 += pin[2] - pout[2];
        }
        const unsigned char *plast = row + 3 * (w - 1);
        for (; x < w; x++, pout += 3, d += 3) {
            d[0] = (uint16_t)run0; d[1] = (uint16_t)run1; d[2] = (uint16_t)run2;
            run0 += plast[0] - pout[0];
            run1 += plast[1] - pout[1];
            run2 += plast[2] - pout[2];
        }
    } else {
        for (long x = 0; x < w; x++, d += 3) {
            long xo = x - radius, xi = x + radius + 1;
            if (xo < 0) xo = 0;
            if (xi >= w) xi = w - 1;
            d[0] = (uint16_t)run0; d[1] = (uint16_t)run1; d[2] = (uint16_t)run2;
            run0 += row[3 * xi] - row[3 * xo];
            run1 += row[3 * xi + 1] - row[3 * xo + 1];
            run2 += row[3 * xi + 2] - row[3 * xo + 2];
        }
    }
}

static void blur_hsum_row_generic_u16(const unsigned char *ANS_RESTRICT row,
                                  uint16_t *ANS_RESTRICT dst,
                                  long w, long c, long radius) {
    long hi = radius < w - 1 ? radius : w - 1;
    int32_t run[4] = {0, 0, 0, 0};
    for (long ch = 0; ch < c; ch++) run[ch] = (int32_t)(radius + 1) * row[ch];
    for (long k = 1; k <= hi; k++)
        for (long ch = 0; ch < c; ch++) run[ch] += row[k * c + ch];
    if (radius > w - 1) {
        int32_t extra = (int32_t)(radius - (w - 1));
        for (long ch = 0; ch < c; ch++)
            run[ch] += extra * row[(w - 1) * c + ch];
    }
    for (long x = 0; x < w; x++) {
        long xo = x - radius, xi = x + radius + 1;
        if (xo < 0) xo = 0;
        if (xi >= w) xi = w - 1;
        for (long ch = 0; ch < c; ch++) {
            dst[x * c + ch] = (uint16_t)run[ch];
            run[ch] += row[xi * c + ch] - row[xo * c + ch];
        }
    }
}

/* Direct-tap horizontal sums for small radii. Written over the
 * element index i (shifting by c keeps the channel aligned), so the
 * interior loop is a widening byte-load/add/store stream that
 * auto-vectorises (AVX2 clone where available) instead of the
 * serial sliding-window recurrence. Border pixels (at most
 * 2*radius of them) use clamped taps. */
ANS_AVX2_CLONE
static void blur_hsum_row_direct_u16(const unsigned char *ANS_RESTRICT row,
                                     uint16_t *ANS_RESTRICT dst,
                                     long w, long c, long radius) {
    long head = radius < w ? radius : w;
    long tail = w - radius;
    if (tail < head) tail = head;
    for (long x = 0; x < head; x++) {
        for (long ch = 0; ch < c; ch++) {
            int32_t sum = 0;
            for (long k = -radius; k <= radius; k++) {
                long xx = x + k;
                if (xx < 0) xx = 0;
                if (xx >= w) xx = w - 1;
                sum += row[xx * c + ch];
            }
            dst[x * c + ch] = (uint16_t)sum;
        }
    }
    for (long x = tail; x < w; x++) {
        for (long ch = 0; ch < c; ch++) {
            int32_t sum = 0;
            for (long k = -radius; k <= radius; k++) {
                long xx = x + k;
                if (xx < 0) xx = 0;
                if (xx >= w) xx = w - 1;
                sum += row[xx * c + ch];
            }
            dst[x * c + ch] = (uint16_t)sum;
        }
    }
    if (w <= 2 * radius) return;
    long lo = radius * c;
    long hi = w * c - radius * c;
    switch (radius) {
    case 1:
        for (long i = lo; i < hi; i++)
            dst[i] = (uint16_t)(row[i - c] + row[i] + row[i + c]);
        break;
    case 2:
        for (long i = lo; i < hi; i++)
            dst[i] = (uint16_t)(row[i - 2 * c] + row[i - c] + row[i]
                                + row[i + c] + row[i + 2 * c]);
        break;
    case 3:
        for (long i = lo; i < hi; i++)
            dst[i] = (uint16_t)(row[i - 3 * c] + row[i - 2 * c]
                                + row[i - c] + row[i] + row[i + c]
                                + row[i + 2 * c] + row[i + 3 * c]);
        break;
    default: /* radius == 4 */
        for (long i = lo; i < hi; i++)
            dst[i] = (uint16_t)(row[i - 4 * c] + row[i - 3 * c]
                                + row[i - 2 * c] + row[i - c] + row[i]
                                + row[i + c] + row[i + 2 * c]
                                + row[i + 3 * c] + row[i + 4 * c]);
        break;
    }
}

static void blur_hsum_row_u16(const unsigned char *row, uint16_t *dst,
                              long w, long c, long radius) {
    if (radius <= 4) blur_hsum_row_direct_u16(row, dst, w, c, radius);
    else if (c == 3) blur_hsum_row_c3_u16(row, dst, w, radius);
    else if (c == 1) blur_hsum_row_c1_u16(row, dst, w, radius);
    else blur_hsum_row_generic_u16(row, dst, w, c, radius);
}

/* acc = sum of horizontal-sum rows clamp(y0-radius .. y0+radius).
 * `rows` points at source row `src0`; each row is `stride` elements,
 * and the span starts `xoff` elements into the row. Edge rows get a
 * multiplicity instead of repeated adds. */
static void blur_vertical_init(int32_t *acc, const int32_t *rows,
                               long stride, long src0, long xoff,
                               long y0, long h, long radius, long span) {
    long first = y0 - radius;
    if (first < 0) first = 0;
    long last = y0 + radius;
    if (last > h - 1) last = h - 1;
    long lo = radius - y0;
    if (lo < 0) lo = 0;
    long hi = y0 + radius - (h - 1);
    if (hi < 0) hi = 0;
    const int32_t *rowp = rows + (size_t)(first - src0) * stride + xoff;
    if (first == last) {
        blur_acc_set_scaled(acc, rowp, span, (int32_t)(lo + hi + 1));
        return;
    }
    if (lo == 0) memcpy(acc, rowp, (size_t)span * sizeof(int32_t));
    else blur_acc_set_scaled(acc, rowp, span, (int32_t)(lo + 1));
    for (long y = first + 1; y < last; y++)
        blur_acc_add(acc, rows + (size_t)(y - src0) * stride + xoff, span);
    rowp = rows + (size_t)(last - src0) * stride + xoff;
    if (hi == 0) blur_acc_add(acc, rowp, span);
    else blur_acc_add_scaled(acc, rowp, span, (int32_t)(hi + 1));
}

static void blur_vertical_init_u16(int32_t *acc, const uint16_t *rows,
                               long stride, long src0, long xoff,
                               long y0, long h, long radius, long span) {
    long first = y0 - radius;
    if (first < 0) first = 0;
    long last = y0 + radius;
    if (last > h - 1) last = h - 1;
    long lo = radius - y0;
    if (lo < 0) lo = 0;
    long hi = y0 + radius - (h - 1);
    if (hi < 0) hi = 0;
    const uint16_t *rowp = rows + (size_t)(first - src0) * stride + xoff;
    if (first == last) {
        blur_acc_set_scaled_u16(acc, rowp, span, (int32_t)(lo + hi + 1));
        return;
    }
    blur_acc_set_scaled_u16(acc, rowp, span, (int32_t)(lo + 1));
    for (long y = first + 1; y < last; y++)
        blur_acc_add_u16(acc, rows + (size_t)(y - src0) * stride + xoff, span);
    rowp = rows + (size_t)(last - src0) * stride + xoff;
    if (hi == 0) blur_acc_add_u16(acc, rowp, span);
    else blur_acc_add_scaled_u16(acc, rowp, span, (int32_t)(hi + 1));
}

struct blur_params {
    const unsigned char *src;
    unsigned char *dst;
    long h, w, c, radius;
    int use_f32;
    float scale_f32;
    double scale_f64;
};

static void blur_convert(const struct blur_params *p, const int32_t *acc,
                         unsigned char *out, long span) {
    if (p->use_f32) blur_convert_f32(acc, out, span, p->scale_f32);
    else blur_convert_f64(acc, out, span, p->scale_f64);
}

/* Fused row-band blur (radius <= ANSPECTRA_BLUR_BAND_MAX_RADIUS).
 * Returns 0 on success, -1 on allocation failure. */
static int blur_banded(const struct blur_params *p) {
    long span = p->w * p->c;
    long row_bytes = span * (long)sizeof(uint16_t);
    long band = ANSPECTRA_BLUR_BAND_BYTES / (row_bytes > 0 ? row_bytes : 1);
    if (band < 4) band = 4;
    if (band > 256) band = 256;
    if (band > p->h) band = p->h;
    long nbands = (p->h + band - 1) / band;
    long bufrows = band + 2 * p->radius;
    if (bufrows > p->h) bufrows = p->h;
    int failed = 0;
#pragma omp parallel
    {
        uint16_t *hband = malloc((size_t)bufrows * (size_t)span
                                 * sizeof(uint16_t));
        int32_t *acc = malloc((size_t)span * sizeof(int32_t));
        if (!hband || !acc) {
#pragma omp critical
            failed = 1;
        }
        /* Every thread must reach the worksharing loop, even on
         * allocation failure, so the skip is inside the loop body. */
#pragma omp for schedule(static)
        for (long b = 0; b < nbands; b++) {
            if (!hband || !acc) continue;
            long y0 = b * band;
            long y1 = y0 + band;
            if (y1 > p->h) y1 = p->h;
            long src0 = y0 - p->radius;
            if (src0 < 0) src0 = 0;
            long src1 = y1 + p->radius;
            if (src1 > p->h) src1 = p->h;
            for (long y = src0; y < src1; y++)
                blur_hsum_row_u16(p->src + (size_t)y * span,
                              hband + (size_t)(y - src0) * span,
                              p->w, p->c, p->radius);
            /* Column blocks keep the accumulator L1-resident while
             * streaming the band's horizontal sums. */
            long block = 768 / p->c;
            if (block < 1) block = 1;
            for (long bx = 0; bx < p->w; bx += block) {
                long bw = block;
                if (bx + bw > p->w) bw = p->w - bx;
                long bspan = bw * p->c;
                blur_vertical_init_u16(acc, hband, span, src0, bx * p->c,
                                   y0, p->h, p->radius, bspan);
                for (long y = y0; y < y1; y++) {
                    blur_convert(p, acc,
                                 p->dst + (size_t)y * span + bx * p->c,
                                 bspan);
                    if (y + 1 < y1) {
                        long yin = y + p->radius + 1;
                        if (yin > p->h - 1) yin = p->h - 1;
                        long yout = y - p->radius;
                        if (yout < 0) yout = 0;
                        blur_acc_addsub_u16(
                            acc,
                            hband + (size_t)(yin - src0) * span + bx * p->c,
                            hband + (size_t)(yout - src0) * span + bx * p->c,
                            bspan);
                    }
                }
            }
        }
        free(hband);
        free(acc);
    }
    return failed ? -1 : 0;
}

/* Large-radius blur: full horizontal-sum intermediate, then column
 * strips (one per thread) sliding vertically. Returns 0 / -1. */
static int blur_large_radius(const struct blur_params *p) {
    long span = p->w * p->c;
    int32_t *hsum = malloc((size_t)p->h * (size_t)span * sizeof(int32_t));
    if (!hsum) return -1;
#pragma omp parallel for schedule(static)
    for (long y = 0; y < p->h; y++)
        blur_hsum_row(p->src + (size_t)y * span,
                      hsum + (size_t)y * span, p->w, p->c, p->radius);
    int failed = 0;
#pragma omp parallel
    {
        long nth = 1, tid = 0;
#ifdef _OPENMP
        nth = omp_get_num_threads();
        tid = omp_get_thread_num();
#endif
        long x0 = p->w * tid / nth, x1 = p->w * (tid + 1) / nth;
        long strip = (x1 - x0) * p->c;
        int32_t *acc = malloc((size_t)(strip > 0 ? strip : 1)
                              * sizeof(int32_t));
        if (!acc) {
#pragma omp critical
            failed = 1;
        } else if (strip > 0) {
            blur_vertical_init(acc, hsum, span, 0, x0 * p->c,
                               0, p->h, p->radius, strip);
            for (long y = 0; y < p->h; y++) {
                blur_convert(p, acc,
                             p->dst + (size_t)y * span + x0 * p->c, strip);
                if (y + 1 < p->h) {
                    long yin = y + p->radius + 1;
                    if (yin > p->h - 1) yin = p->h - 1;
                    long yout = y - p->radius;
                    if (yout < 0) yout = 0;
                    blur_acc_addsub(acc,
                                    hsum + (size_t)yin * span + x0 * p->c,
                                    hsum + (size_t)yout * span + x0 * p->c,
                                    strip);
                }
            }
        }
        free(acc);
    }
    free(hsum);
    return failed ? -1 : 0;
}

/* box_blur(data, h, w, c, radius) -> bytes h*w*c */
static PyObject *native_box_blur(PyObject *self, PyObject *args) {
    PyObject *obj;
    long h, w, c, radius;
    (void)self;
    if (!PyArg_ParseTuple(args, "Ollll", &obj, &h, &w, &c, &radius)) return NULL;
    if (h <= 0 || w <= 0 || c <= 0 || c > 4 || radius < 1 || radius > 1024) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions");
        return NULL;
    }
    Py_buffer view;
    Py_ssize_t expected;
    if (checked_size(h, w, c, &expected) < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions");
        return NULL;
    }
    if (get_buffer(obj, &view, expected) < 0) return NULL;
    PyObject *out = PyByteArray_FromStringAndSize(NULL, expected);
    if (!out) {
        PyBuffer_Release(&view);
        return PyErr_NoMemory();
    }
    long size = radius * 2 + 1;
    long denom = size * size;
    struct blur_params p;
    p.src = view.buf;
    p.dst = (unsigned char *)PyByteArray_AS_STRING(out);
    p.h = h; p.w = w; p.c = c; p.radius = radius;
    p.use_f32 = denom <= 1089;
    p.scale_f32 = (float)(1.0 / (double)denom);
    p.scale_f64 = 1.0 / (double)denom;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = radius <= ANSPECTRA_BLUR_BAND_MAX_RADIUS
             ? blur_banded(&p)
             : blur_large_radius(&p);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&view);
    if (rc != 0) {
        Py_DECREF(out);
        return PyErr_NoMemory();
    }
    return out;
}

static PyMethodDef methods[] = {
    {"scan", native_scan, METH_VARARGS, "Dirty-block scan (see _native.c)."},
    {"tile_scores", native_tile_scores, METH_VARARGS, "Per-tile mean abs change."},
    {"robust_scan", native_robust_scan, METH_VARARGS, "Noise-robust block surprise statistics."},
    {"sobel", native_sobel, METH_VARARGS, "Grayscale Sobel edge magnitude."},
    {"box_blur", native_box_blur, METH_VARARGS, "Separable box blur."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native",
    "Optional native acceleration for Anspectra.", -1, methods
};

PyMODINIT_FUNC PyInit__native(void) { return PyModule_Create(&module); }
