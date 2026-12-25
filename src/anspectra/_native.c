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
    Py_buffer cur, ref;
    Py_ssize_t expected = (Py_ssize_t)h * w * c;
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
    PyObject *dirty_bytes = PyBytes_FromStringAndSize(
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
    Py_ssize_t expected = (Py_ssize_t)h * w * c;
    if (get_buffer(cur_obj, &cur, expected) < 0) return NULL;
    if (get_buffer(ref_obj, &ref, expected) < 0) {
        PyBuffer_Release(&cur);
        return NULL;
    }
    long by = (h + tile - 1) / tile;
    long bx = (w + tile - 1) / tile;
    double *totals = calloc((size_t)by * bx, sizeof(double));
    if (!totals) {
        PyBuffer_Release(&cur); PyBuffer_Release(&ref);
        return PyErr_NoMemory();
    }
    const unsigned char *a = cur.buf, *b = ref.buf;
    for (long y = 0; y < h; y++) {
        if (memcmp(a + (size_t)y * w * c, b + (size_t)y * w * c,
                   (size_t)w * c) == 0)
            continue;
        double *row = totals + (y / tile) * bx;
        for (long x = 0; x < w; x++) {
            const unsigned char *pa = a + ((size_t)y * w + x) * c;
            const unsigned char *pb = b + ((size_t)y * w + x) * c;
            long sum = 0;
            for (long ch = 0; ch < c; ch++) {
                int d = (int)pa[ch] - (int)pb[ch];
                sum += d < 0 ? -d : d;
            }
            row[x / tile] += (double)sum;
        }
    }
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)by * bx * 4);
    if (out) {
        float *scores = (float *)PyBytes_AS_STRING(out);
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
    if (get_buffer(obj, &view, (Py_ssize_t)h * w * c) < 0) return NULL;
    const unsigned char *a = view.buf;
    unsigned char *gray = malloc((size_t)h * w);
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)h * w);
    if (!gray || !out) {
        free(gray); Py_XDECREF(out); PyBuffer_Release(&view);
        return PyErr_NoMemory();
    }
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < h * w; i++) gray[i] = (unsigned char)gray_at(a + (size_t)i * c, c);
    unsigned char *dst = (unsigned char *)PyBytes_AS_STRING(out);
#pragma omp parallel for schedule(static)
    for (long y = 0; y < h; y++) {
        long ym = y > 0 ? y - 1 : 0, yp = y < h - 1 ? y + 1 : h - 1;
        for (long x = 0; x < w; x++) {
            long xm = x > 0 ? x - 1 : 0, xp = x < w - 1 ? x + 1 : w - 1;
            int gx = (gray[ym * w + xp] + 2 * gray[y * w + xp] + gray[yp * w + xp])
                   - (gray[ym * w + xm] + 2 * gray[y * w + xm] + gray[yp * w + xm]);
            int gy = (gray[yp * w + xm] + 2 * gray[yp * w + x] + gray[yp * w + xp])
                   - (gray[ym * w + xm] + 2 * gray[ym * w + x] + gray[ym * w + xp]);
            double mag = sqrt((double)gx * gx + (double)gy * gy);
            dst[y * w + x] = (unsigned char)(mag > 255.0 ? 255 : (int)mag);
        }
    }
    free(gray);
    PyBuffer_Release(&view);
    return out;
}

/* box_blur(data, h, w, c, radius) -> bytes h*w*c
 * Separable box blur, edge replication, round-half-even of the exact
 * rational mean (integer sliding sums, cache-friendly row order). */
static PyObject *native_box_blur(PyObject *self, PyObject *args) {
    PyObject *obj;
    long h, w, c, radius;
    (void)self;
    if (!PyArg_ParseTuple(args, "Ollll", &obj, &h, &w, &c, &radius)) return NULL;
    if (h <= 0 || w <= 0 || c <= 0 || c > 4 || radius < 1) {
        PyErr_SetString(PyExc_ValueError, "invalid dimensions");
        return NULL;
    }
    Py_buffer view;
    Py_ssize_t expected = (Py_ssize_t)h * w * c;
    if (get_buffer(obj, &view, expected) < 0) return NULL;
    const unsigned char *a = view.buf;
    long size = radius * 2 + 1;
    int32_t *hsum = malloc((size_t)h * w * c * sizeof(int32_t));
    PyObject *out = PyBytes_FromStringAndSize(NULL, expected);
    if (!hsum || !out) {
        free(hsum); Py_XDECREF(out); PyBuffer_Release(&view);
        return PyErr_NoMemory();
    }
#pragma omp parallel for schedule(static)
    for (long y = 0; y < h; y++) {
        const unsigned char *row = a + (size_t)y * w * c;
        int32_t *dst = hsum + (size_t)y * w * c;
        long long run[4] = {0, 0, 0, 0};
        for (long k = -radius; k <= radius; k++) {
            long x = k < 0 ? 0 : (k >= w ? w - 1 : k);
            for (long ch = 0; ch < c; ch++) run[ch] += row[x * c + ch];
        }
        for (long x = 0; x < w; x++) {
            long xo = x - radius, xi = x + radius + 1;
            if (xo < 0) xo = 0;
            if (xi >= w) xi = w - 1;
            for (long ch = 0; ch < c; ch++) {
                dst[x * c + ch] = (int32_t)run[ch];
                run[ch] += row[xi * c + ch] - row[xo * c + ch];
            }
        }
    }
    unsigned char *dst = (unsigned char *)PyBytes_AS_STRING(out);
    double denom = (double)size * (double)size;
#pragma omp parallel
    {
        long nth = 1, tid = 0;
#ifdef _OPENMP
        nth = omp_get_num_threads();
        tid = omp_get_thread_num();
#endif
        long x0 = w * tid / nth, x1 = w * (tid + 1) / nth;
        long span = (x1 - x0) * c;
        int64_t *lacc = calloc((size_t)(span > 0 ? span : 1), sizeof(int64_t));
        if (lacc && span > 0) {
            for (long k = -radius; k <= radius; k++) {
                long y = k < 0 ? 0 : (k >= h ? h - 1 : k);
                const int32_t *row = hsum + ((size_t)y * w + x0) * c;
                for (long i = 0; i < span; i++) lacc[i] += row[i];
            }
            for (long y = 0; y < h; y++) {
                unsigned char *orow = dst + ((size_t)y * w + x0) * c;
                for (long i = 0; i < span; i++) {
                    double v = rint((double)lacc[i] / denom);
                    orow[i] = (unsigned char)(v < 0 ? 0 : v > 255 ? 255 : (int)v);
                }
                long yo = y - radius, yi = y + radius + 1;
                if (yo < 0) yo = 0;
                if (yi >= h) yi = h - 1;
                const int32_t *rout = hsum + ((size_t)yo * w + x0) * c;
                const int32_t *rin = hsum + ((size_t)yi * w + x0) * c;
                for (long i = 0; i < span; i++) lacc[i] += rin[i] - rout[i];
            }
        }
        free(lacc);
    }
    free(hsum);
    PyBuffer_Release(&view);
    return out;
}

static PyMethodDef methods[] = {
    {"scan", native_scan, METH_VARARGS, "Dirty-block scan (see _native.c)."},
    {"tile_scores", native_tile_scores, METH_VARARGS, "Per-tile mean abs change."},
    {"sobel", native_sobel, METH_VARARGS, "Grayscale Sobel edge magnitude."},
    {"box_blur", native_box_blur, METH_VARARGS, "Separable box blur."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native",
    "Optional native acceleration for Anspectra.", -1, methods
};

PyMODINIT_FUNC PyInit__native(void) { return PyModule_Create(&module); }
