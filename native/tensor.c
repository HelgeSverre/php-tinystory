/* General float32 tensor kernels only. The model and training live in PHP. */
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include <math.h>
#include <string.h>
#include "tensor.h"

int ts_abi_version(void) { return 1; }

void ts_gemm(const float *a, const float *b, float *out, int batches,
    int m, int n, int k, int ta, int tb, int stride_a, int stride_b,
    float alpha, float beta)
{
    for (int batch = 0; batch < batches; ++batch) {
        cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans,
            tb ? CblasTrans : CblasNoTrans, m, n, k, alpha,
            a + batch * stride_a, ta ? m : k,
            b + batch * stride_b, tb ? k : n,
            beta, out + batch * m * n, n);
    }
}

void ts_axpy(float *out, const float *x, int n, float alpha)
{
    cblas_saxpy(n, alpha, x, 1, out, 1);
}

void ts_scale(float *out, int n, float factor)
{
    cblas_sscal(n, factor, out, 1);
}

void ts_bias(float *out, const float *bias, int rows, int cols)
{
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) out[r * cols + c] += bias[c];
}

void ts_sum_rows(const float *x, float *out, int rows, int cols)
{
    /* Accumulate: a parameter can receive gradients from several graph edges. */
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) out[c] += x[r * cols + c];
}

void ts_gather(const float *table, const int *ids, float *out, int count, int width)
{
    for (int i = 0; i < count; ++i)
        memcpy(out + i * width, table + ids[i] * width, (size_t)width * sizeof(float));
}

void ts_scatter(const float *x, const int *ids, float *table, int count, int width)
{
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < width; ++j) table[ids[i] * width + j] += x[i * width + j];
}

void ts_norm(const float *x, const float *gain, const float *bias, float *out,
    float *mean, float *rstd, int rows, int width, float epsilon)
{
    for (int r = 0; r < rows; ++r) {
        const float *row = x + r * width;
        double mu = 0, variance = 0;
        for (int c = 0; c < width; ++c) mu += row[c];
        mu /= width;
        for (int c = 0; c < width; ++c) {
            double delta = row[c] - mu;
            variance += delta * delta;
        }
        mean[r] = (float)mu;
        rstd[r] = 1.0f / sqrtf((float)(variance / width) + epsilon);
        for (int c = 0; c < width; ++c)
            out[r * width + c] = (row[c] - mean[r]) * rstd[r] * gain[c] + bias[c];
    }
}

void ts_norm_backward(const float *dy, const float *x, const float *gain,
    const float *mean, const float *rstd, float *dx, float *dgain, float *dbias,
    int rows, int width)
{
    for (int r = 0; r < rows; ++r) {
        double sum = 0, sum_normalized = 0;
        for (int c = 0; c < width; ++c) {
            int i = r * width + c;
            float normalized = (x[i] - mean[r]) * rstd[r];
            float d = dy[i] * gain[c];
            sum += d;
            sum_normalized += d * normalized;
            dgain[c] += dy[i] * normalized;
            dbias[c] += dy[i];
        }
        for (int c = 0; c < width; ++c) {
            int i = r * width + c;
            float normalized = (x[i] - mean[r]) * rstd[r];
            dx[i] = (float)(rstd[r] * (dy[i] * gain[c] - sum / width
                - normalized * sum_normalized / width));
        }
    }
}

static void gelu_tanh(const float *x, float *out, int n)
{
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        out[i] = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    }
#ifdef __APPLE__
    /* vForce supports in-place vectors; reuse the caller's output buffer. */
    vvtanhf(out, out, &n);
#else
    for (int i = 0; i < n; ++i) out[i] = tanhf(out[i]);
#endif
}

void ts_gelu(const float *x, float *out, int n)
{
    gelu_tanh(x, out, n);
    for (int i = 0; i < n; ++i)
        out[i] = 0.5f * x[i] * (1.0f + out[i]);
}

void ts_gelu_backward(const float *dy, const float *x, float *dx, int n)
{
    gelu_tanh(x, dx, n);
    for (int i = 0; i < n; ++i) {
        float v = x[i];
        float t = dx[i];
        dx[i] = dy[i] * (0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t)
            * 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * v * v));
    }
}

void ts_softmax(const float *x, float *out, int rows, int cols, int causal_length)
{
    for (int r = 0; r < rows; ++r) {
        int limit = causal_length ? r % causal_length + 1 : cols;
        float max_value = -INFINITY;
        for (int c = 0; c < limit; ++c) max_value = fmaxf(max_value, x[r * cols + c]);
        double sum = 0;
        for (int c = 0; c < limit; ++c) {
            out[r * cols + c] = expf(x[r * cols + c] - max_value);
            sum += out[r * cols + c];
        }
        for (int c = 0; c < limit; ++c) out[r * cols + c] /= (float)sum;
        for (int c = limit; c < cols; ++c) out[r * cols + c] = 0;
    }
}

void ts_softmax_backward(const float *dy, const float *p, float *dx, int rows, int cols)
{
    for (int r = 0; r < rows; ++r) {
        double dot = 0;
        for (int c = 0; c < cols; ++c) dot += dy[r * cols + c] * p[r * cols + c];
        for (int c = 0; c < cols; ++c) {
            int i = r * cols + c;
            dx[i] = p[i] * (dy[i] - (float)dot);
        }
    }
}

double ts_cross_entropy(const float *logits, const int *targets, float *gradient, int rows, int cols)
{
    double loss = 0;
    for (int r = 0; r < rows; ++r) {
        float maximum = -INFINITY;
        for (int c = 0; c < cols; ++c) maximum = fmaxf(maximum, logits[r * cols + c]);
        double sum = 0;
        for (int c = 0; c < cols; ++c) {
            gradient[r * cols + c] = expf(logits[r * cols + c] - maximum);
            sum += gradient[r * cols + c];
        }
        loss += log(sum) + maximum - logits[r * cols + targets[r]];
        for (int c = 0; c < cols; ++c)
            gradient[r * cols + c] = (float)((gradient[r * cols + c] / sum
                - (c == targets[r] ? 1.0 : 0.0)) / rows);
    }
    return loss / rows;
}

/* [B,T,H,D] <-> [B,H,T,D]. A layout primitive, not an attention layer. */
void ts_heads(const float *x, float *out, int batch, int length, int heads, int width, int reverse)
{
    for (int b = 0; b < batch; ++b)
        for (int t = 0; t < length; ++t)
            for (int h = 0; h < heads; ++h) {
                int flat = ((b * length + t) * heads + h) * width;
                int split = ((b * heads + h) * length + t) * width;
                memcpy(out + (reverse ? flat : split), x + (reverse ? split : flat),
                    (size_t)width * sizeof(float));
            }
}

void ts_adam(float *p, const float *g, float *m, float *v, int n, float lr,
    float beta1, float beta2, float correction1, float correction2,
    float epsilon, float decay, float gradient_scale)
{
    for (int i = 0; i < n; ++i) {
        float grad = g[i] * gradient_scale;
        m[i] = beta1 * m[i] + (1 - beta1) * grad;
        v[i] = beta2 * v[i] + (1 - beta2) * grad * grad;
        p[i] -= lr * ((m[i] / correction1) / (sqrtf(v[i] / correction2) + epsilon) + decay * p[i]);
    }
}

double ts_squared_norm(const float *x, int n)
{
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += (double)x[i] * x[i];
    return sum;
}
