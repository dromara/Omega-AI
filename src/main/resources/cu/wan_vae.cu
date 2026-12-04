extern "C"
__global__ void wan_patchify_2x2(const float *x, float *y, int N, int C,
        int T, int H, int W) {
    int OH = H / 2;
    int OW = W / 2;
    long size = (long)N * C * 4 * T * OH * OW;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        long p = pos;
        int ow = p % OW; p /= OW;
        int oh = p % OH; p /= OH;
        int t = p % T; p /= T;
        int oc = p % (C * 4); p /= (C * 4);
        int n = (int)p;
        int c = oc / 4;
        int sub = oc % 4;
        int q = sub % 2;
        int r = sub / 2;
        long xi = ((((long)n * C + c) * T + t) * H + oh * 2 + q) * W
                + ow * 2 + r;
        y[pos] = x[xi];
    }
}

extern "C"
__global__ void wan_unpatchify_2x2(const float *x, float *y, int N, int C,
        int T, int H, int W) {
    int OH = H * 2;
    int OW = W * 2;
    long size = (long)N * C * T * OH * OW;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        long p = pos;
        int ow = p % OW; p /= OW;
        int oh = p % OH; p /= OH;
        int t = p % T; p /= T;
        int c = p % C; p /= C;
        int n = (int)p;
        int q = oh & 1;
        int r = ow & 1;
        int ic = c * 4 + r * 2 + q;
        long xi = ((((long)n * (C * 4) + ic) * T + t) * H + oh / 2) * W
                + ow / 2;
        y[pos] = x[xi];
    }
}

extern "C"
__global__ void wan_rms_norm_ncthw(const float *x, const float *gamma,
        float *y, int C, int T, int H, int W) {
    int vector = blockIdx.x;
    int hw = H * W;
    int thw = T * hw;
    int n = vector / thw;
    int rem = vector % thw;
    int t = rem / hw;
    int s = rem % hw;
    extern __shared__ float cache[];
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        long idx = ((long)n * C + c) * thw + t * hw + s;
        float v = x[idx];
        sum += v * v;
    }
    cache[threadIdx.x] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) cache[threadIdx.x] += cache[threadIdx.x + step];
        __syncthreads();
    }
    float scale = sqrtf((float)C) / fmaxf(sqrtf(cache[0]), 1.0e-12f);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        long idx = ((long)n * C + c) * thw + t * hw + s;
        y[idx] = x[idx] * scale * gamma[c];
    }
}

extern "C"
__global__ void wan_ncthw_to_btchw(const float *x, float *y, int N, int C,
        int T, int H, int W) {
    long size = (long)N * C * T * H * W;
    int hw = H * W;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        long p = pos;
        int s = p % hw; p /= hw;
        int t = p % T; p /= T;
        int c = p % C; p /= C;
        int n = (int)p;
        long yi = (((long)(n * T + t) * C + c) * hw) + s;
        y[yi] = x[pos];
    }
}

extern "C"
__global__ void wan_btchw_to_ncthw(const float *x, float *y, int N, int C,
        int T, int H, int W) {
    long size = (long)N * C * T * H * W;
    int hw = H * W;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        long p = pos;
        int s = p % hw; p /= hw;
        int c = p % C; p /= C;
        int bt = (int)p;
        int n = bt / T;
        int t = bt % T;
        long yi = (((long)n * C + c) * T + t) * hw + s;
        y[yi] = x[pos];
    }
}

extern "C"
__global__ void wan_qkv_to_btsc(const float *qkv, float *q, float *k,
        float *v, int BT, int C, int H, int W) {
    int S = H * W;
    long size = (long)BT * S * C;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        int c = pos % C;
        long p = pos / C;
        int s = p % S;
        int bt = p / S;
        long base = ((long)bt * (3 * C) + c) * S + s;
        q[pos] = qkv[base];
        k[pos] = qkv[base + (long)C * S];
        v[pos] = qkv[base + (long)2 * C * S];
    }
}

extern "C"
__global__ void wan_btsc_to_btchw(const float *x, float *y, int BT, int C,
        int H, int W) {
    int S = H * W;
    long size = (long)BT * S * C;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        int c = pos % C;
        long p = pos / C;
        int s = p % S;
        int bt = p / S;
        long yi = ((long)bt * C + c) * S + s;
        y[yi] = x[pos];
    }
}

extern "C"
__global__ void wan_spatial_nearest_2x(const float *x, float *y, int N,
        int C, int H, int W) {
    int OH = H * 2;
    int OW = W * 2;
    long size = (long)N * C * OH * OW;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        long p = pos;
        int ow = p % OW; p /= OW;
        int oh = p % OH; p /= OH;
        int c = p % C; p /= C;
        int n = (int)p;
        y[pos] = x[((long)n * C + c) * H * W + (oh / 2) * W + ow / 2];
    }
}

extern "C"
__global__ void wan_zero_first_frame(const float *x, float *y, int N, int C,
        int T, int H, int W) {
    int hw = H * W;
    long size = (long)N * C * T * hw;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        int t = (pos / hw) % T;
        y[pos] = t == 0 ? 0.0f : x[pos];
    }
}

extern "C"
__global__ void wan_time_downsample_special(const float *x, const float *conv,
        float *y, int N, int C, int T, int H, int W) {
    int OT = (T + 1) / 2;
    int CT = OT - 1;
    int hw = H * W;
    long size = (long)N * C * OT * hw;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        long p = pos;
        int s = p % hw; p /= hw;
        int t = p % OT; p /= OT;
        int c = p % C; p /= C;
        int n = (int)p;
        if (t == 0) {
            y[pos] = x[((long)n * C + c) * T * hw + s];
        } else {
            y[pos] = conv[((long)n * C + c) * CT * hw + (t - 1) * hw + s];
        }
    }
}

extern "C"
__global__ void wan_time_upsample_special(const float *x, const float *conv,
        float *y, int N, int C, int T, int H, int W) {
    int OT = 2 * T - 1;
    int hw = H * W;
    long size = (long)N * C * OT * hw;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        long p = pos;
        int s = p % hw; p /= hw;
        int ot = p % OT; p /= OT;
        int c = p % C; p /= C;
        int n = (int)p;
        if (ot == 0) {
            y[pos] = x[((long)n * C + c) * T * hw + s];
        } else {
            int rel = ot - 1;
            int t = rel / 2 + 1;
            int group = rel & 1;
            int cc = group * C + c;
            y[pos] = conv[((long)n * (2 * C) + cc) * T * hw + t * hw + s];
        }
    }
}

extern "C"
__global__ void wan_avg_down_3d(const float *x, float *y, int N, int IC,
        int OC, int T, int H, int W, int FT, int FS) {
    int padT = (FT - T % FT) % FT;
    int OT = (T + padT) / FT;
    int OH = H / FS;
    int OW = W / FS;
    int factor = FT * FS * FS;
    int groupSize = IC * factor / OC;
    long size = (long)N * OC * OT * OH * OW;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        long p = pos;
        int ow = p % OW; p /= OW;
        int oh = p % OH; p /= OH;
        int ot = p % OT; p /= OT;
        int oc = p % OC; p /= OC;
        int n = (int)p;
        float sum = 0.0f;
        for (int g = 0; g < groupSize; ++g) {
            int flat = oc * groupSize + g;
            int dw = flat % FS; flat /= FS;
            int dh = flat % FS; flat /= FS;
            int dt = flat % FT; flat /= FT;
            int ic = flat;
            int paddedT = ot * FT + dt;
            int it = paddedT - padT;
            if (it >= 0 && it < T) {
                long xi = ((((long)n * IC + ic) * T + it) * H + oh * FS + dh)
                        * W + ow * FS + dw;
                sum += x[xi];
            }
        }
        y[pos] = sum / groupSize;
    }
}

extern "C"
__global__ void wan_dup_up_3d(const float *x, float *y, int N, int IC,
        int OC, int T, int H, int W, int FT, int FS) {
    int factor = FT * FS * FS;
    int repeats = OC * factor / IC;
    int OT = T * FT - (FT - 1);
    int OH = H * FS;
    int OW = W * FS;
    long size = (long)N * OC * OT * OH * OW;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        long p = pos;
        int ow = p % OW; p /= OW;
        int oh = p % OH; p /= OH;
        int ot = p % OT; p /= OT;
        int oc = p % OC; p /= OC;
        int n = (int)p;
        int untrimmedT = ot + (FT - 1);
        int it = untrimmedT / FT;
        int dt = untrimmedT % FT;
        int dh = oh % FS;
        int dw = ow % FS;
        int flat = ((oc * FT + dt) * FS + dh) * FS + dw;
        int ic = flat / repeats;
        long xi = ((((long)n * IC + ic) * T + it) * H + oh / FS) * W
                + ow / FS;
        y[pos] = x[xi];
    }
}

extern "C"
__global__ void wan_split_posterior(const float *x, float *mu, float *logvar,
        int N, int C, int T, int H, int W) {
    long size = (long)N * C * T * H * W;
    long channelStride = (long)T * H * W;
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        long p = pos / channelStride;
        int c = p % C;
        int n = p / C;
        long inner = pos % channelStride;
        mu[pos] = x[((long)n * (2 * C) + c) * channelStride + inner];
        logvar[pos] = x[((long)n * (2 * C) + C + c) * channelStride + inner];
    }
}

extern "C"
__global__ void wan_normalize_latent(const float *x, const float *mean,
        const float *std, float *y, int C, int T, int H, int W) {
    long size = (long)gridDim.y * C * T * H * W;
    long stride = (long)T * H * W;
    for (long pos = ((long)blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x
            + threadIdx.x; pos < size;
            pos += (long)gridDim.x * gridDim.y * blockDim.x) {
        int c = (pos / stride) % C;
        y[pos] = (x[pos] - mean[c]) / std[c];
    }
}

extern "C"
__global__ void wan_denormalize_latent(const float *x, const float *mean,
        const float *std, float *y, int C, int T, int H, int W) {
    long size = (long)gridDim.y * C * T * H * W;
    long stride = (long)T * H * W;
    for (long pos = ((long)blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x
            + threadIdx.x; pos < size;
            pos += (long)gridDim.x * gridDim.y * blockDim.x) {
        int c = (pos / stride) % C;
        y[pos] = x[pos] * std[c] + mean[c];
    }
}

extern "C"
__global__ void wan_clamp(const float *x, float *y, long size, float lo,
        float hi) {
    for (long pos = (long)blockIdx.x * blockDim.x + threadIdx.x;
            pos < size; pos += (long)blockDim.x * gridDim.x) {
        y[pos] = fminf(hi, fmaxf(lo, x[pos]));
    }
}

