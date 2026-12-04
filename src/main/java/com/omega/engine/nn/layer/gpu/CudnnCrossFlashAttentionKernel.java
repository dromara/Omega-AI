package com.omega.engine.nn.layer.gpu;

import com.omega.engine.tensor.Tensor;

import jcuda.Pointer;

/** JNI wrapper for cuDNN Frontend cross-attention SDPA. */
public final class CudnnCrossFlashAttentionKernel implements AutoCloseable {

    private static final String LIBRARY_PROPERTY = "omega.cudnn.sdpa.library";
    private static final String DEFAULT_LIBRARY =
            "/omega/native/lib/linux-x86_64/cu11-cudnn8/libomega_cudnn_sdpa.so";

    private static final boolean LOADED;
    private static final Throwable LOAD_ERROR;

    static {
        boolean loaded = false;
        Throwable error = null;
        try {
            String path = System.getProperty(LIBRARY_PROPERTY);
            System.load(path == null || path.trim().isEmpty() ? DEFAULT_LIBRARY : path);
            loaded = true;
        } catch (Throwable e) {
            error = e;
        }
        LOADED = loaded;
        LOAD_ERROR = error;
    }

    private final int batchSize;
    private final int headNum;
    private final int queryTokens;
    private final int keyValueTokens;
    private final int headDim;
    private long plan;

    public CudnnCrossFlashAttentionKernel(int batchSize, int headNum,
                                          int queryTokens, int keyValueTokens,
                                          int headDim) {
        ensureLoaded();
        if (batchSize <= 0 || headNum <= 0 || queryTokens <= 0
                || keyValueTokens <= 0 || headDim <= 0) {
            throw new IllegalArgumentException("Cross-SDPA dimensions must be positive.");
        }
        this.batchSize = batchSize;
        this.headNum = headNum;
        this.queryTokens = queryTokens;
        this.keyValueTokens = keyValueTokens;
        this.headDim = headDim;
        plan = nativeCreate(batchSize, headNum, queryTokens,
                keyValueTokens, headDim, false);
        if (plan == 0L) {
            throw new IllegalStateException("cuDNN Cross-SDPA returned a null plan.");
        }
    }

    public static boolean isLoaded() { return LOADED; }

    public static String getLoadError() {
        return LOAD_ERROR == null ? null : LOAD_ERROR.toString();
    }

    public long getAllocatedBytes() {
        ensureOpen();
        return nativeGetAllocatedBytes(plan);
    }

    public void forward(Tensor q, Tensor k, Tensor v, Tensor output) {
        ensureOpen();
        checkShape("q", q, queryTokens);
        checkShape("k", k, keyValueTokens);
        checkShape("v", v, keyValueTokens);
        checkShape("output", output, queryTokens);
        nativeForward(plan, q.getGpuData(), k.getGpuData(),
                v.getGpuData(), output.getGpuData());
    }

    public void backward(Tensor dOutput, Tensor dQ, Tensor dK, Tensor dV) {
        ensureOpen();
        checkShape("dOutput", dOutput, queryTokens);
        checkShape("dQ", dQ, queryTokens);
        checkShape("dK", dK, keyValueTokens);
        checkShape("dV", dV, keyValueTokens);
        nativeBackward(plan, dOutput.getGpuData(), dQ.getGpuData(),
                dK.getGpuData(), dV.getGpuData());
    }

    private void checkShape(String name, Tensor tensor, int sequence) {
        if (tensor == null || tensor.number != batchSize || tensor.channel != headNum
                || tensor.height != sequence || tensor.width != headDim) {
            throw new IllegalArgumentException(name + " must be [" + batchSize + ", "
                    + headNum + ", " + sequence + ", " + headDim + "].");
        }
    }

    private static void ensureLoaded() {
        if (!LOADED) {
            throw new IllegalStateException(
                    "Unable to load cuDNN Cross-SDPA JNI library. Set -D"
                            + LIBRARY_PROPERTY + "=/absolute/path/libomega_cudnn_sdpa.so",
                    LOAD_ERROR);
        }
    }

    private void ensureOpen() {
        if (plan == 0L) throw new IllegalStateException("Cross-SDPA plan is closed.");
    }

    @Override
    public void close() {
        if (plan != 0L) {
            nativeDestroy(plan);
            plan = 0L;
        }
    }

    private static native long nativeGetAllocatedBytes(long plan);
    private static native long nativeCreate(int batchSize, int headNum,
            int queryTokens, int keyValueTokens, int headDim, boolean deterministic);
    private static native void nativeForward(long plan, Pointer q, Pointer k,
            Pointer v, Pointer output);
    private static native void nativeBackward(long plan, Pointer dOutput,
            Pointer dQ, Pointer dK, Pointer dV);
    private static native void nativeDestroy(long plan);
}
