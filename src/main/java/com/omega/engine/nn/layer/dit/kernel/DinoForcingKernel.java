package com.omega.engine.nn.layer.dit.kernel;

import static jcuda.driver.JCudaDriver.cuLaunchKernel;

import com.omega.engine.gpu.CUDAKernel;
import com.omega.engine.gpu.CUDAManager;
import com.omega.engine.tensor.Tensor;

import jcuda.Pointer;
import jcuda.driver.CUfunction;

/** GPU helpers used only by DINO Forcing. */
public class DinoForcingKernel extends CUDAKernel {

    private static final int CUDA_THREADS = 1024;

    private final CUfunction sampleReplaceFunction;

    public DinoForcingKernel(CUDAManager cudaManager) {
        super(cudaManager);
        sampleReplaceFunction = getCudaManager().getLocalFunctionByModule(
                "DinoForcingKernel.cu", "sample_replace");
    }

    private int blocks(int size) {
        return (size + CUDA_THREADS - 1) / CUDA_THREADS;
    }

    /** Replaces each complete sample independently using its matching teacher sample. */
    public void sampleReplace(Tensor input, Tensor replacement, Tensor mask, Tensor output,
            int sampleSize, float prob) {
        if (input.dataLength != replacement.dataLength || input.dataLength != output.dataLength) {
            throw new IllegalArgumentException("input, replacement and output must have the same size.");
        }
        if (sampleSize <= 0 || input.dataLength % sampleSize != 0
                || mask.dataLength != input.dataLength / sampleSize) {
            throw new IllegalArgumentException("Invalid sample size or mask shape.");
        }

        Pointer parameters = Pointer.to(
                Pointer.to(new long[] {input.dataLength}),
                Pointer.to(input.getGpuData()),
                Pointer.to(replacement.getGpuData()),
                Pointer.to(mask.getGpuData()),
                Pointer.to(output.getGpuData()),
                Pointer.to(new int[] {sampleSize}),
                Pointer.to(new float[] {prob}));
        CUDAManager.checkCUDA(cuLaunchKernel(sampleReplaceFunction, blocks(input.dataLength), 1, 1,
                CUDA_THREADS, 1, 1, 0, null, parameters, null));
    }
}
