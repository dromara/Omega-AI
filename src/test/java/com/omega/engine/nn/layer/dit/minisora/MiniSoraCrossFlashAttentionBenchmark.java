package com.omega.engine.nn.layer.dit.minisora;

import com.omega.common.utils.RandomUtils;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.gpu.CUDAModules;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.Transformer;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

import jcuda.runtime.JCuda;

/** Measures one MiniSora cross-attention training branch per JVM. */
public class MiniSoraCrossFlashAttentionBenchmark {

    public static void main(String[] args) throws Exception {
        boolean flash = Boolean.parseBoolean(
                System.getProperty("minisora.cross.flash", "true"));
        int warmup = Integer.getInteger("minisora.cross.warmup", 3);
        int iterations = Integer.getInteger("minisora.cross.iterations", 10);
        int batch = Integer.getInteger("minisora.cross.batch", 1);
        int queryTokens = Integer.getInteger("minisora.cross.queryTokens", 576);
        int keyTokens = Integer.getInteger("minisora.cross.keyTokens", 120);
        int hiddenSize = Integer.getInteger("minisora.cross.hiddenSize", 768);
        int heads = Integer.getInteger("minisora.cross.heads", 12);

        try {
            CUDAModules.initContext();
            Transformer network = new Transformer();
            network.updater = UpdaterType.adamw;
            network.CUDNN = true;
            network.CUDNN_SDPA = flash;
            network.PROPAGATE_DOWN = true;
            network.RUN_MODEL = RunModel.TRAIN;
            network.number = batch;

            MiniSoraCrossAttention attention = new MiniSoraCrossAttention(
                    hiddenSize, hiddenSize, heads, queryTokens, keyTokens,
                    true, true, network);
            Tensor input = new Tensor(batch * queryTokens, 1, 1, hiddenSize,
                    RandomUtils.order(batch * queryTokens * hiddenSize,
                            0.000001f, -0.2f), true);
            Tensor context = new Tensor(batch * keyTokens, 1, 1, hiddenSize,
                    RandomUtils.order(batch * keyTokens * hiddenSize,
                            -0.000001f, 0.1f), true);
            Tensor delta = new Tensor(batch * queryTokens, 1, 1, hiddenSize,
                    RandomUtils.order(batch * queryTokens * hiddenSize,
                            0.0000002f, -0.04f), true);

            JCuda.cudaDeviceSynchronize();
            long freeBefore = freeMemory();
            for (int i = 0; i < warmup; i++) run(attention, input, context, delta);
            JCuda.cudaDeviceSynchronize();
            long freeAfterWarmup = freeMemory();

            double firstLoop = measure(attention, input, context, delta, iterations);
            double secondLoop = measure(attention, input, context, delta, iterations);
            if (flash != attention.isUsingFlashAttention()) {
                throw new AssertionError("Unexpected cross-attention branch selection.");
            }

            long scoreBytes = 3L * batch * heads * queryTokens * keyTokens
                    * Float.BYTES;
            System.out.println("mode=" + (flash ? "cudnn-cross-sdpa" : "fp32-bmm"));
            System.out.println("shape=[" + batch + "," + heads + ","
                    + queryTokens + "," + keyTokens + ","
                    + (hiddenSize / heads) + "]");
            System.out.println("firstLoopMs=" + firstLoop);
            System.out.println("secondLoopMs=" + secondLoop);
            System.out.println("activationUsedMiB="
                    + ((freeBefore - freeAfterWarmup) / 1048576.0));
            System.out.println("referenceScoreBuffersMiB="
                    + (scoreBytes / 1048576.0));
            System.out.println("nativePlanMiB="
                    + (attention.getFlashAllocatedBytes() / 1048576.0));
        } finally {
            CUDAMemoryManager.free();
        }
    }

    private static void run(MiniSoraCrossAttention attention, Tensor input,
                            Tensor context, Tensor delta) {
        attention.forward(input, context);
        attention.back(delta);
    }

    private static double measure(MiniSoraCrossAttention attention, Tensor input,
                                  Tensor context, Tensor delta, int iterations) {
        JCuda.cudaDeviceSynchronize();
        long start = System.nanoTime();
        for (int i = 0; i < iterations; i++) run(attention, input, context, delta);
        JCuda.cudaDeviceSynchronize();
        return (System.nanoTime() - start) / 1.0e6 / iterations;
    }

    private static long freeMemory() {
        long[] free = new long[1];
        long[] total = new long[1];
        JCuda.cudaMemGetInfo(free, total);
        return free[0];
    }
}
