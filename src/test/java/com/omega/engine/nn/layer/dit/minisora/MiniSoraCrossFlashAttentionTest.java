package com.omega.engine.nn.layer.dit.minisora;

import java.util.Random;

import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.gpu.CUDAModules;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.Transformer;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

/** Compares MiniSora cross-attention FP32 and cuDNN BF16 SDPA paths. */
public class MiniSoraCrossFlashAttentionTest {

    public static void main(String[] args) throws Exception {
        try {
            CUDAModules.initContext();
            int batch = 1;
            int queryTokens = 64;
            int keyTokens = 96;
            int hiddenSize = 64;
            int heads = 1;

            Transformer network = new Transformer();
            network.updater = UpdaterType.adamw;
            network.CUDNN = true;
            network.PROPAGATE_DOWN = true;
            network.RUN_MODEL = RunModel.TRAIN;
            network.number = batch;

            MiniSoraCrossAttention attention = new MiniSoraCrossAttention(
                    hiddenSize, hiddenSize, heads, queryTokens, keyTokens,
                    true, true, network);
            setDeterministicWeights(attention);
            Tensor input = new Tensor(batch * queryTokens, 1, 1, hiddenSize,
                    deterministicUniform(batch * queryTokens * hiddenSize,
                            -0.2f, 0.2f, 503L), true);
            Tensor context = new Tensor(batch * keyTokens, 1, 1, hiddenSize,
                    deterministicUniform(batch * keyTokens * hiddenSize,
                            -0.15f, 0.15f, 601L), true);
            Tensor delta = new Tensor(batch * queryTokens, 1, 1, hiddenSize,
                    deterministicUniform(batch * queryTokens * hiddenSize,
                            -0.05f, 0.05f, 701L), true);

            network.CUDNN_SDPA = false;
            attention.forward(input, context);
            float[] referenceOutput = attention.getOutput().syncHost().clone();
            attention.back(delta);
            float[] referenceInputGrad = attention.diff.syncHost().clone();
            float[] referenceContextGrad = attention.kLinerLayer.diff.syncHost().clone();
            float[] referenceQWeightGrad = attention.qLinerLayer.diffW.syncHost().clone();

            network.CUDNN_SDPA = true;
            attention.forward(input, context);
            if (!attention.isUsingFlashAttention()) {
                throw new AssertionError("Cross FlashAttention branch was not selected.");
            }
            float[] flashOutput = attention.getOutput().syncHost().clone();
            attention.back(delta);

            assertClose("output", referenceOutput, flashOutput,
                    0.001f, 0.0002f, 0.01f);
            assertClose("input gradient", referenceInputGrad,
                    attention.diff.syncHost(), 0.001f, 0.0002f, 0.01f);
            assertClose("context gradient", referenceContextGrad,
                    attention.kLinerLayer.diff.syncHost(), 0.001f, 0.0002f, 0.01f);
            assertClose("Q weight gradient", referenceQWeightGrad,
                    attention.qLinerLayer.diffW.syncHost(), 0.001f, 0.0002f, 0.01f);
            System.out.println("Cross FlashAttention allocated bytes: "
                    + attention.getFlashAllocatedBytes());
            System.out.println("MiniSora Cross FlashAttention comparison passed.");
        } finally {
            CUDAMemoryManager.free();
        }
    }

    private static void setDeterministicWeights(MiniSoraCrossAttention attention) {
        float limit = (float) Math.sqrt(3.0 / 64.0);
        attention.qLinerLayer.weight.setData(deterministicUniform(
                attention.qLinerLayer.weight.dataLength, -limit, limit, 101L));
        attention.kLinerLayer.weight.setData(deterministicUniform(
                attention.kLinerLayer.weight.dataLength, -limit, limit, 211L));
        attention.vLinerLayer.weight.setData(deterministicUniform(
                attention.vLinerLayer.weight.dataLength, -limit, limit, 307L));
        attention.oLinerLayer.weight.setData(deterministicUniform(
                attention.oLinerLayer.weight.dataLength, -limit, limit, 401L));
    }

    private static float[] deterministicUniform(int length, float min,
                                                 float max, long seed) {
        Random random = new Random(seed);
        float[] values = new float[length];
        float range = max - min;
        for (int i = 0; i < length; i++) {
            values[i] = min + random.nextFloat() * range;
        }
        return values;
    }

    private static void assertClose(String name, float[] expected, float[] actual,
                                    float maxTolerance, float meanTolerance,
                                    float relativeL2Tolerance) {
        if (expected.length != actual.length) {
            throw new AssertionError(name + " length mismatch.");
        }
        float max = 0.0f;
        double sum = 0.0;
        double squaredDifference = 0.0;
        double squaredReference = 0.0;
        for (int i = 0; i < expected.length; i++) {
            float difference = Math.abs(expected[i] - actual[i]);
            max = Math.max(max, difference);
            sum += difference;
            squaredDifference += difference * difference;
            squaredReference += expected[i] * expected[i];
        }
        double mean = sum / expected.length;
        double relativeL2 = Math.sqrt(squaredDifference
                / Math.max(squaredReference, 1.0e-20));
        System.out.println(name + ": maxAbs=" + max + ", meanAbs=" + mean
                + ", relativeL2=" + relativeL2);
        if (max > maxTolerance || mean > meanTolerance
                || relativeL2 > relativeL2Tolerance) {
            throw new AssertionError(name + " exceeds tolerance.");
        }
    }
}
