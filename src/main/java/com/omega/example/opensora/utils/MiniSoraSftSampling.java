package com.omega.example.opensora.utils;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

/** CPU sampling and LR rules from MiniDance's SFT trainer. */
public final class MiniSoraSftSampling {
    private final double[] cumulative;
    private final Random random;

    public MiniSoraSftSampling(float[] weights, long seed) {
        if (weights.length == 0) throw new IllegalArgumentException("Empty weights.");
        cumulative = new double[weights.length];
        double sum = 0;
        for (int i = 0; i < weights.length; i++) {
            if (!Float.isFinite(weights[i]) || weights[i] <= 0) {
                throw new IllegalArgumentException("Invalid sampling weight at " + i);
            }
            sum += weights[i];
            cumulative[i] = sum;
        }
        random = new Random(seed);
    }

    public static float[] readWeights(Path path, int count) throws IOException {
        byte[] bytes = Files.readAllBytes(path);
        if (bytes.length != (long) count * Float.BYTES) {
            throw new IOException("Scene weights count differs from latent count.");
        }
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        float[] weights = new float[count];
        for (int i = 0; i < count; i++) weights[i] = buffer.getFloat();
        return weights;
    }

    /** WeightedRandomSampler(replacement=true), with DataLoader drop_last=true. */
    public int[][] nextEpoch(int batchSize) {
        if (batchSize <= 0 || batchSize > cumulative.length) {
            throw new IllegalArgumentException("Invalid SFT batch size.");
        }
        int[][] batches = new int[cumulative.length / batchSize][batchSize];
        for (int[] batch : batches) {
            for (int b = 0; b < batch.length; b++) {
                double target = random.nextDouble() * cumulative[cumulative.length - 1];
                int lo = 0, hi = cumulative.length - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >>> 1;
                    if (target < cumulative[mid]) hi = mid;
                    else lo = mid + 1;
                }
                batch[b] = lo;
            }
        }
        return batches;
    }

    /** Zero-based optimizer step, identical to trainer_utils.get_lr. */
    public static float learningRate(int step, int total, int warmup, float peak) {
        if (step < 0 || step >= total || warmup < 0 || warmup >= total
                || !Float.isFinite(peak) || peak <= 0) {
            throw new IllegalArgumentException("Invalid SFT learning-rate schedule.");
        }
        if (step < warmup) return peak * (step + 1) / warmup;
        double progress = (step - warmup) / (double) Math.max(1, total - warmup);
        return (float) (peak * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * progress))));
    }

    /** Official EMA ramp; step is zero-based and update follows AdamW. */
    public static float emaDecay(int step) {
        return Math.min(0.999f, (1.0f + step) / (10.0f + step));
    }
}
