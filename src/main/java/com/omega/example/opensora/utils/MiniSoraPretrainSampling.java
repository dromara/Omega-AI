package com.omega.example.opensora.utils;

import java.util.Random;

/** Separate, reproducible streams: creating an EMA shadow cannot change batches,
 * caption dropout, timesteps or noise. Resume regenerates them from step/epoch. */
public final class MiniSoraPretrainSampling {
    private MiniSoraPretrainSampling() { }

    public static long seed(long seed, long position, long stream) {
        long x = seed + 0x9e3779b97f4a7c15L * (position + 1) + stream;
        x = (x ^ (x >>> 30)) * 0xbf58476d1ce4e5b9L;
        x = (x ^ (x >>> 27)) * 0x94d049bb133111ebL;
        return (x ^ (x >>> 31)) & Long.MAX_VALUE;
    }

    public static int[][] batches(int count, int batch, long seed, int epoch) {
        if (batch <= 0 || batch > count || epoch < 0) throw new IllegalArgumentException("Invalid epoch.");
        int[] order = new int[count];
        for (int i = 0; i < count; i++) order[i] = i;
        Random random = new Random(seed(seed, epoch, 1));
        for (int i = count - 1; i > 0; i--) {
            int j = random.nextInt(i + 1), t = order[i]; order[i] = order[j]; order[j] = t;
        }
        int[][] result = new int[count / batch][batch];
        for (int i = 0; i < result.length; i++) System.arraycopy(order, i * batch, result[i], 0, batch);
        return result;
    }

    public static boolean dropCaption(long seed, int epoch, int index, float probability) {
        return new Random(seed(seed, ((long) epoch << 32) + index, 2)).nextFloat() < probability;
    }

    public static void times(float[] output, int batch, long seed, int step, float shift) {
        Random random = new Random(seed(seed, step, 3));
        for (int i = 0; i < batch; i++) {
            float t = (float) (1.0 / (1.0 + Math.exp(-random.nextGaussian())));
            output[i] = shift * t / (1 + (shift - 1) * t);
        }
    }
}
