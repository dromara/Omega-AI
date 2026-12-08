package com.omega.example.opensora.utils;

import java.util.Arrays;

/** CPU regression for official schedules and reproducible resume data streams. */
public final class MiniSoraEmaSamplingTest {
    public static void main(String[] args) {
        near(MiniSoraSftSampling.learningRate(0, 64000, 1000, 2e-4f), 2e-7f);
        near(MiniSoraSftSampling.learningRate(999, 64000, 1000, 2e-4f), 2e-4f);
        near(MiniSoraSftSampling.learningRate(1000, 64000, 1000, 2e-4f), 2e-4f);
        near(MiniSoraSftSampling.learningRate(63999, 64000, 1000, 2e-4f), 2e-5f);
        near(MiniSoraSftSampling.emaDecay(0), .1f);
        near(MiniSoraSftSampling.emaDecay(1), 2f / 11);
        near(MiniSoraSftSampling.emaDecay(9000), .999f);
        int[][] epoch = MiniSoraPretrainSampling.batches(43562, 32, 7, 3);
        if (epoch.length != 1361) throw new AssertionError("drop_last");
        boolean[] seen = new boolean[43562];
        for (int[] batch : epoch) for (int index : batch) {
            if (seen[index]) throw new AssertionError("Duplicate shuffled index"); seen[index] = true;
        }
        if (!Arrays.deepEquals(epoch, MiniSoraPretrainSampling.batches(43562, 32, 7, 3)))
            throw new AssertionError("Resume epoch differs");
        if (Arrays.deepEquals(epoch, MiniSoraPretrainSampling.batches(43562, 32, 7, 4)))
            throw new AssertionError("Epoch did not shuffle");
        float[] times = new float[200000];
        MiniSoraPretrainSampling.times(times, times.length, 7, 123, 3);
        double mean = 0; for (float t : times) { if (t <= 0 || t >= 1) throw new AssertionError("time"); mean += t; }
        mean /= times.length;
        if (mean < .71 || mean > .72) throw new AssertionError("Shifted logit-normal mean " + mean);
        float[] repeated = new float[200000];
        MiniSoraPretrainSampling.times(repeated, repeated.length, 7, 123, 3);
        if (!Arrays.equals(times, repeated)) throw new AssertionError("Resume timesteps differ");
        int dropped = 0;
        for (int i = 0; i < 43562; i++) if (MiniSoraPretrainSampling.dropCaption(7, 3, i, .1f)) dropped++;
        if (dropped < 4000 || dropped > 4700) throw new AssertionError("Caption dropout " + dropped);
        System.out.println("EMA_SAMPLING_PASS shifted_time_mean=" + mean + " caption_drop=" + dropped + "/43562");
    }
    private static void near(float a, float b) { if (Math.abs(a - b) > 1e-8) throw new AssertionError(a + " != " + b); }
}
