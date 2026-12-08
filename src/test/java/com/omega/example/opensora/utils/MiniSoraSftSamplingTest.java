package com.omega.example.opensora.utils;

/** CPU reference checks for replacement sampling, drop_last, schedule and EMA ramp. */
public class MiniSoraSftSamplingTest {
    public static void main(String[] args) {
        close(MiniSoraSftSampling.learningRate(0, 3000, 100, 5e-5f), 5e-7f);
        close(MiniSoraSftSampling.learningRate(99, 3000, 100, 5e-5f), 5e-5f);
        close(MiniSoraSftSampling.learningRate(100, 3000, 100, 5e-5f), 5e-5f);
        close(MiniSoraSftSampling.learningRate(1550, 3000, 100, 5e-5f), 2.75e-5f);
        close(MiniSoraSftSampling.learningRate(2999, 3000, 100, 5e-5f), 5e-6f);
        close(MiniSoraSftSampling.emaDecay(0), 0.1f);
        close(MiniSoraSftSampling.emaDecay(2999), 3000f / 3009f);
        MiniSoraSftSampling a = new MiniSoraSftSampling(new float[] {1, 3, 6}, 42);
        MiniSoraSftSampling b = new MiniSoraSftSampling(new float[] {1, 3, 6}, 42);
        int[] counts = new int[3];
        for (int i = 0; i < 100000; i++) {
            int[][] x = a.nextEpoch(2), y = b.nextEpoch(2);
            if (x.length != 1 || x[0].length != 2) throw new AssertionError("drop_last");
            for (int j = 0; j < 2; j++) {
                if (x[0][j] != y[0][j]) throw new AssertionError("seed");
                counts[x[0][j]]++;
            }
        }
        float[] expected = {0.1f, 0.3f, 0.6f};
        for (int i = 0; i < counts.length; i++) {
            if (Math.abs(counts[i] / 200000.0 - expected[i]) > 0.005) {
                throw new AssertionError("Weighted replacement sampling distribution");
            }
        }
        try {
            new MiniSoraSftSampling(new float[] {Float.NaN}, 0);
            throw new AssertionError("Invalid weights accepted");
        } catch (IllegalArgumentException expectedError) { }
        System.out.println("MINISORA_SFT_SAMPLING_PASS");
    }

    private static void close(float a, float b) {
        if (Math.abs(a - b) > 1e-9) throw new AssertionError(a + " != " + b);
    }
}
