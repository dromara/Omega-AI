package com.omega.engine.nn.layer.dit.minisora;

/** CPU-only reference checks for the MiniSora 3D RoPE table layout. */
public class MiniSoraRoPE3DTest {

    private static final float EPSILON = 1.0e-6f;

    public static void main(String[] args) {
        int frames = 2;
        int height = 3;
        int width = 4;
        int headDim = 64;
        float theta = 10000.0f;
        float[][] table = MiniSoraRoPE3D.createHost(
                frames, height, width, headDim, theta);

        int timeFrequencies = 8;
        int heightFrequencies = 12;
        int token = (1 * height + 2) * width + 3;
        int base = token * headDim;
        checkAxis(table, base, 0, timeFrequencies, 1, theta, headDim);
        checkAxis(table, base, timeFrequencies, heightFrequencies, 2,
                theta, headDim);
        checkAxis(table, base, timeFrequencies + heightFrequencies, 12, 3,
                theta, headDim);

        // MiniT2I split-half forward followed by backward must be identity.
        int half = headDim / 2;
        for (int d = 0; d < half; d++) {
            float x0 = d * 0.1f + 0.25f;
            float x1 = d * -0.07f + 0.5f;
            float c = table[0][base + d];
            float s = table[1][base + d];
            float y0 = c * x0 - s * x1;
            float y1 = s * x0 + c * x1;
            assertClose(c * y0 + s * y1, x0);
            assertClose(c * y1 - s * y0, x1);
        }
        System.out.println("MiniSora 3D RoPE reference test passed.");
    }

    private static void checkAxis(float[][] table, int base, int offset,
                                  int frequencies, int position, float theta,
                                  int headDim) {
        int half = headDim / 2;
        for (int frequency = 0; frequency < frequencies; frequency++) {
            double angle = position / Math.pow(theta,
                    (double) frequency / frequencies);
            int index = base + offset + frequency;
            assertClose(table[0][index], (float) Math.cos(angle));
            assertClose(table[0][index + half], (float) Math.cos(angle));
            assertClose(table[1][index], (float) Math.sin(angle));
            assertClose(table[1][index + half], (float) Math.sin(angle));
        }
    }

    private static void assertClose(float actual, float expected) {
        if (Math.abs(actual - expected) > EPSILON) {
            throw new AssertionError("Expected " + expected + ", got " + actual);
        }
    }
}
