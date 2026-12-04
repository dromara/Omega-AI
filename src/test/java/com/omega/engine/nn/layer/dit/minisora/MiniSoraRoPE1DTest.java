package com.omega.engine.nn.layer.dit.minisora;

/** CPU-only reference check for text 1D RoPE and independent joint domains. */
public class MiniSoraRoPE1DTest {

    public static void main(String[] args) {
        int textTokens = 4;
        int frames = 2;
        int height = 2;
        int width = 2;
        int headDim = 64;
        float theta = 10000.0f;
        float[][] text = MiniSoraRoPE1D.createHost(textTokens, headDim, theta);
        float[][] video = MiniSoraRoPE3D.createHost(frames, height, width,
                headDim, theta);
        float[][] joint = MiniSoraJointRoPE.createHost(textTokens, frames,
                height, width, headDim, theta);

        // Position zero is identity in both independent coordinate systems.
        for (int d = 0; d < headDim; d++) {
            assertClose(text[0][d], 1.0f);
            assertClose(text[1][d], 0.0f);
            assertClose(video[0][d], 1.0f);
            assertClose(video[1][d], 0.0f);
        }
        // Text token 1 must not be identity.
        if (Math.abs(text[1][headDim]) < 1.0e-6f) {
            throw new AssertionError("Text 1D RoPE did not encode position 1.");
        }
        // MiniT2I rotate_half repeats each angle in both head halves.
        int half = headDim / 2;
        for (int token = 0; token < textTokens; token++) {
            int base = token * headDim;
            for (int d = 0; d < half; d++) {
                double angle = token / Math.pow(theta,
                        (2.0 * d) / headDim);
                assertClose(text[0][base + d], (float) Math.cos(angle));
                assertClose(text[1][base + d], (float) Math.sin(angle));
                assertClose(text[0][base + d], text[0][base + half + d]);
                assertClose(text[1][base + d], text[1][base + half + d]);
            }
        }
        for (int i = 0; i < text[0].length; i++) {
            assertClose(joint[0][i], text[0][i]);
            assertClose(joint[1][i], text[1][i]);
        }
        int textValues = textTokens * headDim;
        for (int i = 0; i < video[0].length; i++) {
            assertClose(joint[0][textValues + i], video[0][i]);
            assertClose(joint[1][textValues + i], video[1][i]);
        }
        System.out.println("MiniSora 1D/joint RoPE reference test passed.");
    }

    private static void assertClose(float actual, float expected) {
        if (Math.abs(actual - expected) > 1.0e-6f) {
            throw new AssertionError("Expected " + expected + ", got " + actual);
        }
    }
}
