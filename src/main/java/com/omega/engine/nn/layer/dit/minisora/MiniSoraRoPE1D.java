package com.omega.engine.nn.layer.dit.minisora;

import com.omega.engine.tensor.Tensor;

/**
 * Builds MiniT2I-compatible 1D rotary tables for the T5 text stream.
 *
 * <p>MiniT2I rotates the first and second halves of each attention head
 * ({@code rotate_half}), rather than adjacent even/odd channels.  Therefore
 * every frequency is stored once in each half of the table.</p>
 */
public final class MiniSoraRoPE1D {

    private MiniSoraRoPE1D() {
    }

    public static Tensor[] create(int tokens, int headDim, float theta) {
        float[][] table = createHost(tokens, headDim, theta);
        return new Tensor[] {
                new Tensor(1, 1, tokens, headDim, table[0], true),
                new Tensor(1, 1, tokens, headDim, table[1], true)
        };
    }

    public static float[][] createHost(int tokens, int headDim, float theta) {
        if (tokens <= 0 || headDim <= 0 || (headDim & 1) != 0
                || theta <= 0.0f) {
            throw new IllegalArgumentException("Invalid MiniSora 1D RoPE dimensions.");
        }
        int half = headDim / 2;
        float[] cos = new float[tokens * headDim];
        float[] sin = new float[tokens * headDim];
        for (int token = 0; token < tokens; token++) {
            int offset = token * headDim;
            for (int frequencyIndex = 0; frequencyIndex < half;
                    frequencyIndex++) {
                double frequency = 1.0 / Math.pow(theta,
                        (2.0 * frequencyIndex) / headDim);
                double angle = token * frequency;
                float c = (float) Math.cos(angle);
                float s = (float) Math.sin(angle);
                cos[offset + frequencyIndex] = c;
                cos[offset + half + frequencyIndex] = c;
                sin[offset + frequencyIndex] = s;
                sin[offset + half + frequencyIndex] = s;
            }
        }
        return new float[][] {cos, sin};
    }
}
