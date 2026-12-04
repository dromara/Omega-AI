package com.omega.engine.nn.layer.dit.minisora;

import com.omega.engine.tensor.Tensor;

/**
 * Builds split-half time/height/width rotary tables for video tokens.
 * The first half contains the T/H/W angles and the second half repeats them,
 * matching MiniT2I's {@code rotate_half} convention.
 */
public final class MiniSoraRoPE3D {

    private MiniSoraRoPE3D() {
    }

    public static Tensor[] create(int frames, int gridHeight, int gridWidth,
                                  int headDim, float theta) {
        float[][] table = createHost(frames, gridHeight, gridWidth, headDim, theta);
        int tokens = frames * gridHeight * gridWidth;
        return new Tensor[]{
                new Tensor(1, 1, tokens, headDim, table[0], true),
                new Tensor(1, 1, tokens, headDim, table[1], true)
        };
    }

    public static float[][] createHost(int frames, int gridHeight, int gridWidth,
                                       int headDim, float theta) {
        if (frames <= 0 || gridHeight <= 0 || gridWidth <= 0
                || headDim <= 0 || (headDim & 1) != 0 || theta <= 0.0f) {
            throw new IllegalArgumentException("Invalid MiniSora 3D RoPE dimensions.");
        }
        int half = headDim / 2;
        int timeFrequencies = half / 4;
        int heightFrequencies = (half - timeFrequencies) / 2;
        int widthFrequencies = half - timeFrequencies - heightFrequencies;
        if (timeFrequencies <= 0 || heightFrequencies <= 0
                || widthFrequencies <= 0) {
            throw new IllegalArgumentException(
                    "Each MiniSora RoPE axis must have at least one frequency.");
        }

        int tokens = frames * gridHeight * gridWidth;
        float[] cos = new float[tokens * headDim];
        float[] sin = new float[tokens * headDim];
        int token = 0;
        for (int t = 0; t < frames; t++) {
            for (int h = 0; h < gridHeight; h++) {
                for (int w = 0; w < gridWidth; w++, token++) {
                    int offset = token * headDim;
                    fillAxis(cos, sin, offset, 0, timeFrequencies, t,
                            theta, half);
                    fillAxis(cos, sin, offset, timeFrequencies,
                            heightFrequencies, h, theta, half);
                    fillAxis(cos, sin, offset,
                            timeFrequencies + heightFrequencies,
                            widthFrequencies, w, theta, half);
                }
            }
        }
        return new float[][]{cos, sin};
    }

    private static void fillAxis(float[] cos, float[] sin, int tokenOffset,
                                 int axisOffset, int frequencies, int position,
                                 float theta, int half) {
        for (int index = 0; index < frequencies; index++) {
            double frequency = 1.0 / Math.pow(theta,
                    (double) index / frequencies);
            double angle = position * frequency;
            float c = (float) Math.cos(angle);
            float s = (float) Math.sin(angle);
            int firstHalf = tokenOffset + axisOffset + index;
            int secondHalf = firstHalf + half;
            cos[firstHalf] = c;
            cos[secondHalf] = c;
            sin[firstHalf] = s;
            sin[secondHalf] = s;
        }
    }
}
