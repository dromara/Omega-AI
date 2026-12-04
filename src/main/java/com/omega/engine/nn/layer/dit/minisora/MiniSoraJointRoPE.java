package com.omega.engine.nn.layer.dit.minisora;

import com.omega.engine.tensor.Tensor;

/**
 * Builds one split-half RoPE table for a [text, video] joint sequence. Both
 * modalities start at zero in independent coordinate systems. Reusing this
 * immutable table across blocks does not reuse a rotated Q/K tensor: every
 * joint attention block applies it again to that block's own projections.
 */
public final class MiniSoraJointRoPE {

    private MiniSoraJointRoPE() {
    }

    public static Tensor[] create(int textTokens, int frames, int gridHeight,
                                  int gridWidth, int headDim, float theta) {
        float[][] table = createHost(textTokens, frames, gridHeight, gridWidth,
                headDim, theta);
        int totalTokens = textTokens + frames * gridHeight * gridWidth;
        return new Tensor[] {
                new Tensor(1, 1, totalTokens, headDim, table[0], true),
                new Tensor(1, 1, totalTokens, headDim, table[1], true)
        };
    }

    public static float[][] createHost(int textTokens, int frames,
                                       int gridHeight, int gridWidth,
                                       int headDim, float theta) {
        float[][] text = MiniSoraRoPE1D.createHost(textTokens, headDim, theta);
        float[][] video = MiniSoraRoPE3D.createHost(frames, gridHeight,
                gridWidth, headDim, theta);
        int videoTokens = frames * gridHeight * gridWidth;
        int totalTokens = textTokens + videoTokens;
        float[] cos = new float[totalTokens * headDim];
        float[] sin = new float[totalTokens * headDim];
        System.arraycopy(text[0], 0, cos, 0, text[0].length);
        System.arraycopy(text[1], 0, sin, 0, text[1].length);
        System.arraycopy(video[0], 0, cos, text[0].length, video[0].length);
        System.arraycopy(video[1], 0, sin, text[1].length, video[1].length);
        return new float[][] {cos, sin};
    }
}
