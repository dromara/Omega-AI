package com.omega.engine.nn.layer.dit.minisora;

import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

/**
 * Semantic joint-attention layer. The supplied table contains text 1D RoPE
 * followed by video 3D RoPE.  This method is invoked independently by every
 * joint block, so each block applies multimodal RoPE to its own Q/K
 * projections.  The value projection is never rotated.
 */
public final class MiniSoraJointAttention extends MiniSoraSelfAttention {

    public MiniSoraJointAttention(int hiddenSize, int heads, int initialTokens,
                                  boolean bias, boolean qkNorm,
                                  Network network) {
        super(hiddenSize, heads, initialTokens, bias, qkNorm, network);
    }

    public void forwardJoint(Tensor input, Tensor jointCos, Tensor jointSin) {
        forward(input, jointCos, jointSin);
    }
}
