package com.omega.engine.nn.layer.dit.flux;

import com.omega.engine.nn.network.Network;

/** DINO Forcing projection head: Linear-SiLU-Linear-SiLU-Linear. */
public class RepaProjectionBlock extends REPAMLPLayer {

    public RepaProjectionBlock(int hiddenSize, int projectorDim, int zDim, Network network) {
        super(hiddenSize, projectorDim, zDim, true, network);
    }
}
