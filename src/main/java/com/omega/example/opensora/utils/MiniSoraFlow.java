package com.omega.example.opensora.utils;

import com.omega.engine.nn.layer.dit.minisora.MiniSoraKernel;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

/** Flow-matching batch preparation shared by MiniSora trainers. */
public final class MiniSoraFlow {

    private final MiniSoraKernel kernel;

    public MiniSoraFlow(Network network) {
        this.kernel = new MiniSoraKernel(network.cudaManager);
    }

    public void prepare(Tensor cleanLatent, Tensor noise, Tensor shiftedTime,
                        Tensor noisyLatent, Tensor velocityTarget) {
        kernel.flowForward(cleanLatent, noise, shiftedTime, noisyLatent, velocityTarget);
    }

    /** MiniSora time shift: shift*t/(1+(shift-1)*t). */
    public static float shiftTime(float time, float shift) {
        if (time < 0.0f || time > 1.0f || shift <= 0.0f) {
            throw new IllegalArgumentException("time must be in [0,1] and shift must be positive.");
        }
        return shift * time / (1.0f + (shift - 1.0f) * time);
    }
}
