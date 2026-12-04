package com.omega.engine.nn.layer.wanvae;

import com.omega.engine.nn.layer.wanvae.kernel.WanVAEKernel;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

public class WanAvgDown3D {

    private final int inChannels;
    private final int outChannels;
    private final int depth;
    private final int height;
    private final int width;
    private final int factorT;
    private final int factorS;
    private final WanVAEKernel kernel;
    private Tensor output;

    public WanAvgDown3D(int inChannels, int outChannels, int depth, int height,
            int width, int factorT, int factorS, Network network) {
        int factor = factorT * factorS * factorS;
        if ((inChannels * factor) % outChannels != 0) {
            throw new IllegalArgumentException("Invalid Wan AvgDown3D channel ratio.");
        }
        this.inChannels = inChannels;
        this.outChannels = outChannels;
        this.depth = depth;
        this.height = height;
        this.width = width;
        this.factorT = factorT;
        this.factorS = factorS;
        this.kernel = new WanVAEKernel(network.cudaManager);
    }

    public Tensor forward(Tensor input) {
        int outDepth = (depth + factorT - 1) / factorT;
        output = WanVAEUtils.cache("block_shortcut", input.number,
                outChannels * outDepth, height / factorS, width / factorS);
        kernel.avgDown3d(input, output, inChannels, outChannels, depth, height, width,
                factorT, factorS);
        return output;
    }

    public void releaseOutput() {
        // Shared workspace; it may be overwritten after the residual add completes.
    }
}
