package com.omega.engine.nn.layer.wanvae;

import java.util.Map;

import com.omega.common.utils.MatrixUtils;
import com.omega.engine.nn.layer.wanvae.kernel.WanVAEKernel;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

public class WanRMSNorm3D {

    public final Tensor gamma;
    private final int channels;
    private final int depth;
    private final int height;
    private final int width;
    private final WanVAEKernel kernel;
    private Tensor output;

    public WanRMSNorm3D(int channels, int depth, int height, int width, Network network) {
        this.channels = channels;
        this.depth = depth;
        this.height = height;
        this.width = width;
        this.gamma = new Tensor(1, 1, 1, channels, MatrixUtils.one(channels), true);
        this.kernel = new WanVAEKernel(network.cudaManager);
    }

    public Tensor forward(Tensor input) {
        output = Tensor.createGPUTensor(output, input.shape(), true);
        kernel.rmsNorm(input, gamma, output, channels, depth, height, width);
        return output;
    }

    public Tensor forward(Tensor input, Tensor outputBuffer) {
        if (outputBuffer.gpuLength < input.dataLength) {
            throw new IllegalArgumentException("Wan RMSNorm output buffer is too small.");
        }
        output = outputBuffer.viewOrg(input.number, input.channel, input.height,
                input.width);
        kernel.rmsNorm(input, gamma, output, channels, depth, height, width);
        return output;
    }

    public void registerState(Map<String, Tensor> state, String prefix) {
        state.put(prefix + ".gamma", gamma);
    }

    public void releaseOutput() {
        WanVAEUtils.release(output);
    }
}
