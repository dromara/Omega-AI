package com.omega.engine.nn.layer.wanvae;

import java.util.Map;

import com.omega.engine.nn.layer.active.gpu.SiLUKernel;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

public class WanResidualBlock {

    public final WanRMSNorm3D norm1;
    public final WanConv3DLayer conv1;
    public final WanRMSNorm3D norm2;
    public final WanConv3DLayer conv2;
    public final WanConv3DLayer shortcut;

    private final Network network;
    private final SiLUKernel silu;
    private Tensor output;
    private boolean sharedOutput;

    public WanResidualBlock(int inChannels, int outChannels, int depth, int height,
            int width, Network network) {
        this.network = network;
        this.norm1 = new WanRMSNorm3D(inChannels, depth, height, width, network);
        this.conv1 = WanConv3DLayer.causal3x3(inChannels, outChannels, depth, height, width,
                network);
        this.norm2 = new WanRMSNorm3D(outChannels, depth, height, width, network);
        this.conv2 = WanConv3DLayer.causal3x3(outChannels, outChannels, depth, height, width,
                network);
        this.shortcut = inChannels == outChannels ? null
                : WanConv3DLayer.pointwise(inChannels, outChannels, depth, height, width,
                        network);
        this.silu = new SiLUKernel(network.cudaManager);
    }

    public Tensor forward(Tensor input) {
        return forward(input, null);
    }

    public Tensor forward(Tensor input, Tensor outputBuffer) {
        Tensor workA = WanVAEUtils.cache("residual_a", input.shape());
        norm1.forward(input, workA);
        silu.forward(workA, workA);

        Tensor workB = WanVAEUtils.cache("residual_b", input.number,
                conv1.oChannel * conv1.outDepth, conv1.oHeight, conv1.oWidth);
        conv1.forward(workA, workB);

        workA = WanVAEUtils.cache("residual_a", workB.shape());
        norm2.forward(workB, workA);
        silu.forward(workA, workA);

        Tensor workC = WanVAEUtils.cache("residual_c", input.number,
                conv2.oChannel * conv2.outDepth, conv2.oHeight, conv2.oWidth);
        conv2.forward(workA, workC);

        Tensor residual = input;
        if (shortcut != null) {
            shortcut.forward(input, workB);
            residual = workB;
        }
        if (outputBuffer == null) {
            output = Tensor.createGPUTensor(output, workC.shape(), true);
            sharedOutput = false;
        } else {
            output = outputBuffer.viewOrg(workC.number, workC.channel, workC.height,
                    workC.width);
            sharedOutput = true;
        }
        network.tensorOP.add(workC, residual, output);
        return output;
    }

    public void registerState(Map<String, Tensor> state, String prefix) {
        norm1.registerState(state, prefix + ".residual.0");
        conv1.registerState(state, prefix + ".residual.2");
        norm2.registerState(state, prefix + ".residual.3");
        conv2.registerState(state, prefix + ".residual.6");
        if (shortcut != null) shortcut.registerState(state, prefix + ".shortcut");
    }

    public void releaseOutput() {
        if (!sharedOutput) WanVAEUtils.release(output);
    }
}
