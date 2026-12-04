package com.omega.engine.nn.layer.wanvae;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import com.omega.engine.nn.layer.active.gpu.SiLUKernel;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

public class WanEncoder3D {

    public final int outDepth;
    public final int outHeight;
    public final int outWidth;
    public final WanConv3DLayer convIn;
    public final List<WanDownResidualBlock> downBlocks = new ArrayList<>();
    public final WanResidualBlock middle0;
    public final WanAttentionBlock middle1;
    public final WanResidualBlock middle2;
    public final WanRMSNorm3D headNorm;
    public final WanConv3DLayer headConv;

    private final SiLUKernel silu;

    public WanEncoder3D(int frames, int height, int width, Network network) {
        int depth = frames;
        int h = height;
        int w = width;
        int[] dims = new int[] {160, 160, 320, 640, 640};
        boolean[] temporal = new boolean[] {false, true, true, false};

        convIn = WanConv3DLayer.causal3x3(12, dims[0], depth, h, w, network);
        int channels = dims[0];
        for (int i = 0; i < 4; i++) {
            boolean downsample = i != 3;
            WanDownResidualBlock block = new WanDownResidualBlock(channels, dims[i + 1],
                    depth, h, w, 2, temporal[i], downsample, network);
            downBlocks.add(block);
            channels = dims[i + 1];
            depth = block.outDepth;
            h = block.outHeight;
            w = block.outWidth;
        }

        middle0 = new WanResidualBlock(channels, channels, depth, h, w, network);
        middle1 = new WanAttentionBlock(channels, depth, h, w, network);
        middle2 = new WanResidualBlock(channels, channels, depth, h, w, network);
        headNorm = new WanRMSNorm3D(channels, depth, h, w, network);
        headConv = WanConv3DLayer.causal3x3(channels, 96, depth, h, w, network);
        silu = new SiLUKernel(network.cudaManager);

        outDepth = depth;
        outHeight = h;
        outWidth = w;
    }

    public Tensor forward(Tensor input) {
        Tensor convInputOutput = WanVAEUtils.cache("stage_a", input.number,
                convIn.oChannel * convIn.outDepth, convIn.oHeight, convIn.oWidth);
        convIn.forward(input, convInputOutput);
        Tensor x = convIn.getOutput();
        for (int i = 0; i < downBlocks.size(); i++) {
            WanDownResidualBlock block = downBlocks.get(i);
            Tensor next = block.forward(x);
            if (i == 0) {
                convIn.releaseOutput();
            } else {
                downBlocks.get(i - 1).releaseOutput();
            }
            x = next;
        }
        x = middle0.forward(x, WanVAEUtils.nextStage(x, x.shape()));
        downBlocks.get(downBlocks.size() - 1).releaseOutput();
        x = middle1.forward(x, WanVAEUtils.nextStage(x, x.shape()));
        middle0.releaseOutput();
        x = middle2.forward(x, WanVAEUtils.nextStage(x, x.shape()));
        middle1.releaseOutput();
        Tensor active = WanVAEUtils.cache("head_active", x.shape());
        x = headNorm.forward(x, active);
        middle2.releaseOutput();
        silu.forward(x, x);
        Tensor encoderOutput = WanVAEUtils.cache("encoder_output", active.number,
                headConv.oChannel * headConv.outDepth, headConv.oHeight,
                headConv.oWidth);
        headConv.forward(active, encoderOutput);
        return headConv.getOutput();
    }

    public void registerState(Map<String, Tensor> state, String prefix) {
        convIn.registerState(state, prefix + ".conv1");
        for (int i = 0; i < downBlocks.size(); i++) {
            downBlocks.get(i).registerState(state, prefix + ".downsamples." + i);
        }
        middle0.registerState(state, prefix + ".middle.0");
        middle1.registerState(state, prefix + ".middle.1");
        middle2.registerState(state, prefix + ".middle.2");
        headNorm.registerState(state, prefix + ".head.0");
        headConv.registerState(state, prefix + ".head.2");
    }

    public void releaseOutput() {
        headConv.releaseOutput();
    }
}
