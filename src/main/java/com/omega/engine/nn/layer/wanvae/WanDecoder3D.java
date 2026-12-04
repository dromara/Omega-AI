package com.omega.engine.nn.layer.wanvae;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import com.omega.engine.nn.layer.active.gpu.SiLUKernel;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

public class WanDecoder3D {

    public final int outDepth;
    public final int outHeight;
    public final int outWidth;
    public final WanConv3DLayer convIn;
    public final WanResidualBlock middle0;
    public final WanAttentionBlock middle1;
    public final WanResidualBlock middle2;
    public final List<WanUpResidualBlock> upBlocks = new ArrayList<>();
    public final WanRMSNorm3D headNorm;
    public final WanConv3DLayer headConv;

    private final SiLUKernel silu;

    public WanDecoder3D(int latentFrames, int latentHeight, int latentWidth,
            Network network) {
        int depth = latentFrames;
        int h = latentHeight;
        int w = latentWidth;
        int[] dims = new int[] {1024, 1024, 1024, 512, 256};
        boolean[] temporal = new boolean[] {true, true, false, false};

        convIn = WanConv3DLayer.causal3x3(48, dims[0], depth, h, w, network);
        middle0 = new WanResidualBlock(dims[0], dims[0], depth, h, w, network);
        middle1 = new WanAttentionBlock(dims[0], depth, h, w, network);
        middle2 = new WanResidualBlock(dims[0], dims[0], depth, h, w, network);

        int channels = dims[0];
        for (int i = 0; i < 4; i++) {
            boolean upsample = i != 3;
            WanUpResidualBlock block = new WanUpResidualBlock(channels, dims[i + 1],
                    depth, h, w, 3, temporal[i], upsample, network);
            upBlocks.add(block);
            channels = dims[i + 1];
            depth = block.outDepth;
            h = block.outHeight;
            w = block.outWidth;
        }

        headNorm = new WanRMSNorm3D(channels, depth, h, w, network);
        headConv = WanConv3DLayer.causal3x3(channels, 12, depth, h, w, network);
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
        x = middle0.forward(x, WanVAEUtils.nextStage(x, x.shape()));
        convIn.releaseOutput();
        x = middle1.forward(x, WanVAEUtils.nextStage(x, x.shape()));
        middle0.releaseOutput();
        x = middle2.forward(x, WanVAEUtils.nextStage(x, x.shape()));
        middle1.releaseOutput();
        for (int i = 0; i < upBlocks.size(); i++) {
            WanUpResidualBlock block = upBlocks.get(i);
            Tensor next = block.forward(x);
            if (i == 0) {
                middle2.releaseOutput();
            } else {
                upBlocks.get(i - 1).releaseOutput();
            }
            x = next;
        }
        Tensor active = WanVAEUtils.cache("head_active", x.shape());
        x = headNorm.forward(x, active);
        upBlocks.get(upBlocks.size() - 1).releaseOutput();
        silu.forward(x, x);
        Tensor decoderOutput = WanVAEUtils.cache("decoder_output", active.number,
                headConv.oChannel * headConv.outDepth, headConv.oHeight,
                headConv.oWidth);
        headConv.forward(active, decoderOutput);
        return headConv.getOutput();
    }

    public void registerState(Map<String, Tensor> state, String prefix) {
        convIn.registerState(state, prefix + ".conv1");
        middle0.registerState(state, prefix + ".middle.0");
        middle1.registerState(state, prefix + ".middle.1");
        middle2.registerState(state, prefix + ".middle.2");
        for (int i = 0; i < upBlocks.size(); i++) {
            upBlocks.get(i).registerState(state, prefix + ".upsamples." + i);
        }
        headNorm.registerState(state, prefix + ".head.0");
        headConv.registerState(state, prefix + ".head.2");
    }

    public void releaseOutput() {
        headConv.releaseOutput();
    }
}
