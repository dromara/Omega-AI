package com.omega.engine.nn.layer.wanvae;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

public class WanUpResidualBlock {

    public final int outDepth;
    public final int outHeight;
    public final int outWidth;
    public final List<WanResidualBlock> residuals = new ArrayList<>();
    public final WanResample resample;
    public final WanDupUp3D shortcut;

    private final Network network;
    private Tensor output;

    public WanUpResidualBlock(int inChannels, int outChannels, int depth, int height,
            int width, int count, boolean temporalUpsample, boolean upsample,
            Network network) {
        this.network = network;
        int currentChannels = inChannels;
        for (int i = 0; i < count; i++) {
            residuals.add(new WanResidualBlock(currentChannels, outChannels, depth, height,
                    width, network));
            currentChannels = outChannels;
        }
        if (upsample) {
            resample = new WanResample(outChannels, depth, height, width,
                    temporalUpsample ? WanResample.Mode.UPSAMPLE_3D
                            : WanResample.Mode.UPSAMPLE_2D,
                    network);
            shortcut = new WanDupUp3D(inChannels, outChannels, depth, height, width,
                    temporalUpsample ? 2 : 1, 2, network);
            outDepth = resample.outDepth;
            outHeight = resample.outHeight;
            outWidth = resample.outWidth;
        } else {
            resample = null;
            shortcut = null;
            outDepth = depth;
            outHeight = height;
            outWidth = width;
        }
    }

    public Tensor forward(Tensor input) {
        Tensor shortcutValue = shortcut == null ? null : shortcut.forward(input);
        Tensor x = input;
        WanResidualBlock previous = null;
        for (WanResidualBlock block : residuals) {
            Tensor target = WanVAEUtils.nextStage(x, input.number,
                    block.conv2.oChannel * block.conv2.outDepth,
                    block.conv2.oHeight, block.conv2.oWidth);
            x = block.forward(x, target);
            if (previous != null) previous.releaseOutput();
            previous = block;
        }
        if (resample != null) {
            x = resample.forward(x);
            if (previous != null) previous.releaseOutput();
        }
        if (shortcut == null) {
            output = x;
            return x;
        }
        output = WanVAEUtils.nextStage(x, x.shape());
        network.tensorOP.add(x, shortcutValue, output);
        resample.releaseOutput();
        shortcut.releaseOutput();
        return output;
    }

    public void registerState(Map<String, Tensor> state, String prefix) {
        int index = 0;
        for (WanResidualBlock block : residuals) {
            block.registerState(state, prefix + ".upsamples." + index++);
        }
        if (resample != null) resample.registerState(state, prefix + ".upsamples." + index);
    }

    public void releaseOutput() {
        // Shared stage workspace; the next block selects the other stage.
    }
}
