package com.omega.engine.nn.layer.wanvae;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

public class WanDownResidualBlock {

    public final int outDepth;
    public final int outHeight;
    public final int outWidth;
    public final List<WanResidualBlock> residuals = new ArrayList<>();
    public final WanResample resample;
    public final WanAvgDown3D shortcut;

    private final Network network;
    private Tensor output;

    public WanDownResidualBlock(int inChannels, int outChannels, int depth, int height,
            int width, int count, boolean temporalDownsample, boolean downsample,
            Network network) {
        this.network = network;
        int currentChannels = inChannels;
        for (int i = 0; i < count; i++) {
            residuals.add(new WanResidualBlock(currentChannels, outChannels, depth, height,
                    width, network));
            currentChannels = outChannels;
        }
        if (downsample) {
            resample = new WanResample(outChannels, depth, height, width,
                    temporalDownsample ? WanResample.Mode.DOWNSAMPLE_3D
                            : WanResample.Mode.DOWNSAMPLE_2D,
                    network);
            outDepth = resample.outDepth;
            outHeight = resample.outHeight;
            outWidth = resample.outWidth;
        } else {
            resample = null;
            outDepth = depth;
            outHeight = height;
            outWidth = width;
        }
        shortcut = new WanAvgDown3D(inChannels, outChannels, depth, height, width,
                temporalDownsample ? 2 : 1, downsample ? 2 : 1, network);
    }

    public Tensor forward(Tensor input) {
        Tensor shortcutValue = shortcut.forward(input);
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
        output = WanVAEUtils.nextStage(x, x.shape());
        network.tensorOP.add(x, shortcutValue, output);
        if (resample != null) {
            resample.releaseOutput();
        } else if (previous != null) {
            previous.releaseOutput();
        }
        shortcut.releaseOutput();
        return output;
    }

    public void registerState(Map<String, Tensor> state, String prefix) {
        int index = 0;
        for (WanResidualBlock block : residuals) {
            block.registerState(state, prefix + ".downsamples." + index++);
        }
        if (resample != null) resample.registerState(state, prefix + ".downsamples." + index);
    }

    public void releaseOutput() {
        // Shared stage workspace; the next block selects the other stage.
    }
}
