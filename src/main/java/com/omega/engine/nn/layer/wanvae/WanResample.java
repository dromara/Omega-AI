package com.omega.engine.nn.layer.wanvae;

import java.util.Map;

import com.omega.engine.gpu.PaddingKernel;
import com.omega.engine.nn.layer.ConvolutionLayer;
import com.omega.engine.nn.layer.wanvae.kernel.WanVAEKernel;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

public class WanResample {

    public enum Mode {
        UPSAMPLE_2D, UPSAMPLE_3D, DOWNSAMPLE_2D, DOWNSAMPLE_3D
    }

    public final int outDepth;
    public final int outHeight;
    public final int outWidth;
    public final ConvolutionLayer spatialConv;
    public final WanConv3DLayer timeConv;

    private final int channels;
    private final int depth;
    private final int height;
    private final int width;
    private final Mode mode;
    private final WanVAEKernel kernel;
    private final PaddingKernel paddingKernel;

    private Tensor btchw;
    private Tensor spatialInput;
    private Tensor spatialOutput5d;
    private Tensor temporalConvInput;
    private Tensor temporalOutput;

    public WanResample(int channels, int depth, int height, int width, Mode mode,
            Network network) {
        this.channels = channels;
        this.depth = depth;
        this.height = height;
        this.width = width;
        this.mode = mode;
        this.kernel = new WanVAEKernel(network.cudaManager);
        this.paddingKernel = new PaddingKernel(network.cudaManager);
        boolean up = mode == Mode.UPSAMPLE_2D || mode == Mode.UPSAMPLE_3D;
        boolean temporal = mode == Mode.UPSAMPLE_3D || mode == Mode.DOWNSAMPLE_3D;
        this.outDepth = temporal
                ? (up ? depth * 2 - 1 : (depth + 1) / 2)
                : depth;
        this.outHeight = up ? height * 2 : height / 2;
        this.outWidth = up ? width * 2 : width / 2;
        if (up) {
            spatialConv = new ConvolutionLayer(channels, channels, width * 2, height * 2,
                    3, 3, 1, 1, true, network);
        } else {
            spatialConv = new ConvolutionLayer(channels, channels, width + 1, height + 1,
                    3, 3, 0, 2, true, network);
        }
        spatialConv.weight.data = null;
        spatialConv.bias.data = null;
        if (mode == Mode.UPSAMPLE_3D) {
            timeConv = WanConv3DLayer.causalTimeExpand(channels, depth, height, width,
                    network);
        } else if (mode == Mode.DOWNSAMPLE_3D) {
            timeConv = WanConv3DLayer.timeDownsample(channels, depth, height / 2, width / 2,
                    network);
        } else {
            timeConv = null;
        }
    }

    public Tensor forward(Tensor input) {
        Tensor x = input;
        int currentDepth = depth;
        int currentHeight = height;
        int currentWidth = width;

        if (mode == Mode.UPSAMPLE_3D) {
            // The official chunked decoder does not feed the first latent frame into
            // time_conv. Zeroing it makes this full-sequence path exactly equivalent:
            // frame 0 is passed through, while frames 1..T-1 start a new causal stream.
            temporalConvInput = WanVAEUtils.cache("resample_a", x.shape());
            kernel.zeroFirstFrame(x, temporalConvInput, channels, depth, height, width);
            Tensor timeConvOutput = WanVAEUtils.cache("resample_b", input.number,
                    timeConv.oChannel * timeConv.outDepth, timeConv.oHeight,
                    timeConv.oWidth);
            timeConv.forward(temporalConvInput, timeConvOutput);
            temporalOutput = WanVAEUtils.cache("resample_c", input.number,
                    channels * outDepth, height, width);
            kernel.timeUpsampleSpecial(x, timeConvOutput, temporalOutput, channels,
                    depth, height, width);
            x = temporalOutput;
            currentDepth = outDepth;
        }

        btchw = WanVAEUtils.cache("resample_a", input.number * currentDepth, channels,
                currentHeight, currentWidth);
        kernel.ncthwToBtchw(x, btchw, channels, currentDepth, currentHeight, currentWidth);

        if (mode == Mode.UPSAMPLE_2D || mode == Mode.UPSAMPLE_3D) {
            spatialInput = WanVAEUtils.cache("resample_b", btchw.number, channels,
                    currentHeight * 2, currentWidth * 2);
            kernel.spatialNearest2x(btchw, spatialInput, channels, currentHeight,
                    currentWidth);
        } else {
            spatialInput = WanVAEUtils.cache("resample_b", btchw.number, channels,
                    currentHeight + 1, currentWidth + 1);
            paddingKernel.padding2d(btchw, spatialInput, new int[] {0, 1, 0, 1}, 0.0f);
        }
        Tensor spatialConvOutput = WanVAEUtils.cache("resample_a", spatialInput.number,
                channels, outHeight, outWidth);
        spatialConv.forward(spatialInput, spatialConvOutput);
        int spatialDepth = currentDepth;
        spatialOutput5d = WanVAEUtils.cache("resample_b", input.number,
                channels * spatialDepth, outHeight, outWidth);
        kernel.btchwToNcthw(spatialConvOutput, spatialOutput5d, input.number,
                channels, spatialDepth, outHeight, outWidth);

        if (mode == Mode.DOWNSAMPLE_3D) {
            Tensor timeConvOutput = WanVAEUtils.cache("resample_a", input.number,
                    timeConv.oChannel * timeConv.outDepth, timeConv.oHeight,
                    timeConv.oWidth);
            timeConv.forward(spatialOutput5d, timeConvOutput);
            temporalOutput = WanVAEUtils.cache("resample_c", input.number,
                    channels * outDepth, outHeight, outWidth);
            kernel.timeDownsampleSpecial(spatialOutput5d, timeConvOutput,
                    temporalOutput, channels, depth, outHeight, outWidth);
            return temporalOutput;
        }
        return spatialOutput5d;
    }

    public void registerState(Map<String, Tensor> state, String prefix) {
        state.put(prefix + ".resample.1.weight", spatialConv.weight);
        state.put(prefix + ".resample.1.bias", spatialConv.bias);
        if (timeConv != null) timeConv.registerState(state, prefix + ".time_conv");
    }

    public void releaseOutput() {
        // Shared workspace; the parent block owns the final copied result.
    }
}
