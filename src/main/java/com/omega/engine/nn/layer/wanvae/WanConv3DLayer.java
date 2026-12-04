package com.omega.engine.nn.layer.wanvae;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.Map;

import com.omega.engine.gpu.PaddingKernel;
import com.omega.engine.gpu.cudnn.Conv3DCudnnKernel;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.gpu.BiasKernel;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.utils.ModelUtils;
import com.omega.engine.tensor.Tensor;

/** Inference-only 3D convolution with explicit asymmetric padding and strides. */
public class WanConv3DLayer extends Layer {

    public final int depth;
    public final int outDepth;
    public final int kernelDepth;
    public final int kernelHeight;
    public final int kernelWidth;
    public final int strideDepth;
    public final int strideHeight;
    public final int strideWidth;
    private final int[] padding;

    private final int paddedDepth;
    private final int paddedHeight;
    private final int paddedWidth;

    private PaddingKernel paddingKernel;
    private BiasKernel biasKernel;
    private Conv3DCudnnKernel convKernel;
    private Tensor paddedInput;

    public WanConv3DLayer(int inChannels, int outChannels, int depth, int height,
            int width, int kernelDepth, int kernelHeight, int kernelWidth,
            int[] padding, int[] stride, boolean hasBias, Network network) {
        if (padding.length != 6 || stride.length != 3) {
            throw new IllegalArgumentException("WanConv3D padding must have 6 values and stride 3 values.");
        }
        this.network = network;
        this.channel = inChannels;
        this.oChannel = outChannels;
        this.depth = depth;
        this.height = height;
        this.width = width;
        this.kernelDepth = kernelDepth;
        this.kernelHeight = kernelHeight;
        this.kernelWidth = kernelWidth;
        this.padding = padding.clone();
        this.strideDepth = stride[0];
        this.strideHeight = stride[1];
        this.strideWidth = stride[2];
        this.paddedDepth = depth + padding[4] + padding[5];
        this.paddedHeight = height + padding[2] + padding[3];
        this.paddedWidth = width + padding[0] + padding[1];
        this.outDepth = (paddedDepth - kernelDepth) / strideDepth + 1;
        this.oHeight = (paddedHeight - kernelHeight) / strideHeight + 1;
        this.oWidth = (paddedWidth - kernelWidth) / strideWidth + 1;
        this.hasBias = hasBias;
        this.hasParams = true;
        initParam();
    }

    public static WanConv3DLayer causal3x3(int inChannels, int outChannels, int depth,
            int height, int width, Network network) {
        return new WanConv3DLayer(inChannels, outChannels, depth, height, width, 3, 3, 3,
                new int[] {1, 1, 1, 1, 2, 0}, new int[] {1, 1, 1}, true, network);
    }

    public static WanConv3DLayer pointwise(int inChannels, int outChannels, int depth,
            int height, int width, Network network) {
        return new WanConv3DLayer(inChannels, outChannels, depth, height, width, 1, 1, 1,
                new int[] {0, 0, 0, 0, 0, 0}, new int[] {1, 1, 1}, true, network);
    }

    public static WanConv3DLayer causalTimeExpand(int channels, int depth, int height,
            int width, Network network) {
        return new WanConv3DLayer(channels, channels * 2, depth, height, width, 3, 1, 1,
                new int[] {0, 0, 0, 0, 2, 0}, new int[] {1, 1, 1}, true, network);
    }

    public static WanConv3DLayer timeDownsample(int channels, int depth, int height,
            int width, Network network) {
        return new WanConv3DLayer(channels, channels, depth, height, width, 3, 1, 1,
                new int[] {0, 0, 0, 0, 0, 0}, new int[] {2, 1, 1}, true, network);
    }

    @Override
    public void initParam() {
        weight = new Tensor(oChannel, channel * kernelDepth, kernelHeight, kernelWidth,
                true, true);
        if (hasBias) {
            bias = new Tensor(1, 1, 1, oChannel, true, true);
        }
    }

    @Override
    public void init() {
        init(input);
    }

    private boolean hasPadding() {
        for (int value : padding) {
            if (value != 0) return true;
        }
        return false;
    }

    public void init(Tensor value) {
        init(value, null);
    }

    private void init(Tensor value, Tensor outputBuffer) {
        number = value.number;
        if (value.channel != channel * depth || value.height != height || value.width != width) {
            throw new IllegalArgumentException("WanConv3D expected [N," + (channel * depth)
                    + "," + height + "," + width + "], actual=" + value.shape());
        }
        if (paddingKernel == null) paddingKernel = new PaddingKernel(cuda());
        if (biasKernel == null && hasBias) biasKernel = new BiasKernel(cuda());
        if (convKernel == null) {
            convKernel = new Conv3DCudnnKernel(network, channel, paddedDepth, paddedHeight,
                    paddedWidth, oChannel, kernelDepth, kernelHeight, kernelWidth, 1, 0,
                    cuda(), true);
        }
        if (hasPadding()) {
            paddedInput = WanVAEUtils.cache("conv3d_padding", number,
                    channel * paddedDepth, paddedHeight, paddedWidth);
        }
        if (outputBuffer == null) {
            output = Tensor.createGPUTensor(output, number, oChannel * outDepth, oHeight,
                    oWidth, true);
        } else {
            int required = number * oChannel * outDepth * oHeight * oWidth;
            if (outputBuffer.gpuLength < required) {
                throw new IllegalArgumentException("WanConv3D output buffer is too small.");
            }
            output = outputBuffer.viewOrg(number, oChannel * outDepth, oHeight, oWidth);
        }
    }

    @Override
    public void output() {
        Tensor source = input;
        if (hasPadding()) {
            paddingKernel.padding3d(input, paddedInput, depth, padding, 0.0f);
            source = paddedInput;
        }
        convKernel.conv(source, weight, output, new int[] {0, 0, 0},
                new int[] {strideDepth, strideHeight, strideWidth});
        if (hasBias) biasKernel.addConvBiasFast(output, bias, oChannel, outDepth);
    }

    @Override
    public void forward(Tensor input) {
        setInput(input);
        init(input);
        output();
    }

    public void forward(Tensor input, Tensor outputBuffer) {
        setInput(input);
        init(input, outputBuffer);
        output();
    }

    public void registerState(Map<String, Tensor> state, String prefix) {
        state.put(prefix + ".weight", weight);
        if (hasBias) state.put(prefix + ".bias", bias);
    }

    public void releaseOutput() {
        WanVAEUtils.release(output);
    }

    public void saveModel(RandomAccessFile outputStream) throws IOException {
        ModelUtils.saveParams(outputStream, weight);
        if (hasBias) ModelUtils.saveParams(outputStream, bias);
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
        ModelUtils.loadParams(inputStream, weight);
        if (hasBias) ModelUtils.loadParams(inputStream, bias);
    }

    @Override public void initBack() { }
    @Override public void diff() { }
    @Override public void back() { }
    @Override public void back(Tensor delta) { }
    @Override public void backTemp() { }
    @Override public void update() { }
    @Override public void accGrad(float scale) { }
    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.conv; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public Tensor getOutput() { return output; }
    @Override public void forward() { forward(input); }
}
