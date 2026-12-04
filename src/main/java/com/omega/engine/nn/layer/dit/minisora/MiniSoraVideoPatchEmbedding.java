package com.omega.engine.nn.layer.dit.minisora;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.common.utils.RandomUtils;
import com.omega.engine.nn.layer.ConvolutionLayer;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

/** Patchifies [B,C*T,H,W] independently per frame with a spatial patch. */
public class MiniSoraVideoPatchEmbedding extends Layer {

    private final int inChannels;
    private final int embedDim;
    private final int patchSize;
    private int frames;
    private int gridHeight;
    private int gridWidth;

    public final ConvolutionLayer projection;
    private Tensor frameInput;
    private Tensor convolutionDelta;

    public MiniSoraVideoPatchEmbedding(int inChannels, int height, int width,
                                       int embedDim, int patchSize, Network network) {
        this.network = network;
        this.inChannels = inChannels;
        this.channel = inChannels;
        this.height = height;
        this.width = width;
        this.embedDim = embedDim;
        this.patchSize = patchSize;
        this.gridHeight = height / patchSize;
        this.gridWidth = width / patchSize;
        this.oChannel = 1;
        this.oHeight = 1;
        this.oWidth = embedDim;
        this.projection = new ConvolutionLayer(inChannels, embedDim, width, height,
                patchSize, patchSize, 0, patchSize, true, network);
        this.projection.PROPAGATE_DOWN = true;
        RandomUtils.xavier_uniform(projection.weight, 1,
                inChannels * patchSize * patchSize, embedDim);
        if (projection.bias != null) {
            projection.bias.clearGPU();
        }
    }

    @Override public void init() { init(input); }

    public void init(Tensor input) {
        if (input.channel % inChannels != 0 || input.height != height || input.width != width) {
            throw new IllegalArgumentException("Expected latent [B, C*T, H, W].");
        }
        this.number = input.number;
        this.frames = input.channel / inChannels;
        int tokens = frames * gridHeight * gridWidth;
        if (frameInput == null || frameInput.number != number * frames) {
            frameInput = Tensor.createGPUTensor(frameInput, number * frames,
                    inChannels, height, width, true);
            output = Tensor.createGPUTensor(output, number * tokens,
                    1, 1, embedDim, true);
        }
    }

    @Override public void initBack() {
        if (convolutionDelta == null
                || convolutionDelta.number != number * frames) {
            convolutionDelta = Tensor.createGPUTensor(convolutionDelta,
                    number * frames, embedDim, gridHeight, gridWidth, true);
            diff = Tensor.createGPUTensor(diff, number,
                    inChannels * frames, height, width, true);
        }
    }

    @Override public void initParam() { }

    @Override
    public void output() {
        Tensor_OP().permute(input, frameInput,
                new int[]{number, inChannels, frames, height, width},
                new int[]{number, frames, inChannels, height, width},
                new int[]{0, 2, 1, 3, 4});
        projection.forward(frameInput);
        Tensor_OP().permute(projection.getOutput(), output,
                new int[]{number, frames, embedDim, gridHeight * gridWidth},
                new int[]{number, frames, gridHeight * gridWidth, embedDim},
                new int[]{0, 1, 3, 2});
    }

    @Override public Tensor getOutput() { return output; }

    @Override
    public void diff() {
        Tensor_OP().permute(delta, convolutionDelta,
                new int[]{number, frames, gridHeight * gridWidth, embedDim},
                new int[]{number, frames, embedDim, gridHeight * gridWidth},
                new int[]{0, 1, 3, 2});
        projection.back(convolutionDelta);
        Tensor_OP().permute(projection.diff, diff,
                new int[]{number, frames, inChannels, height, width},
                new int[]{number, inChannels, frames, height, width},
                new int[]{0, 2, 1, 3, 4});
    }

    @Override public void forward() { setInput(); init(input); output(); }
    @Override public void forward(Tensor input) { setInput(input); init(input); output(); }
    @Override public void back() { initBack(); setDelta(); diff(); }
    @Override public void back(Tensor delta) { initBack(); setDelta(delta); diff(); }
    @Override public void update() { projection.update(); }
    @Override public void accGrad(float scale) { projection.accGrad(scale); }
    public void saveModel(RandomAccessFile outputStream) throws IOException { projection.saveModel(outputStream); }
    public void loadModel(RandomAccessFile inputStream) throws IOException { projection.loadModel(inputStream); }

    public int getFrames() { return frames; }
    public int getTokens() { return frames * gridHeight * gridWidth; }
    public int getGridHeight() { return gridHeight; }
    public int getGridWidth() { return gridWidth; }

    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.clip_vision_embedding; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public void backTemp() { }
}
