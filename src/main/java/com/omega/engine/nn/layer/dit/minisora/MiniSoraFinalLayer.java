package com.omega.engine.nn.layer.dit.minisora;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.engine.nn.layer.FullyLayer;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.active.SiLULayer;
import com.omega.engine.nn.layer.normalization.BNType;
import com.omega.engine.nn.layer.normalization.LNLayer;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

/** OmegaDiT-style final AdaLN and spatial unpatchification for MiniSora. */
public class MiniSoraFinalLayer extends Layer {

    private final int inChannels;
    private final int hiddenSize;
    private final int patchSize;
    private int batchSize;
    private int frames;
    private int gridHeight;
    private int gridWidth;
    private int tokens;

    public final LNLayer norm;
    public final SiLULayer modulationAct;
    public final FullyLayer shiftLinear;
    public final FullyLayer scaleLinear;
    public final FullyLayer projection;

    private Tensor shift;
    private Tensor scale;
    private Tensor modulated;
    private Tensor patchDelta;
    private Tensor dShift;
    private Tensor dScale;
    private Tensor dNorm;

    public MiniSoraFinalLayer(int inChannels, int hiddenSize, int patchSize,
                              Network network) {
        this.network = network;
        this.inChannels = inChannels;
        this.hiddenSize = hiddenSize;
        this.patchSize = patchSize;
        this.norm = new LNLayer(1, 1, hiddenSize, false, BNType.fully_bn, network);
        this.modulationAct = new SiLULayer(network);
        this.shiftLinear = new FullyLayer(hiddenSize, hiddenSize, true, network);
        this.scaleLinear = new FullyLayer(hiddenSize, hiddenSize, true, network);
        shiftLinear.weight.clearGPU();
        shiftLinear.bias.clearGPU();
        scaleLinear.weight.clearGPU();
        scaleLinear.bias.clearGPU();
        this.projection = new FullyLayer(hiddenSize,
                inChannels * patchSize * patchSize, true, network);
        projection.weight.clearGPU();
        projection.bias.clearGPU();
        this.oChannel = inChannels;
    }

    @Override public void init() { }

    public void init(Tensor input, Tensor timeEmbedding, int frames,
                     int gridHeight, int gridWidth) {
        this.number = input.number;
        this.batchSize = timeEmbedding.number;
        this.frames = frames;
        this.gridHeight = gridHeight;
        this.gridWidth = gridWidth;
        this.tokens = frames * gridHeight * gridWidth;
        if (number != batchSize * tokens) {
            throw new IllegalArgumentException("MiniSora final token count mismatch.");
        }
        if (shift == null || shift.number != batchSize) {
            shift = Tensor.createGPUTensor(shift, batchSize, 1, 1,
                    hiddenSize, true);
            scale = Tensor.createGPUTensor(scale, batchSize, 1, 1,
                    hiddenSize, true);
        }
        if (modulated == null || modulated.number != number) {
            modulated = Tensor.createGPUTensor(modulated, number, 1, 1,
                    hiddenSize, true);
        }
        if (output == null || output.number != batchSize
                || output.channel != inChannels * frames) {
            output = Tensor.createGPUTensor(output, batchSize,
                    inChannels * frames, gridHeight * patchSize,
                    gridWidth * patchSize, true);
        }
    }

    @Override
    public void initBack() {
        if (patchDelta == null || patchDelta.number != number) {
            patchDelta = Tensor.createGPUTensor(patchDelta, number, 1, 1,
                    inChannels * patchSize * patchSize, true);
            dNorm = Tensor.createGPUTensor(dNorm, number, 1, 1,
                    hiddenSize, true);
        }
        if (dShift == null || dShift.number != batchSize) {
            dShift = Tensor.createGPUTensor(dShift, batchSize, 1, 1,
                    hiddenSize, true);
            dScale = Tensor.createGPUTensor(dScale, batchSize, 1, 1,
                    hiddenSize, true);
        }
    }

    @Override public void initParam() { }
    @Override public void output() { }

    public void output(Tensor timeEmbedding) {
        modulationAct.forward(timeEmbedding);
        shiftLinear.forward(modulationAct.getOutput());
        scaleLinear.forward(modulationAct.getOutput());
        shiftLinear.getOutput().copyGPU(shift);
        scaleLinear.getOutput().copyGPU(scale);
        norm.forward(input);
        Tensor_OP().add(scale, 1.0f, scale);
        Tensor_OP().mul(norm.getOutput(), scale, modulated,
                batchSize, tokens, 1, hiddenSize, 1);
        Tensor_OP().addAxis(modulated, shift, modulated,
                batchSize, tokens, 1, hiddenSize, 1);
        projection.forward(modulated);

        Tensor_OP().permute(projection.getOutput(), output,
                new int[]{batchSize, frames, gridHeight, gridWidth,
                        inChannels, 1, patchSize, patchSize},
                new int[]{batchSize, inChannels, frames, 1,
                        gridHeight, patchSize, gridWidth, patchSize},
                new int[]{0, 4, 1, 5, 2, 6, 3, 7});
    }

    @Override public Tensor getOutput() { return output; }
    @Override public void diff() { }

    public void diff(Tensor delta) {
        initBack();
        setDelta(delta);
        Tensor_OP().permute(delta, patchDelta,
                new int[]{batchSize, inChannels, frames, 1,
                        gridHeight, patchSize, gridWidth, patchSize},
                new int[]{batchSize, frames, gridHeight, gridWidth,
                        inChannels, 1, patchSize, patchSize},
                new int[]{0, 2, 4, 6, 1, 3, 5, 7});
        projection.back(patchDelta);
        Tensor_OP().addAxisBack(dShift, projection.diff,
                batchSize, tokens, 1, hiddenSize, 1);
        Tensor_OP().mul_right_back(norm.getOutput(), projection.diff, dScale,
                batchSize, tokens, 1, hiddenSize, 1);
        Tensor_OP().mul_left_back(scale, projection.diff, dNorm,
                batchSize, tokens, 1, hiddenSize, 1);
        norm.back(dNorm);
        shiftLinear.back(dShift);
        scaleLinear.back(dScale);
        Tensor_OP().add(shiftLinear.diff, scaleLinear.diff, shiftLinear.diff);
        modulationAct.back(shiftLinear.diff);
        diff = norm.diff;
    }

    public Tensor getTimeEmbeddingDiff() { return modulationAct.diff; }

    public void forward(Tensor input, Tensor timeEmbedding, int frames,
                        int gridHeight, int gridWidth) {
        setInput(input);
        init(input, timeEmbedding, frames, gridHeight, gridWidth);
        output(timeEmbedding);
    }

    @Override public void forward() { }
    @Override public void forward(Tensor input) { }
    @Override public void back() { diff(delta); }
    @Override public void back(Tensor delta) { diff(delta); }

    @Override
    public void update() {
        norm.update();
        shiftLinear.update();
        scaleLinear.update();
        projection.update();
    }

    @Override
    public void accGrad(float scale) {
        norm.accGrad(scale);
        shiftLinear.accGrad(scale);
        scaleLinear.accGrad(scale);
        projection.accGrad(scale);
    }

    public void saveModel(RandomAccessFile outputStream) throws IOException {
        norm.saveModel(outputStream);
        shiftLinear.saveModel(outputStream);
        scaleLinear.saveModel(outputStream);
        projection.saveModel(outputStream);
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
        norm.loadModel(inputStream, 1, 1, hiddenSize, BNType.fully_bn);
        shiftLinear.loadModel(inputStream);
        scaleLinear.loadModel(inputStream);
        projection.loadModel(inputStream);
    }

    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.mlp; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public void backTemp() { }
}
