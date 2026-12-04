package com.omega.engine.nn.layer.dit.minisora;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.common.utils.RandomUtils;
import com.omega.engine.nn.layer.FullyLayer;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.active.GeluLayer;
import com.omega.engine.nn.layer.dit.kernel.ContextMaskKernel;
import com.omega.engine.nn.layer.normalization.BNType;
import com.omega.engine.nn.layer.normalization.RMSLayer;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.utils.ModelUtils;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterFactory;

/** RMSNorm -> Linear -> GELU(tanh) -> Linear text projector. */
public class MiniSoraTextProjection extends Layer {

    private final int textDim;
    private final int hiddenSize;
    public final RMSLayer norm;
    public final FullyLayer linear1;
    public final GeluLayer gelu;
    public final FullyLayer linear2;
    private final ContextMaskKernel maskKernel;
    private Tensor mask;
    private Tensor maskedInput;

    public MiniSoraTextProjection(int textDim, int hiddenSize, Network network) {
        this.network = network;
        this.hasBias = false;
        this.setUpdater(UpdaterFactory.create(network));
        this.textDim = textDim;
        this.hiddenSize = hiddenSize;
        this.width = textDim;
        this.oWidth = hiddenSize;
        this.norm = new RMSLayer(1, 1, textDim, true, BNType.fully_bn, network);
        this.linear1 = new FullyLayer(textDim, hiddenSize, true, network);
        this.gelu = new GeluLayer(network);
        this.linear2 = new FullyLayer(hiddenSize, hiddenSize, true, network);
        this.maskKernel = new ContextMaskKernel(cuda());
        this.weight = new Tensor(1, 1, 1, textDim,
                RandomUtils.normal_(textDim, 0.0f, 0.02f), true);
        network.paramLayers.add(this);
        RandomUtils.xavier_uniform(linear1.weight, 1, textDim, hiddenSize);
        RandomUtils.xavier_uniform(linear2.weight, 1, hiddenSize, hiddenSize);
        linear1.bias.clearGPU();
        linear2.bias.clearGPU();
    }

    @Override public void init() { init(input, mask); }

    private void init(Tensor input, Tensor mask) {
        this.number = input.number;
        if (mask == null || mask.dataLength != input.number) {
            throw new IllegalArgumentException("T5 mask must contain one value per text token.");
        }
        this.mask = mask;
        if (maskedInput == null || maskedInput.number != input.number) {
            maskedInput = Tensor.createGPUTensor(maskedInput,
                    input.shape(), true);
        }
    }

    @Override
    public void initBack() {
        if (diff == null || diff.number != input.number) {
            diff = Tensor.createGPUTensor(diff, input.shape(), true);
        }
        if (diffW == null) {
            diffW = Tensor.createGPUTensor(diffW, weight.shape(), true);
        }
    }
    @Override public void initParam() { }

    @Override
    public void output() {
        maskKernel.forward(input, mask, weight, maskedInput);
        norm.forward(maskedInput);
        linear1.forward(norm.getOutput());
        gelu.forward(linear1.getOutput());
        linear2.forward(gelu.getOutput());
        output = linear2.getOutput();
    }

    @Override public Tensor getOutput() { return output; }

    @Override
    public void diff() {
        linear2.back(delta);
        gelu.back(linear2.diff);
        linear1.back(gelu.diff);
        norm.back(linear1.diff);
        maskKernel.backward(norm.diff, mask, diff, diffW);
    }

    @Override public void forward() { setInput(); init(); output(); }
    @Override public void forward(Tensor input) {
        throw new UnsupportedOperationException("T5 mask required.");
    }
    public void forward(Tensor input, Tensor mask) {
        setInput(input);
        init(input, mask);
        output();
    }
    @Override public void back() { initBack(); setDelta(); diff(); }
    @Override public void back(Tensor delta) { initBack(); setDelta(delta); diff(); }

    @Override
    public void update() {
        if (!freeze) {
            if (accDW != null) accDW.copy(diffW);
            updater.update(this);
            clearAccGrad();
        }
        norm.update();
        linear1.update();
        linear2.update();
    }

    @Override
    public void accGrad(float scale) {
        if (accDW == null) {
            accDW = diffW.copyGPU();
        } else {
            network.baseKernel.axpy_gpu(diffW, accDW, accDW.dataLength, scale, 1, 1);
        }
        norm.accGrad(scale);
        linear1.accGrad(scale);
        linear2.accGrad(scale);
    }

    public void saveModel(RandomAccessFile outputStream) throws IOException {
        ModelUtils.saveParams(outputStream, weight);
        norm.saveModel(outputStream);
        linear1.saveModel(outputStream);
        linear2.saveModel(outputStream);
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
        ModelUtils.loadParams(inputStream, weight);
        norm.loadModel(inputStream, 1, 1, textDim, BNType.fully_bn);
        linear1.loadModel(inputStream);
        linear2.loadModel(inputStream);
    }

    public Tensor getMaskToken() { return weight; }
    public Tensor getMaskTokenDiff() { return diffW; }

    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.mlp; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public void backTemp() { }
}
