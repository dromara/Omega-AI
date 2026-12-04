package com.omega.engine.nn.layer.dit.minisora;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.common.utils.RandomUtils;
import com.omega.engine.nn.layer.FullyLayer;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.active.SiLULayer;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterFactory;

/** MiniSora-owned SwiGLU feed-forward layer with dynamic token support. */
public class MiniSoraSwiGLUFFN extends Layer {

    private final int hiddenSize;
    private final SiLULayer activation;
    public final FullyLayer w12;
    public final FullyLayer w3;

    private Tensor gate;
    private Tensor value;
    private Tensor product;

    public MiniSoraSwiGLUFFN(int inputSize, int hiddenSize, int outputSize,
                            boolean bias, Network network) {
        this.network = network;
        this.hiddenSize = hiddenSize;
        this.width = inputSize;
        this.oWidth = outputSize;
        this.setUpdater(UpdaterFactory.create(network));
        this.activation = new SiLULayer(network);
        this.w12 = new FullyLayer(inputSize, hiddenSize * 2, bias, network);
        this.w3 = new FullyLayer(hiddenSize, outputSize, bias, network);
        RandomUtils.xavier_uniform(w12.weight, 1, inputSize, hiddenSize * 2);
        RandomUtils.xavier_uniform(w3.weight, 1, hiddenSize, outputSize);
        if (w12.bias != null) w12.bias.clearGPU();
        if (w3.bias != null) w3.bias.clearGPU();
    }

    @Override public void init() { init(input); }

    private void init(Tensor value) {
        number = value.number;
        if (gate == null || gate.number != number) {
            gate = Tensor.createGPUTensor(gate, number, 1, 1,
                    hiddenSize, true);
            this.value = Tensor.createGPUTensor(this.value, number, 1, 1,
                    hiddenSize, true);
            product = Tensor.createGPUTensor(product, number, 1, 1,
                    hiddenSize, true);
        }
    }

    @Override public void initBack() { }
    @Override public void initParam() { }

    @Override
    public void output() {
        w12.forward(input);
        int[] splitShape = {number, 2, 1, hiddenSize};
        Tensor_OP().getByChannel(w12.getOutput(), gate, splitShape, 0);
        Tensor_OP().getByChannel(w12.getOutput(), value, splitShape, 1);
        activation.forward(gate);
        Tensor_OP().mul(activation.getOutput(), value, product);
        w3.forward(product);
        output = w3.getOutput();
    }

    @Override
    public void diff() {
        w3.back(delta);
        Tensor_OP().mul(w3.diff, value, product);
        activation.back(product);
        int[] splitShape = {number, 2, 1, hiddenSize};
        Tensor_OP().setByChannel(w12.getOutput(), activation.diff, splitShape, 0);
        Tensor_OP().mul(w3.diff, activation.getOutput(), product);
        Tensor_OP().setByChannel(w12.getOutput(), product, splitShape, 1);
        w12.back(w12.getOutput());
        diff = w12.diff;
    }

    @Override public void forward() { setInput(); init(); output(); }
    @Override public void forward(Tensor input) { setInput(input); init(input); output(); }
    @Override public void back() { setDelta(); diff(); }
    @Override public void back(Tensor delta) { setDelta(delta); diff(); }
    @Override public Tensor getOutput() { return output; }
    @Override public void update() { w12.update(); w3.update(); }
    @Override public void accGrad(float scale) { w12.accGrad(scale); w3.accGrad(scale); }

    public void saveModel(RandomAccessFile stream) throws IOException {
        w12.saveModel(stream);
        w3.saveModel(stream);
    }

    public void loadModel(RandomAccessFile stream) throws IOException {
        w12.loadModel(stream);
        w3.loadModel(stream);
    }

    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.mlp; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public void backTemp() { }
}
