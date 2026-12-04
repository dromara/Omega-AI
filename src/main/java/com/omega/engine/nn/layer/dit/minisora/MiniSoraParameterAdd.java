package com.omega.engine.nn.layer.dit.minisora;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.common.utils.RandomUtils;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.utils.ModelUtils;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterFactory;

/** Adds a learned [groups, hidden] table to every sample. */
public class MiniSoraParameterAdd extends Layer {

    private final int groups;
    private final int hiddenSize;
    private MiniSoraKernel miniSoraKernel;

    public MiniSoraParameterAdd(int groups, int hiddenSize, Network network) {
        this.groups = groups;
        this.hiddenSize = hiddenSize;
        this.network = network;
        this.hasBias = false;
        this.hasParams = true;
        this.channel = groups;
        this.height = 1;
        this.width = hiddenSize;
        this.oChannel = groups;
        this.oHeight = 1;
        this.oWidth = hiddenSize;
        this.setUpdater(UpdaterFactory.create(network));
        network.paramLayers.add(this);
        this.weight = new Tensor(1, groups, 1, hiddenSize,
                RandomUtils.normal_(groups * hiddenSize, 0.0f,
                        (float) (1.0 / Math.sqrt(hiddenSize))), true);
    }

    @Override
    public void init() {
        init(input);
    }

    public void init(Tensor input) {
        if (input == null || input.dataLength % (groups * hiddenSize) != 0) {
            throw new IllegalArgumentException("Expected input [B," + groups + ",1," + hiddenSize + "].");
        }
        this.number = input.dataLength / (groups * hiddenSize);
        if (output == null || output.number != number) {
            this.output = Tensor.createGPUTensor(output, number, groups,
                    1, hiddenSize, true);
        }
    }

    @Override
    public void initBack() {
        if (diffW == null) {
            this.diffW = Tensor.createGPUTensor(diffW,
                    weight.shape(), true);
        }
        this.diffW.clearGPU();
    }

    @Override public void initParam() { }

    @Override
    public void output() {
        Tensor_OP().addAxis(input, weight, output, number, groups, 1, hiddenSize, 0);
    }

    @Override public Tensor getOutput() { return output; }

    @Override
    public void diff() {
        Tensor_OP().addAxisBack(diffW, delta, number, groups, 1, hiddenSize, 0);
        this.diff = delta;
    }

    @Override public void forward() { setInput(); init(input); output(); }

    @Override
    public void forward(Tensor input) {
        setInput(input);
        init(input);
        output();
    }

    public void forwardBroadcast(Tensor input) {
        if (input == null || input.dataLength % hiddenSize != 0) {
            throw new IllegalArgumentException("Expected broadcast input [B,hidden].");
        }
        setInput(input);
        this.number = input.dataLength / hiddenSize;
        if (output == null || output.number != number) {
            this.output = Tensor.createGPUTensor(output, number, groups,
                    1, hiddenSize, true);
        }
        if (miniSoraKernel == null) {
            miniSoraKernel = new MiniSoraKernel(network.cudaManager);
        }
        miniSoraKernel.conditionForward(input, weight, output, number, groups, hiddenSize);
    }

    @Override public void back() { initBack(); setDelta(); diff(); }

    @Override
    public void back(Tensor delta) {
        initBack();
        setDelta(delta);
        diff();
    }

    public void backBroadcast(Tensor delta) {
        setDelta(delta);
        if (diffW == null) {
            this.diffW = Tensor.createGPUTensor(diffW,
                    weight.shape(), true);
        }
        if (diff == null || diff.number != number) {
            this.diff = Tensor.createGPUTensor(diff, number, 1, 1,
                    hiddenSize, true);
        }
        if (miniSoraKernel == null) {
            miniSoraKernel = new MiniSoraKernel(network.cudaManager);
        }
        miniSoraKernel.conditionBackward(delta, diff, diffW, number, groups, hiddenSize);
    }

    @Override
    public void update() {
        if (freeze) {
            return;
        }
        if (accDW != null) {
            accDW.copy(diffW);
        }
        updater.update(this);
        clearAccGrad();
    }

    @Override
    public void accGrad(float scale) {
        if (accDW == null) {
            accDW = diffW.copyGPU();
        } else {
            network.baseKernel.axpy_gpu(diffW, accDW, accDW.dataLength, scale, 1, 1);
        }
    }

    public void saveModel(RandomAccessFile outputStream) throws IOException {
        ModelUtils.saveParams(outputStream, weight);
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
        ModelUtils.loadParams(inputStream, weight);
    }

    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.route; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public void backTemp() { }
}
