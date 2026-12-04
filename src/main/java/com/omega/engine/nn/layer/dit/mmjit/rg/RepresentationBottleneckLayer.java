package com.omega.engine.nn.layer.dit.mmjit.rg;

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

/** Low-rank token representation used to guide the RG decoder. */
public class RepresentationBottleneckLayer extends Layer {

    private final int embedDim;
    private final int rank;

    public FullyLayer down;
    public SiLULayer act;
    public FullyLayer up;

    public RepresentationBottleneckLayer(int embedDim, int rank, Network network) {
        this.network = network;
        this.embedDim = embedDim;
        this.rank = rank;
        this.channel = 1;
        this.height = 1;
        this.width = embedDim;
        this.oChannel = 1;
        this.oHeight = 1;
        this.oWidth = embedDim;
        this.setUpdater(UpdaterFactory.create(network));

        down = new FullyLayer(embedDim, rank, true, network);
        act = new SiLULayer(network);
        up = new FullyLayer(rank, embedDim, true, network);
        RandomUtils.xavier_uniform(down.weight, 1, embedDim, rank);
        RandomUtils.xavier_uniform(up.weight, 1, rank, embedDim);
        down.bias.clearGPU();
        up.bias.clearGPU();
    }

    @Override
    public void init() {
        this.number = input.number;
    }

    @Override
    public void initBack() {
    }

    @Override
    public void initParam() {
    }

    @Override
    public void output() {
        down.forward(input);
        act.forward(down.getOutput());
        up.forward(act.getOutput());
        output = up.getOutput();
    }

    @Override
    public void diff() {
        up.back(delta);
        act.back(up.diff);
        down.back(act.diff);
        diff = down.diff;
    }

    @Override
    public void forward() {
        init();
        output();
    }

    @Override
    public void forward(Tensor input) {
        setInput(input);
        forward();
    }

    @Override
    public void back() {
        initBack();
        diff();
    }

    @Override
    public void back(Tensor delta) {
        setDelta(delta);
        back();
    }

    @Override
    public void update() {
        down.update();
        up.update();
    }

    @Override
    public void accGrad(float scale) {
        down.accGrad(scale);
        up.accGrad(scale);
    }

    public void saveModel(RandomAccessFile outputStream) throws IOException {
        down.saveModel(outputStream);
        up.saveModel(outputStream);
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
        down.loadModel(inputStream);
        up.loadModel(inputStream);
    }

    @Override
    public Tensor getOutput() {
        return output;
    }

    @Override
    public void showDiff() {
    }

    @Override
    public LayerType getLayerType() {
        return LayerType.mlp;
    }

    @Override
    public float[][][][] output(float[][][][] input) {
        return null;
    }

    @Override
    public void initCache() {
    }

    @Override
    public void backTemp() {
    }

    public int getRank() {
        return rank;
    }
}
