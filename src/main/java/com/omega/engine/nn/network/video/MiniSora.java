package com.omega.engine.nn.network.video;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.loss.LossFactory;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.InputLayer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.SoftmaxWithCrossEntropyLayer;
import com.omega.engine.nn.layer.dit.minisora.MiniSoraConfig;
import com.omega.engine.nn.layer.dit.minisora.MiniSoraDiTMain;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.NetworkType;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

import jcuda.Sizeof;
import jcuda.runtime.JCuda;

/** Omega MiniSora text-to-video diffusion transformer. */
public class MiniSora extends Network {

    public final MiniSoraConfig config;
    public final InputLayer inputLayer;
    public final MiniSoraDiTMain main;

    private Tensor conditionalVelocity;

    public MiniSora(LossType lossType, UpdaterType updater,
                    MiniSoraConfig config) {
        this.lossFunction = LossFactory.create(lossType, this);
        this.updater = updater;
        this.config = config;
        this.time = config.maxFrames
                * (config.latentHeight / config.patchSize)
                * (config.latentWidth / config.patchSize);
        this.inputLayer = new InputLayer(config.inChannels,
                config.latentHeight, config.latentWidth);
        this.main = new MiniSoraDiTMain(config, this);
        addLayer(inputLayer);
        addLayer(main);
    }

    @Override
    public void init() throws Exception {
        if (layerList.size() <= 1 || layerList.get(0).getLayerType() != LayerType.input) {
            throw new Exception("MiniSora requires an input layer followed by the DiT main layer.");
        }
        this.layerCount = layerList.size();
        this.oChannel = config.inChannels;
        this.oHeight = config.latentHeight;
        this.oWidth = config.latentWidth;
        System.out.println("MiniSora network is ready.");
    }

    @Override public NetworkType getNetworkType() { return NetworkType.DiT; }

    @Override
    public Tensor predict(Tensor input) {
        throw new IllegalArgumentException("MiniSora prediction requires time, context and mask.");
    }

    @Override public Tensor forward(Tensor input) { return predict(input); }

    public Tensor forward(Tensor input, Tensor time, Tensor context, Tensor mask) {
        setInputData(input);
        main.forward(input, time, context, mask);
        return main.getOutput();
    }

    /** Two-pass CFG, keeping the conditional result before the unconditional pass. */
    public Tensor forwardWithCfg(Tensor input, Tensor time,
                                 Tensor context, Tensor mask,
                                 Tensor nullContext, Tensor nullMask,
                                 float cfgScale) {
        Tensor conditional = forward(input, time, context, mask);
        if (conditionalVelocity == null
                || conditionalVelocity.number != conditional.number
                || conditionalVelocity.channel != conditional.channel
                || conditionalVelocity.height != conditional.height
                || conditionalVelocity.width != conditional.width) {
            conditionalVelocity = Tensor.createGPUTensor(
                    conditionalVelocity, conditional.shape(), true);
        }
        conditional.copyGPU(conditionalVelocity);
        Tensor unconditional = forward(input, time, nullContext, nullMask);
        tensorOP.sub(conditionalVelocity, unconditional, conditionalVelocity);
        tensorOP.mul(conditionalVelocity, cfgScale, conditionalVelocity);
        tensorOP.add(unconditional, conditionalVelocity, unconditional);
        return unconditional;
    }

    @Override
    public void back(Tensor lossDiff) {
        setLossDiff(lossDiff);
        main.back(lossDiff);
    }

    @Override
    public Tensor loss(Tensor output, Tensor label) {
        if (getLastLayer().getLayerType() == LayerType.softmax_cross_entropy) {
            ((SoftmaxWithCrossEntropyLayer) getLastLayer()).setCurrentLabel(label);
        }
        return lossFunction.loss(output, label);
    }

    @Override
    public Tensor lossDiff(Tensor output, Tensor label) {
        clearGrad();
        return lossFunction.diff(output, label);
    }

    @Override public Tensor loss(Tensor output, Tensor label, Tensor loss) {
        return lossFunction.loss(output, label, loss);
    }

    @Override public Tensor lossDiff(Tensor output, Tensor label, Tensor diff) {
        clearGrad();
        return lossFunction.diff(output, label, diff);
    }

    @Override
    public void clearGrad() {
        if (CUDAMemoryManager.workspace != null) {
            JCuda.cudaMemset(CUDAMemoryManager.workspace.getPointer(), 0,
                    CUDAMemoryManager.workspace.getSize() * Sizeof.FLOAT);
        }
    }

    public void update() {
        train_time++;
        main.update();
    }

    public void accGrad(int steps) {
        main.accGrad(1.0f / steps);
    }

    public void saveModel(RandomAccessFile outputStream) throws IOException {
        main.saveModel(outputStream);
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
        main.loadModel(inputStream);
    }

    @Override public void putParamters() { }
    @Override public void putParamterGrads() { }
}
