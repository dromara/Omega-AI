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
import com.omega.engine.nn.layer.dit.minisora.MiniSoraCrossDiTMain;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.NetworkType;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

import jcuda.Sizeof;
import jcuda.runtime.JCuda;

/** Independent video self-attention + text cross-attention diffusion transformer. */
public class MiniSoraCross extends Network {

    public static final int CHECKPOINT_HEADER_BYTES = 60;
    private static final int MAGIC = 0x4d534358; // MSCX
    public final MiniSoraConfig config;
    public final InputLayer inputLayer;
    public final MiniSoraCrossDiTMain main;

    private Tensor conditionalVelocity;

    public MiniSoraCross(LossType lossType, UpdaterType updater,
                    MiniSoraConfig config) {
        this.lossFunction = LossFactory.create(lossType, this);
        this.updater = updater;
        this.config = config;
        this.time = config.maxFrames
                * (config.latentHeight / config.patchSize)
                * (config.latentWidth / config.patchSize);
        this.inputLayer = new InputLayer(config.inChannels,
                config.latentHeight, config.latentWidth);
        this.main = new MiniSoraCrossDiTMain(config, this);
        addLayer(inputLayer);
        addLayer(main);
    }

    @Override
    public void init() throws Exception {
        if (layerList.size() <= 1 || layerList.get(0).getLayerType() != LayerType.input) {
            throw new Exception("MiniSoraCross requires an input layer followed by the DiT main layer.");
        }
        this.layerCount = layerList.size();
        this.oChannel = config.inChannels;
        this.oHeight = config.latentHeight;
        this.oWidth = config.latentWidth;
        System.out.println("MiniSoraCross network is ready.");
    }

    @Override public NetworkType getNetworkType() { return NetworkType.DiT; }

    @Override
    public Tensor predict(Tensor input) {
        throw new IllegalArgumentException("MiniSoraCross prediction requires time, context and mask.");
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
        outputStream.writeInt(MAGIC);
        outputStream.writeInt(1);
        for (int value : configurationWords()) outputStream.writeInt(value);
        main.saveModel(outputStream);
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
        if (inputStream.readInt() != MAGIC || inputStream.readInt() != 1)
            throw new IOException("Expected MiniSora Cross v1 weights; joint/cat weights are incompatible.");
        for (int value : configurationWords())
            if (inputStream.readInt() != value)
                throw new IOException("MiniSora Cross checkpoint configuration mismatch.");
        main.loadModel(inputStream);
    }

    private int[] configurationWords() {
        return new int[] {config.inChannels, config.latentHeight, config.latentWidth,
                config.maxFrames, config.patchSize, config.hiddenSize, config.textDepth,
                config.depth, config.heads, config.textDim, config.textTokens,
                Float.floatToIntBits(config.mlpRatio), Float.floatToIntBits(config.ropeTheta)};
    }

    @Override public void putParamters() { }
    @Override public void putParamterGrads() { }
}
