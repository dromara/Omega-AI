package com.omega.engine.nn.network.dit;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.loss.LossFactory;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.InputLayer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.SoftmaxWithCrossEntropyLayer;
import com.omega.engine.nn.layer.jit.MMJiTMainMoudue_RG;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.NetworkType;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

import jcuda.Sizeof;
import jcuda.runtime.JCuda;

/** RG-B MMJiT network. The default factory matches the agreed B/16 setup. */
public class MMJiT_RG extends Network {

    public final int inChannel;
    public final int width;
    public final int height;
    public final int patchSize;
    public final int bottleneckDim;
    public final int hiddenSize;
    public final int headNum;
    public final int headDims;
    public final int grid;
    public final int zDim;
    public final int textDepth;
    public final int encoderDepth;
    public final int decoderDepth;
    public final int textEmbedDim;
    public final int maxContextLen;
    public final int alignEncoderBlock;
    public final int representationRank;

    private final InputLayer inputLayer;
    public final MMJiTMainMoudue_RG main;

    public static MMJiT_RG rgB16(LossType lossType, UpdaterType updater) {
        return new MMJiT_RG(lossType, updater, 3, 512, 512, 16, 128,
                768, 12, 768, 2, 12, 6, 1024, 256, 5, 128,
                0.1f, 0.1f);
    }

    public MMJiT_RG(LossType lossType, UpdaterType updater, int inChannel,
            int width, int height, int patchSize, int bottleneckDim,
            int hiddenSize, int headNum, int zDim, int textDepth,
            int encoderDepth, int decoderDepth, int textEmbedDim,
            int maxContextLen, int alignEncoderBlock, int representationRank,
            float representationDropout, float labelDropout) {
        this.lossFunction = LossFactory.create(lossType, this);
        this.weight_decay = 0.0f;
        this.updater = updater;
        this.inChannel = inChannel;
        this.width = width;
        this.height = height;
        this.patchSize = patchSize;
        this.bottleneckDim = bottleneckDim;
        this.hiddenSize = hiddenSize;
        this.headNum = headNum;
        this.headDims = hiddenSize / headNum;
        this.grid = width / patchSize;
        this.zDim = zDim;
        this.textDepth = textDepth;
        this.encoderDepth = encoderDepth;
        this.decoderDepth = decoderDepth;
        this.textEmbedDim = textEmbedDim;
        this.maxContextLen = maxContextLen;
        this.alignEncoderBlock = alignEncoderBlock;
        this.representationRank = representationRank;
        this.time = grid * grid;

        inputLayer = new InputLayer(inChannel, height, width);
        main = new MMJiTMainMoudue_RG(inChannel, width, height, patchSize,
                bottleneckDim, hiddenSize, headNum, zDim, textDepth,
                encoderDepth, decoderDepth, textEmbedDim, maxContextLen,
                alignEncoderBlock, representationRank, representationDropout,
                labelDropout, this);
        addLayer(inputLayer);
        addLayer(main);
    }

    @Override
    public void init() throws Exception {
        if (layerList.size() <= 1) throw new Exception("layer size must greater than 1.");
        layerCount = layerList.size();
        setChannel(inputLayer.channel);
        setHeight(inputLayer.height);
        setWidth(inputLayer.width);
        oChannel = main.oChannel;
        oHeight = main.oHeight;
        oWidth = main.oWidth;
        if (inputLayer.getLayerType() != LayerType.input) {
            throw new Exception("first layer must be input layer.");
        }
        System.out.println("MMJiT-RG network is ready.");
    }

    @Override public NetworkType getNetworkType() { return NetworkType.DiT; }

    @Override
    public Tensor predict(Tensor input) {
        RUN_MODEL = RunModel.TEST;
        return forward(input);
    }

    @Override public Tensor forward(Tensor input) { return null; }

    public Tensor forward(Tensor input, Tensor context, Tensor cos1d,
            Tensor sin1d, Tensor cos2d, Tensor sin2d) {
        setInputData(input);
        main.forward(input, context, cos1d, sin1d, cos2d, sin2d);
        return main.getOutput();
    }

    public void setRepresentationEnabled(boolean enabled) {
        main.setRepresentationEnabled(enabled);
    }

    @Override public void back(Tensor lossDiff) { }

    public void back(Tensor lossDiff, Tensor cos1d, Tensor sin1d,
            Tensor cos2d, Tensor sin2d) {
        setLossDiff(lossDiff);
        main.back(lossDiff, cos1d, sin1d, cos2d, sin2d);
    }

    @Override
    public Tensor loss(Tensor output, Tensor label) {
        if (getLastLayer().getLayerType() == LayerType.softmax_cross_entropy) {
            ((SoftmaxWithCrossEntropyLayer)getLastLayer()).setCurrentLabel(label);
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

    public void accGrad(int steps) { main.accGrad(1.0f / steps); }

    @Override
    public void update() {
        train_time++;
        main.update();
    }

    @Override
    public void clearGrad() {
        if (CUDAMemoryManager.workspace != null) {
            JCuda.cudaMemset(CUDAMemoryManager.workspace.getPointer(), 0,
                    CUDAMemoryManager.workspace.getSize() * Sizeof.FLOAT);
            JCuda.cudaDeviceSynchronize();
        }
    }

    public void saveModel(RandomAccessFile outputStream) throws IOException {
        main.saveModel(outputStream);
        System.out.println("MMJiT-RG save success.");
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
        main.loadModel(inputStream);
        System.out.println("MMJiT-RG load success.");
    }

    @Override public void putParamters() { }
    @Override public void putParamterGrads() { }
}
