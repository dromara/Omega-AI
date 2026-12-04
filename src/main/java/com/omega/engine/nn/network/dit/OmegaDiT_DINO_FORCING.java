package com.omega.engine.nn.network.dit;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.loss.LossFactory;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.InputLayer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.SoftmaxWithCrossEntropyLayer;
import com.omega.engine.nn.layer.dit.sprint.OmegaDiTMainMoudue_DF;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.NetworkType;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

import jcuda.Sizeof;
import jcuda.runtime.JCuda;

/**
 * Independent CLIP-conditioned OmegaDiT network for DINO Forcing.
 */
public class OmegaDiT_DINO_FORCING extends Network {

    public int inChannel;
    public int width;
    public int height;
    public int patchSize;
    public int textEmbedDim;
    public int maxContextLen;
    public int hiddenSize;
    public int headNum;

    private int depth;
    private int timeSteps;
    private int mlpRatio;
    private int zDim;
    private float yDropProb;
    private boolean qkNorm;
    private int selfCondProjectorDim;
    private float selfCondDropProb;

    private InputLayer inputLayer;
    public OmegaDiTMainMoudue_DF dfMain;

    public OmegaDiT_DINO_FORCING(LossType lossType, UpdaterType updater, int inChannel,
            int width, int height, int patchSize, int hiddenSize, int headNum, int depth,
            int timeSteps, int textEmbedDim, int maxContextLen, int mlpRatio, int zDim, float yDropProb, boolean qkNorm) {
        this(lossType, updater, inChannel, width, height, patchSize, hiddenSize, headNum,
                depth, timeSteps, textEmbedDim, maxContextLen, mlpRatio, zDim,
                yDropProb, qkNorm, 2048, 0.1f);
    }

    public OmegaDiT_DINO_FORCING(LossType lossType, UpdaterType updater, int inChannel,
            int width, int height, int patchSize, int hiddenSize, int headNum, int depth,
            int timeSteps, int textEmbedDim, int maxContextLen, int mlpRatio, int zDim, float yDropProb, boolean qkNorm,
            int selfCondProjectorDim, float selfCondDropProb) {
        this.lossFunction = LossFactory.create(lossType, this);
        this.updater = updater;
        this.inChannel = inChannel;
        this.width = width;
        this.height = height;
        this.patchSize = patchSize;
        this.hiddenSize = hiddenSize;
        this.headNum = headNum;
        this.depth = depth;
        this.timeSteps = timeSteps;
        this.textEmbedDim = textEmbedDim;
        this.maxContextLen = maxContextLen;
        this.mlpRatio = mlpRatio;
        this.zDim = zDim;
        this.yDropProb = yDropProb;
        this.qkNorm = qkNorm;
        this.selfCondProjectorDim = selfCondProjectorDim;
        this.selfCondDropProb = selfCondDropProb;
        this.time = (width / patchSize) * (height / patchSize);
        initLayers();
    }

    private void initLayers() {
        inputLayer = new InputLayer(inChannel, height, width);
        dfMain = new OmegaDiTMainMoudue_DF(inChannel, width, height, patchSize,
                hiddenSize, headNum, depth, timeSteps, textEmbedDim, maxContextLen,
                mlpRatio, zDim, yDropProb, qkNorm, selfCondProjectorDim,
                selfCondDropProb, this);
        addLayer(inputLayer);
        addLayer(dfMain);
    }

    @Override
    public void init() throws Exception {
        if (layerList.size() <= 1) {
            throw new Exception("layer size must greater than 1.");
        }
        layerCount = layerList.size();
        setChannel(layerList.get(0).channel);
        setHeight(layerList.get(0).height);
        setWidth(layerList.get(0).width);
        oChannel = getLastLayer().oChannel;
        oHeight = getLastLayer().oHeight;
        oWidth = getLastLayer().oWidth;
        if (layerList.get(0).getLayerType() != LayerType.input) {
            throw new Exception("first layer must be input layer.");
        }
        System.out.println("the DINO Forcing network is ready.");
    }

    @Override
    public NetworkType getNetworkType() {
        return NetworkType.DiT;
    }

    @Override
    public Tensor predict(Tensor input) {
        RUN_MODEL = RunModel.TEST;
        return forward(input);
    }
    
    public Tensor predict(Tensor input, Tensor t, Tensor context,
            Tensor zeroDinoCondition, Tensor cos, Tensor sin) {
    	
    	RUN_MODEL = RunModel.EVAL;
    	
    	Tensor dinoCondition = forwardDinoForcingLookahead(input, t, context, zeroDinoCondition, cos, sin);
    	
    	Tensor output = forwardDinoForcing(input, t, context, dinoCondition, cos, sin);
    	
    	return output;
    }
    
    @Override
    public Tensor forward(Tensor input) {
        return null;
    }

    public Tensor forwardDinoForcing(Tensor input, Tensor t, Tensor context,
            Tensor dinoCondition, Tensor cos, Tensor sin) {
        setInputData(input);
        dfMain.forwardDinoForcing(input, t, context, dinoCondition, cos, sin);
        return dfMain.getOutput();
    }

    public Tensor forwardDinoForcingLookahead(Tensor input, Tensor t, Tensor context,
            Tensor zeroDinoCondition, Tensor cos, Tensor sin) {
        setInputData(input);
        dfMain.forwardDinoForcingLookahead(input, t, context, zeroDinoCondition, cos, sin);
        return dfMain.getZ();
    }

    /**
     * Runs one sampling step with the recurrent self-conditioning used by the
     * original DINO Forcing sampler. Both condition tensors are updated in place
     * and must be preserved by the caller for the next timestep. They should be
     * zeroed once before starting a new sampling trajectory.
     */
    public Tensor forwardDinoForcingWithCfg(Tensor input, Tensor t, Tensor context,
            Tensor nullContext, Tensor condDinoCondition, Tensor nullDinoCondition,
            Tensor cos, Tensor sin, Tensor eps, float cfgScale) {
        int conditionNumber = input.number * time;
        if (condDinoCondition == null || condDinoCondition.number != conditionNumber
                || condDinoCondition.channel != 1 || condDinoCondition.height != 1
                || condDinoCondition.width != zDim) {
            throw new IllegalArgumentException("Invalid conditional DINO state shape.");
        }
        if (cfgScale > 1.0f) {
            if (nullDinoCondition == null || nullDinoCondition.number != conditionNumber
                    || nullDinoCondition.channel != 1 || nullDinoCondition.height != 1
                    || nullDinoCondition.width != zDim) {
                throw new IllegalArgumentException("Invalid unconditional DINO state shape.");
            }
            if (condDinoCondition == nullDinoCondition) {
                throw new IllegalArgumentException(
                        "Conditional and unconditional DINO states must be different tensors.");
            }
        }
        RUN_MODEL = RunModel.EVAL;

        forwardDinoForcing(input, t, context, condDinoCondition, cos, sin);
        dfMain.getOutput().copyGPU(eps);
        dfMain.getZ().copyGPU(condDinoCondition);

        if (cfgScale > 1.0f) {
            forwardDinoForcing(input, t, nullContext, nullDinoCondition, cos, sin);
            Tensor uncondEps = dfMain.getOutput();
            dfMain.getZ().copyGPU(nullDinoCondition);

            tensorOP.sub(eps, uncondEps, eps);
            tensorOP.mul(eps, cfgScale, eps);
            tensorOP.add(uncondEps, eps, eps);
        }
        return eps;
    }

    @Override
    public void back(Tensor lossDiff) {
        setLossDiff(lossDiff);
        dfMain.back(lossDiff);
    }

    public void back(Tensor lossDiff, Tensor cos, Tensor sin) {
        setLossDiff(lossDiff);
        dfMain.back(lossDiff, cos, sin);
    }

    @Override
    public Tensor loss(Tensor output, Tensor label) {
        if (getLastLayer().getLayerType() == LayerType.softmax_cross_entropy) {
            SoftmaxWithCrossEntropyLayer softmax =
                    (SoftmaxWithCrossEntropyLayer) getLastLayer();
            softmax.setCurrentLabel(label);
        }
        return lossFunction.loss(output, label);
    }

    @Override
    public Tensor lossDiff(Tensor output, Tensor label) {
        clearGrad();
        return lossFunction.diff(output, label);
    }

    @Override
    public Tensor loss(Tensor output, Tensor label, Tensor loss) {
        return lossFunction.loss(output, label, loss);
    }

    @Override
    public Tensor lossDiff(Tensor output, Tensor label, Tensor diff) {
        clearGrad();
        return lossFunction.diff(output, label, diff);
    }

    public void accGrad(int steps) {
        dfMain.accGrad(1.0f / steps);
    }

    public void update() {
        train_time++;
        dfMain.update();
    }

    @Override
    public void clearGrad() {
        JCuda.cudaMemset(CUDAMemoryManager.workspace.getPointer(), 0,
                CUDAMemoryManager.workspace.getSize() * Sizeof.FLOAT);
    }

    public void saveModel(RandomAccessFile outputStream) throws IOException {
        dfMain.saveModel(outputStream);
        System.out.println("tail save success...");
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
        dfMain.loadModel(inputStream);
        System.out.println("tail load success...");
    }

    @Override
    public void putParamters() {
    }

    @Override
    public void putParamterGrads() {
    }
}
