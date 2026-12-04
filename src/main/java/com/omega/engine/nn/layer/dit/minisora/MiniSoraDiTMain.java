package com.omega.engine.nn.layer.dit.minisora;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.dit.DiTOrgTimeEmbeddingLayer;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

/** Text preamble followed by joint text/video transformer blocks. */
public class MiniSoraDiTMain extends Layer {

    public final MiniSoraConfig config;
    public final MiniSoraVideoPatchEmbedding patchEmbedding;
    public final DiTOrgTimeEmbeddingLayer timeEmbedding;
    public final MiniSoraTextProjection textProjection;
    public final List<MiniSoraTextBlock> textBlocks =
            new ArrayList<MiniSoraTextBlock>();
    public final List<MiniSoraBlock> blocks =
            new ArrayList<MiniSoraBlock>();
    public final MiniSoraFinalLayer finalLayer;

    private final MiniSoraKernel miniSoraKernel;
    private final Map<Integer, Tensor[]> jointRopeCache =
            new HashMap<Integer, Tensor[]>();
    private Tensor scaledTime;
    private Tensor textCos;
    private Tensor textSin;
    private Tensor jointCos;
    private Tensor jointSin;
    private Tensor jointTokens;
    private Tensor textTokens;
    private Tensor videoTokens;
    private Tensor jointDelta;
    private Tensor textDelta;
    private Tensor videoDelta;
    private Tensor timeDelta;
    private int frames;
    private int videoTokenCount;
    private int jointTokenCount;
    private int ropeFrames = -1;

    public MiniSoraDiTMain(MiniSoraConfig config, Network network) {
        this.config = config;
        this.network = network;
        patchEmbedding = new MiniSoraVideoPatchEmbedding(config.inChannels,
                config.latentHeight, config.latentWidth, config.hiddenSize,
                config.patchSize, network);
        timeEmbedding = new DiTOrgTimeEmbeddingLayer(1000, 256,
                config.hiddenSize, true, network);
        textProjection = new MiniSoraTextProjection(config.textDim,
                config.hiddenSize, network);
        for (int i = 0; i < config.textDepth; i++) {
            textBlocks.add(new MiniSoraTextBlock(config.hiddenSize,
                    config.heads, config.textTokens, config.mlpRatio, network));
        }
        int initialVideoTokens = config.maxFrames
                * (config.latentHeight / config.patchSize)
                * (config.latentWidth / config.patchSize);
        int initialJointTokens = config.textTokens + initialVideoTokens;
        for (int i = 0; i < config.depth; i++) {
            blocks.add(new MiniSoraBlock(config.hiddenSize, config.heads,
                    initialJointTokens, config.mlpRatio, network));
        }
        finalLayer = new MiniSoraFinalLayer(config.inChannels,
                config.hiddenSize, config.patchSize, network);
        miniSoraKernel = new MiniSoraKernel(network.cudaManager);
        oChannel = config.inChannels;
        oHeight = config.latentHeight;
        oWidth = config.latentWidth;
    }

    @Override public void init() { }

    public void init(Tensor input, Tensor time, Tensor context, Tensor mask) {
        number = input.number;
        frames = input.channel / config.inChannels;
        if (frames <= 0 || frames > config.maxFrames
                || input.channel != frames * config.inChannels) {
            throw new IllegalArgumentException(
                    "MiniSora latent frame count is invalid.");
        }
        if (time.dataLength != number
                || context.number != number * config.textTokens
                || context.width != config.textDim
                || mask.dataLength != number * config.textTokens) {
            throw new IllegalArgumentException(
                    "Invalid MiniSora time/text/mask shapes.");
        }
        int gridHeight = config.latentHeight / config.patchSize;
        int gridWidth = config.latentWidth / config.patchSize;
        videoTokenCount = frames * gridHeight * gridWidth;
        jointTokenCount = config.textTokens + videoTokenCount;
        if (scaledTime == null || scaledTime.number != time.number) {
            scaledTime = Tensor.createGPUTensor(scaledTime,
                    time.shape(), true);
        }
        if (jointTokens == null
                || jointTokens.number != number * jointTokenCount) {
            jointTokens = Tensor.createGPUTensor(jointTokens,
                    number * jointTokenCount, 1, 1,
                    config.hiddenSize, true);
            textTokens = Tensor.createGPUTensor(textTokens,
                    number * config.textTokens, 1, 1,
                    config.hiddenSize, true);
            videoTokens = Tensor.createGPUTensor(videoTokens,
                    number * videoTokenCount, 1, 1,
                    config.hiddenSize, true);
        }

        if (textCos == null) {
            Tensor[] textRope = MiniSoraRoPE1D.create(config.textTokens,
                    config.hiddenSize / config.heads, config.ropeTheta);
            textCos = textRope[0];
            textSin = textRope[1];
        }
        if (ropeFrames != frames) {
            Tensor[] rope = jointRopeCache.get(frames);
            if (rope == null) {
                rope = MiniSoraJointRoPE.create(config.textTokens, frames,
                        gridHeight, gridWidth,
                        config.hiddenSize / config.heads, config.ropeTheta);
                jointRopeCache.put(frames, rope);
            }
            jointCos = rope[0];
            jointSin = rope[1];
            ropeFrames = frames;
        }
    }

    @Override
    public void initBack() {
        if (jointDelta == null
                || jointDelta.number != number * jointTokenCount) {
            jointDelta = Tensor.createGPUTensor(jointDelta,
                    number * jointTokenCount, 1, 1,
                    config.hiddenSize, true);
            textDelta = Tensor.createGPUTensor(textDelta,
                    number * config.textTokens, 1, 1,
                    config.hiddenSize, true);
            videoDelta = Tensor.createGPUTensor(videoDelta,
                    number * videoTokenCount, 1, 1,
                    config.hiddenSize, true);
            timeDelta = Tensor.createGPUTensor(timeDelta,
                    number, 1, 1, config.hiddenSize, true);
        }
        jointDelta.clearGPU();
        textDelta.clearGPU();
        videoDelta.clearGPU();
        timeDelta.clearGPU();
    }

    @Override public void initParam() { }
    @Override public void output() { }

    public void output(Tensor time, Tensor context, Tensor mask) {
        patchEmbedding.forward(input);
        miniSoraKernel.scaleTimestep(time, scaledTime, 1000.0f);
        timeEmbedding.forward(scaledTime);
        textProjection.forward(context, mask);

        Tensor textHidden = textProjection.getOutput();
        for (MiniSoraTextBlock block : textBlocks) {
            block.forward(textHidden, textCos, textSin);
            textHidden = block.getOutput();
        }
        Tensor videoHidden = patchEmbedding.getOutput();
        network.baseKernel.concat_channel_forward(textHidden, videoHidden,
                jointTokens, number, config.textTokens, videoTokenCount,
                1, config.hiddenSize);

        Tensor hidden = jointTokens;
        for (MiniSoraBlock block : blocks) {
            // MiniT2I multimodal RoPE is applied inside every joint block:
            // text Q/K use 1D RoPE and video Q/K use 3D RoPE.
            block.forward(hidden, timeEmbedding.getOutput(), jointCos,
                    jointSin);
            hidden = block.getOutput();
        }
        network.baseKernel.concat_channel_backward(hidden, textTokens,
                videoTokens, number, config.textTokens, videoTokenCount,
                1, config.hiddenSize);
        finalLayer.forward(videoTokens, timeEmbedding.getOutput(),
                patchEmbedding.getFrames(), patchEmbedding.getGridHeight(),
                patchEmbedding.getGridWidth());
        output = finalLayer.getOutput();
    }

    @Override public Tensor getOutput() { return output; }
    @Override public void diff() { }

    public void diff(Tensor delta) {
        initBack();
        finalLayer.back(delta);
        // The loss is attached only to video tokens. Text-token delta starts 0.
        network.baseKernel.concat_channel_forward(textDelta, finalLayer.diff,
                jointDelta, number, config.textTokens, videoTokenCount,
                1, config.hiddenSize);
        Tensor hiddenDelta = jointDelta;
        for (int i = blocks.size() - 1; i >= 0; i--) {
            MiniSoraBlock block = blocks.get(i);
            block.back(hiddenDelta);
            Tensor_OP().add(timeDelta, block.getTimeEmbeddingDiff(), timeDelta);
            hiddenDelta = block.diff;
        }
        network.baseKernel.concat_channel_backward(hiddenDelta, textDelta,
                videoDelta, number, config.textTokens, videoTokenCount,
                1, config.hiddenSize);
        Tensor currentTextDelta = textDelta;
        for (int i = textBlocks.size() - 1; i >= 0; i--) {
            MiniSoraTextBlock block = textBlocks.get(i);
            block.back(currentTextDelta);
            currentTextDelta = block.diff;
        }
        textProjection.back(currentTextDelta);
        patchEmbedding.back(videoDelta);
        Tensor_OP().add(timeDelta, finalLayer.getTimeEmbeddingDiff(), timeDelta);
        timeEmbedding.back(timeDelta);
        diff = patchEmbedding.diff;
    }

    public void forward(Tensor input, Tensor time, Tensor context, Tensor mask) {
        setInput(input);
        init(input, time, context, mask);
        output(time, context, mask);
    }

    @Override public void forward() { }
    @Override public void forward(Tensor input) { }
    @Override public void back() { diff(delta); }
    @Override public void back(Tensor delta) { setDelta(delta); diff(delta); }

    @Override
    public void update() {
        patchEmbedding.update();
        timeEmbedding.update();
        textProjection.update();
        for (MiniSoraTextBlock block : textBlocks) block.update();
        for (MiniSoraBlock block : blocks) block.update();
        finalLayer.update();
    }

    @Override
    public void accGrad(float scale) {
        patchEmbedding.accGrad(scale);
        timeEmbedding.accGrad(scale);
        textProjection.accGrad(scale);
        for (MiniSoraTextBlock block : textBlocks) block.accGrad(scale);
        for (MiniSoraBlock block : blocks) block.accGrad(scale);
        finalLayer.accGrad(scale);
    }

    public void saveModel(RandomAccessFile stream) throws IOException {
        patchEmbedding.saveModel(stream);
        timeEmbedding.saveModel(stream);
        textProjection.saveModel(stream);
        for (MiniSoraTextBlock block : textBlocks) block.saveModel(stream);
        for (MiniSoraBlock block : blocks) block.saveModel(stream);
        finalLayer.saveModel(stream);
    }

    public void loadModel(RandomAccessFile stream) throws IOException {
        patchEmbedding.loadModel(stream);
        timeEmbedding.loadModel(stream);
        textProjection.loadModel(stream);
        for (MiniSoraTextBlock block : textBlocks) block.loadModel(stream);
        for (MiniSoraBlock block : blocks) block.loadModel(stream);
        finalLayer.loadModel(stream);
    }

    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.mlp; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public void backTemp() { }
}
