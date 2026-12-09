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

/** Independent video-only trunk. Text is refined once and read by every cross block. */
public final class MiniSoraCrossDiTMain extends Layer {
    public final MiniSoraConfig config;
    public final MiniSoraVideoPatchEmbedding patchEmbedding;
    public final DiTOrgTimeEmbeddingLayer timeEmbedding;
    public final MiniSoraTextProjection textProjection;
    public final List<MiniSoraTextBlock> textBlocks = new ArrayList<MiniSoraTextBlock>();
    public final List<MiniSoraCrossBlock> blocks = new ArrayList<MiniSoraCrossBlock>();
    public final MiniSoraFinalLayer finalLayer;
    private final MiniSoraKernel kernel;
    private final Map<Integer, Tensor[]> videoRopeCache = new HashMap<Integer, Tensor[]>();
    private Tensor scaledTime, textCos, textSin, videoCos, videoSin;
    private Tensor textDelta, timeDelta;
    private int videoTokenCount;

    public MiniSoraCrossDiTMain(MiniSoraConfig config, Network network) {
        this.config = config;
        this.network = network;
        patchEmbedding = new MiniSoraVideoPatchEmbedding(config.inChannels,
                config.latentHeight, config.latentWidth, config.hiddenSize, config.patchSize, network);
        timeEmbedding = new DiTOrgTimeEmbeddingLayer(1000, 256, config.hiddenSize, true, network);
        textProjection = new MiniSoraTextProjection(config.textDim, config.hiddenSize, network);
        for (int i = 0; i < config.textDepth; i++)
            textBlocks.add(new MiniSoraTextBlock(config.hiddenSize, config.heads,
                    config.textTokens, config.mlpRatio, network));
        int initialTokens = config.maxFrames * (config.latentHeight / config.patchSize)
                * (config.latentWidth / config.patchSize);
        for (int i = 0; i < config.depth; i++)
            blocks.add(new MiniSoraCrossBlock(config.hiddenSize, config.heads,
                    initialTokens, config.textTokens, config.mlpRatio, network));
        finalLayer = new MiniSoraFinalLayer(config.inChannels, config.hiddenSize, config.patchSize, network);
        kernel = new MiniSoraKernel(network.cudaManager);
        oChannel = config.inChannels; oHeight = config.latentHeight; oWidth = config.latentWidth;
    }

    private void init(Tensor input, Tensor time, Tensor context, Tensor mask) {
        number = input.number;
        int frames = input.channel / config.inChannels;
        if (number <= 0 || frames <= 0 || frames > config.maxFrames
                || input.channel != frames * config.inChannels
                || input.height != config.latentHeight || input.width != config.latentWidth
                || time.dataLength != number || context.number != number * config.textTokens
                || context.channel != 1 || context.height != 1 || context.width != config.textDim
                || mask.dataLength != number * config.textTokens)
            throw new IllegalArgumentException("Invalid MiniSora Cross latent/time/text/mask shapes.");
        int gh = config.latentHeight / config.patchSize, gw = config.latentWidth / config.patchSize;
        videoTokenCount = frames * gh * gw;
        if (scaledTime == null || scaledTime.number != number)
            scaledTime = Tensor.createGPUTensor(scaledTime, number, 1, 1, 1, true);
        if (textCos == null) {
            Tensor[] rope = MiniSoraRoPE1D.create(config.textTokens,
                    config.hiddenSize / config.heads, config.ropeTheta);
            textCos = rope[0]; textSin = rope[1];
        }
        Tensor[] rope = videoRopeCache.get(frames);
        if (rope == null) {
            rope = MiniSoraRoPE3D.create(frames, gh, gw,
                    config.hiddenSize / config.heads, config.ropeTheta);
            videoRopeCache.put(frames, rope);
        }
        videoCos = rope[0]; videoSin = rope[1];
    }

    public void forward(Tensor input, Tensor time, Tensor context, Tensor mask) {
        setInput(input);
        init(input, time, context, mask);
        patchEmbedding.forward(input);
        kernel.scaleTimestep(time, scaledTime, 1000.0f);
        timeEmbedding.forward(scaledTime);
        // Preserve the existing learned padding replacement before text refinement.
        textProjection.forward(context, mask);
        Tensor text = textProjection.getOutput();
        for (MiniSoraTextBlock block : textBlocks) {
            block.forward(text, textCos, textSin);
            text = block.getOutput();
        }
        Tensor video = patchEmbedding.getOutput();
        for (MiniSoraCrossBlock block : blocks) {
            block.forward(video, timeEmbedding.getOutput(), text, videoCos, videoSin);
            video = block.getOutput();
        }
        finalLayer.forward(video, timeEmbedding.getOutput(), patchEmbedding.getFrames(),
                patchEmbedding.getGridHeight(), patchEmbedding.getGridWidth());
        output = finalLayer.getOutput();
    }

    @Override public void initBack() {
        if (textDelta == null || textDelta.number != number * config.textTokens)
            textDelta = Tensor.createGPUTensor(textDelta, number * config.textTokens,
                    1, 1, config.hiddenSize, true);
        if (timeDelta == null || timeDelta.number != number)
            timeDelta = Tensor.createGPUTensor(timeDelta, number, 1, 1, config.hiddenSize, true);
        textDelta.clearGPU(); timeDelta.clearGPU();
    }

    @Override public void back(Tensor delta) {
        setDelta(delta);
        initBack();
        finalLayer.back(delta);
        Tensor videoDelta = finalLayer.diff;
        for (int i = blocks.size() - 1; i >= 0; i--) {
            MiniSoraCrossBlock block = blocks.get(i);
            block.back(videoDelta);
            // Every block reads the same text tensor: SUM all K and V paths.
            Tensor_OP().add(textDelta, block.getContextDiff(), textDelta);
            Tensor_OP().add(timeDelta, block.getTimeEmbeddingDiff(), timeDelta);
            videoDelta = block.diff;
        }
        Tensor contextDelta = textDelta;
        for (int i = textBlocks.size() - 1; i >= 0; i--) {
            MiniSoraTextBlock block = textBlocks.get(i);
            block.back(contextDelta);
            contextDelta = block.diff;
        }
        textProjection.back(contextDelta);
        patchEmbedding.back(videoDelta);
        Tensor_OP().add(timeDelta, finalLayer.getTimeEmbeddingDiff(), timeDelta);
        timeEmbedding.back(timeDelta);
        diff = patchEmbedding.diff;
    }

    @Override public void update() {
        patchEmbedding.update(); timeEmbedding.update(); textProjection.update();
        for (MiniSoraTextBlock block : textBlocks) block.update();
        for (MiniSoraCrossBlock block : blocks) block.update();
        finalLayer.update();
    }
    @Override public void accGrad(float scale) {
        patchEmbedding.accGrad(scale); timeEmbedding.accGrad(scale); textProjection.accGrad(scale);
        for (MiniSoraTextBlock block : textBlocks) block.accGrad(scale);
        for (MiniSoraCrossBlock block : blocks) block.accGrad(scale);
        finalLayer.accGrad(scale);
    }
    public void saveModel(RandomAccessFile out) throws IOException {
        patchEmbedding.saveModel(out); timeEmbedding.saveModel(out); textProjection.saveModel(out);
        for (MiniSoraTextBlock block : textBlocks) block.saveModel(out);
        for (MiniSoraCrossBlock block : blocks) block.saveModel(out);
        finalLayer.saveModel(out);
    }
    public void loadModel(RandomAccessFile in) throws IOException {
        patchEmbedding.loadModel(in); timeEmbedding.loadModel(in); textProjection.loadModel(in);
        for (MiniSoraTextBlock block : textBlocks) block.loadModel(in);
        for (MiniSoraCrossBlock block : blocks) block.loadModel(in);
        finalLayer.loadModel(in);
    }
    @Override public Tensor getOutput() { return output; }
    @Override public void init() { }
    @Override public void initParam() { }
    @Override public void output() { }
    @Override public void diff() { back(delta); }
    @Override public void forward() { throw new UnsupportedOperationException("Time/text/mask required."); }
    @Override public void forward(Tensor input) { forward(); }
    @Override public void back() { back(delta); }
    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.mlp; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public void backTemp() { }
}
