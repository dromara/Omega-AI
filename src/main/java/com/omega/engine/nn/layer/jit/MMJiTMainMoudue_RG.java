package com.omega.engine.nn.layer.jit;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.ArrayList;
import java.util.List;

import com.omega.engine.nn.layer.DropoutLayer;
import com.omega.engine.nn.layer.FullyLayer;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.dit.flux.REPAMLPLayer;
import com.omega.engine.nn.layer.dit.mmjit.JiTCaptionEmbeddingLayer;
import com.omega.engine.nn.layer.dit.mmjit.PlainTextBlock;
import com.omega.engine.nn.layer.dit.mmjit.rg.MMJiTFlashBlock;
import com.omega.engine.nn.layer.dit.mmjit.rg.MMJiTRGDecoderBlock;
import com.omega.engine.nn.layer.dit.mmjit.rg.RepresentationBottleneckLayer;
import com.omega.engine.nn.layer.normalization.BNType;
import com.omega.engine.nn.layer.normalization.RMSLayer;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterFactory;

/**
 * RG-B image transformer: 12 MMJiT encoders, low-rank representation, and
 * 6 token-wise AdaLN-Zero MMJiT decoders.
 */
public class MMJiTMainMoudue_RG extends Layer {

    public final int inChannel;
    public final int width;
    public final int height;
    public final int patchSize;
    public final int bottleneckDim;
    public final int hiddenSize;
    public final int headNum;
    public final int textDepth;
    public final int encoderDepth;
    public final int decoderDepth;
    public final int textEmbedDim;
    public final int maxContextLen;
    public final int alignEncoderBlock;
    public final int representationRank;
    public final int zDim;

    public BottleneckPatchEmbed encoderPatchEmbed;
    public BottleneckPatchEmbed decoderPatchEmbed;
    public JiTCaptionEmbeddingLayer labelEmbed;
    public List<PlainTextBlock> textBlocks;
    public List<MMJiTFlashBlock> encoderBlocks;
    public RepresentationBottleneckLayer representationBottleneck;
    public DropoutLayer representationDropout;
    public List<MMJiTRGDecoderBlock> decoderBlocks;
    public REPAMLPLayer zMlp;
    public RMSLayer finalNorm;
    public FullyLayer finalLayer;

    private Tensor posEmbed;
    private Tensor textGrad;
    private Tensor representationGrad;
    private Tensor nullRepresentation;
    private boolean representationEnabled = true;
    private int[] patchShape;
    private int[] imageShape;

    public MMJiTMainMoudue_RG(int inChannel, int width, int height, int patchSize,
            int bottleneckDim, int hiddenSize, int headNum, int zDim, int textDepth,
            int encoderDepth, int decoderDepth, int textEmbedDim, int maxContextLen,
            int alignEncoderBlock, int representationRank, float representationDropoutProb,
            float labelDropout, Network network) {
        if (alignEncoderBlock < 1 || alignEncoderBlock > encoderDepth) {
            throw new IllegalArgumentException("alignEncoderBlock must be in [1, encoderDepth].");
        }
        this.network = network;
        this.setUpdater(UpdaterFactory.create(network));
        this.inChannel = inChannel;
        this.width = width;
        this.height = height;
        this.patchSize = patchSize;
        this.bottleneckDim = bottleneckDim;
        this.hiddenSize = hiddenSize;
        this.headNum = headNum;
        this.zDim = zDim;
        this.textDepth = textDepth;
        this.encoderDepth = encoderDepth;
        this.decoderDepth = decoderDepth;
        this.textEmbedDim = textEmbedDim;
        this.maxContextLen = maxContextLen;
        this.alignEncoderBlock = alignEncoderBlock;
        this.representationRank = representationRank;
        this.oChannel = inChannel;
        this.oHeight = height;
        this.oWidth = width;

        encoderPatchEmbed = new BottleneckPatchEmbed(inChannel, width, bottleneckDim,
                hiddenSize, patchSize, true, network);
        decoderPatchEmbed = new BottleneckPatchEmbed(inChannel, width, bottleneckDim,
                hiddenSize, patchSize, true, network);
        labelEmbed = new JiTCaptionEmbeddingLayer(textEmbedDim, hiddenSize,
                maxContextLen, labelDropout, false, network);

        textBlocks = new ArrayList<PlainTextBlock>();
        for (int i = 0; i < textDepth; i++) {
            textBlocks.add(new PlainTextBlock(hiddenSize, maxContextLen, headNum,
                    true, true, network));
        }

        int imageTokens = encoderPatchEmbed.oChannel;
        encoderBlocks = new ArrayList<MMJiTFlashBlock>();
        for (int i = 0; i < encoderDepth; i++) {
            encoderBlocks.add(new MMJiTFlashBlock(hiddenSize, headNum, imageTokens,
                    maxContextLen, true, true, false, network));
        }

        zMlp = new REPAMLPLayer(hiddenSize, 2048, zDim, true, network);
        representationBottleneck = new RepresentationBottleneckLayer(hiddenSize,
                representationRank, network);
        representationDropout = new DropoutLayer(representationDropoutProb, network);

        decoderBlocks = new ArrayList<MMJiTRGDecoderBlock>();
        for (int i = 0; i < decoderDepth; i++) {
            decoderBlocks.add(new MMJiTRGDecoderBlock(hiddenSize, headNum, imageTokens,
                    maxContextLen, true, true, false, network));
        }

        finalNorm = new RMSLayer(1, 1, hiddenSize, false, BNType.fully_bn, network);
        finalLayer = new FullyLayer(hiddenSize, patchSize * patchSize * inChannel, true, network);
        finalLayer.weight.clearGPU();
        finalLayer.bias.clearGPU();
    }

    @Override
    public void init() {
        this.number = input.number;
        if (output == null || output.number != number) {
            output = Tensor.createGPUTensor(output, number, oChannel, oHeight, oWidth, true);
        }
        if (posEmbed == null) {
            posEmbed = new Tensor(1, encoderPatchEmbed.oChannel, 1, hiddenSize,
                    MMJiTMainMoudue_REPA.sincos2d(hiddenSize, width / patchSize), true);
        }
        if (encoderPatchEmbed.getOutput() != null) {
            encoderPatchEmbed.getOutput().viewOrg();
        }
        if (decoderPatchEmbed.getOutput() != null) {
            decoderPatchEmbed.getOutput().viewOrg();
        }
    }

    @Override
    public void initBack() {
        int imageTokens = encoderPatchEmbed.oChannel;
        if (textGrad == null || textGrad.number != number * maxContextLen) {
            textGrad = Tensor.createGPUTensor(textGrad, number * maxContextLen, 1, 1, hiddenSize, true);
            representationGrad = Tensor.createGPUTensor(representationGrad,
                    number * imageTokens, 1, 1, hiddenSize, true);
        }
        textGrad.clearGPU();
        representationGrad.clearGPU();
    }

    @Override
    public void initParam() {
    }

    @Override
    public void output() {
    }

    public void output(Tensor text, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d) {
        encoderPatchEmbed.forward(input);
        decoderPatchEmbed.forward(input);
        Tensor_OP().addAxis(encoderPatchEmbed.getOutput(), posEmbed,
                encoderPatchEmbed.getOutput(), posEmbed.channel * posEmbed.width);
        Tensor_OP().addAxis(decoderPatchEmbed.getOutput(), posEmbed,
                decoderPatchEmbed.getOutput(), posEmbed.channel * posEmbed.width);

        labelEmbed.forward(text);
        Tensor context = labelEmbed.getOutput();
        for (PlainTextBlock block : textBlocks) {
            block.forward(context, cos1d, sin1d);
            context = block.getOutput();
        }

        Tensor encoder = encoderPatchEmbed.getOutput().view(
                number * encoderPatchEmbed.oChannel, 1, 1, hiddenSize);
        for (int i = 0; i < encoderDepth; i++) {
            MMJiTFlashBlock block = encoderBlocks.get(i);
            block.forward(encoder, context, cos1d, sin1d, cos2d, sin2d);
            encoder = block.getOutput();
            context = block.context_block.getOutput();
            if (network.RUN_MODEL == RunModel.TRAIN && i == alignEncoderBlock - 1) {
                zMlp.forward(encoder);
            }
        }

        representationBottleneck.forward(encoder);
        representationDropout.forward(representationBottleneck.getOutput());
        Tensor representation = representationDropout.getOutput();
        if (!representationEnabled) {
            nullRepresentation = Tensor.createGPUTensor(nullRepresentation,
                    representation.shape(), true);
            nullRepresentation.clearGPU();
            representation = nullRepresentation;
        }

        Tensor decoder = decoderPatchEmbed.getOutput().view(
                number * decoderPatchEmbed.oChannel, 1, 1, hiddenSize);
        for (MMJiTRGDecoderBlock block : decoderBlocks) {
            block.forward(decoder, context, representation, cos1d, sin1d, cos2d, sin2d);
            decoder = block.getOutput();
            context = block.context_block.getOutput();
        }

        finalNorm.forward(decoder);
        finalLayer.forward(finalNorm.getOutput());

        if (patchShape == null) {
            int h = height / patchSize;
            int w = width / patchSize;
            patchShape = new int[] {number, h, w, patchSize, patchSize, oChannel};
            imageShape = new int[] {number, oChannel, h, patchSize, w, patchSize};
        }
        Tensor_OP().permute(finalLayer.getOutput(), output, patchShape, imageShape,
                new int[] {0, 5, 1, 3, 2, 4});
    }

    @Override
    public void diff() {
    }

    public void diff(Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d) {
        Tensor_OP().permute(delta, finalLayer.getOutput(), imageShape, patchShape,
                new int[] {0, 2, 4, 3, 5, 1});
        finalLayer.back(finalLayer.getOutput());
        finalNorm.back(finalLayer.diff);

        Tensor imageDelta = finalNorm.diff;
        Tensor contextDelta = textGrad;
        for (int i = decoderDepth - 1; i >= 0; i--) {
            MMJiTRGDecoderBlock block = decoderBlocks.get(i);
            block.back(imageDelta, contextDelta, representationGrad,
                    cos1d, sin1d, cos2d, sin2d);
            imageDelta = block.diff;
            contextDelta = block.context_block.diff;
        }
        decoderPatchEmbed.back(imageDelta);

        representationDropout.back(representationGrad);
        representationBottleneck.back(representationDropout.diff);
        imageDelta = representationBottleneck.diff;

        for (int i = encoderDepth - 1; i >= 0; i--) {
            if (i == alignEncoderBlock - 1) {
                Tensor_OP().add(imageDelta, zMlp.diff, imageDelta);
            }
            MMJiTFlashBlock block = encoderBlocks.get(i);
            block.back(imageDelta, contextDelta, cos1d, sin1d, cos2d, sin2d);
            imageDelta = block.diff;
            contextDelta = block.context_block.diff;
        }

        for (int i = textDepth - 1; i >= 0; i--) {
            PlainTextBlock block = textBlocks.get(i);
            block.back(contextDelta, cos1d, sin1d);
            contextDelta = block.diff;
        }
        labelEmbed.back(contextDelta);
        encoderPatchEmbed.back(imageDelta);
        Tensor_OP().add(encoderPatchEmbed.diff, decoderPatchEmbed.diff, encoderPatchEmbed.diff);
        diff = encoderPatchEmbed.diff;
    }

    public void forward(Tensor input, Tensor text, Tensor cos1d, Tensor sin1d,
            Tensor cos2d, Tensor sin2d) {
        setInput(input);
        init();
        output(text, cos1d, sin1d, cos2d, sin2d);
    }

    public void back(Tensor delta, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d) {
        initBack();
        setDelta(delta);
        diff(cos1d, sin1d, cos2d, sin2d);
    }

    public Tensor getZ() {
        return zMlp.getOutput();
    }

    public void setZGrad(Tensor delta) {
        zMlp.back(delta);
    }

    public Tensor getRepresentation() {
        return representationBottleneck.getOutput();
    }

    public void setRepresentationEnabled(boolean enabled) {
        this.representationEnabled = enabled;
    }

    @Override
    public void update() {
        encoderPatchEmbed.update();
        decoderPatchEmbed.update();
        labelEmbed.update();
        for (PlainTextBlock block : textBlocks) block.update();
        for (MMJiTFlashBlock block : encoderBlocks) block.update();
        zMlp.update();
        representationBottleneck.update();
        for (MMJiTRGDecoderBlock block : decoderBlocks) block.update();
        finalNorm.update();
        finalLayer.update();
    }

    @Override
    public void accGrad(float scale) {
        encoderPatchEmbed.accGrad(scale);
        decoderPatchEmbed.accGrad(scale);
        labelEmbed.accGrad(scale);
        for (PlainTextBlock block : textBlocks) block.accGrad(scale);
        for (MMJiTFlashBlock block : encoderBlocks) block.accGrad(scale);
        zMlp.accGrad(scale);
        representationBottleneck.accGrad(scale);
        for (MMJiTRGDecoderBlock block : decoderBlocks) block.accGrad(scale);
        finalNorm.accGrad(scale);
        finalLayer.accGrad(scale);
    }

    public void saveModel(RandomAccessFile outputStream) throws IOException {
        encoderPatchEmbed.saveModel(outputStream);
        decoderPatchEmbed.saveModel(outputStream);
        labelEmbed.saveModel(outputStream);
        for (PlainTextBlock block : textBlocks) block.saveModel(outputStream);
        for (MMJiTFlashBlock block : encoderBlocks) block.saveModel(outputStream);
        zMlp.saveModel(outputStream);
        representationBottleneck.saveModel(outputStream);
        for (MMJiTRGDecoderBlock block : decoderBlocks) block.saveModel(outputStream);
        finalNorm.saveModel(outputStream);
        finalLayer.saveModel(outputStream);
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
        encoderPatchEmbed.loadModel(inputStream);
        decoderPatchEmbed.loadModel(inputStream);
        labelEmbed.loadModel(inputStream);
        for (PlainTextBlock block : textBlocks) block.loadModel(inputStream);
        for (MMJiTFlashBlock block : encoderBlocks) block.loadModel(inputStream);
        zMlp.loadModel(inputStream);
        representationBottleneck.loadModel(inputStream);
        for (MMJiTRGDecoderBlock block : decoderBlocks) block.loadModel(inputStream);
        finalNorm.loadModel(inputStream, 1, 1, hiddenSize, BNType.fully_bn);
        finalLayer.loadModel(inputStream);
    }

    @Override public Tensor getOutput() { return output; }
    @Override public void forward() { }
    @Override public void back() { }
    @Override public void forward(Tensor input) { }
    @Override public void back(Tensor delta) { }
    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.mlp; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public void backTemp() { }
}
