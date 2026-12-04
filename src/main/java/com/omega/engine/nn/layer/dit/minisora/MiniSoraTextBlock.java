package com.omega.engine.nn.layer.dit.minisora;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.normalization.BNType;
import com.omega.engine.nn.layer.normalization.RMSLayer;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

/** T5 token refinement block with 1D RoPE on Q/K. */
public final class MiniSoraTextBlock extends Layer {

    private final int hiddenSize;
    private final int tokens;

    public final RMSLayer norm1;
    public final MiniSoraSelfAttention attention;
    public final RMSLayer norm2;
    public final MiniSoraSwiGLUFFN mlp;

    private Tensor afterAttention;
    private Tensor residualDelta;
    private Tensor cos;
    private Tensor sin;

    public MiniSoraTextBlock(int hiddenSize, int heads, int tokens,
                             float mlpRatio, Network network) {
        this.network = network;
        this.hiddenSize = hiddenSize;
        this.tokens = tokens;
        this.width = hiddenSize;
        this.oWidth = hiddenSize;
        norm1 = new RMSLayer(1, 1, hiddenSize, true,
                BNType.fully_bn, network);
        attention = new MiniSoraSelfAttention(hiddenSize, heads, tokens,
                true, true, network);
        norm2 = new RMSLayer(1, 1, hiddenSize, true,
                BNType.fully_bn, network);
        int mlpHidden = ((int) (hiddenSize * mlpRatio * 2.0f / 3.0f) / 64) * 64;
        mlp = new MiniSoraSwiGLUFFN(hiddenSize, mlpHidden,
                hiddenSize, true, network);
    }

    @Override public void init() { init(input); }

    private void init(Tensor value) {
        if (value.number % tokens != 0) {
            throw new IllegalArgumentException("Text input must be [B*T,D].");
        }
        number = value.number;
        if (afterAttention == null || afterAttention.number != number) {
            afterAttention = Tensor.createGPUTensor(afterAttention,
                    value.shape(), true);
            output = Tensor.createGPUTensor(output, value.shape(), true);
        }
    }

    @Override public void initBack() {
        if (residualDelta == null
                || residualDelta.number != input.number) {
            residualDelta = Tensor.createGPUTensor(residualDelta,
                    input.shape(), true);
        }
    }

    @Override public void initParam() { }

    @Override
    public void output() {
        norm1.forward(input);
        attention.forward(norm1.getOutput(), cos, sin);
        Tensor_OP().add(input, attention.getOutput(), afterAttention);
        norm2.forward(afterAttention);
        mlp.forward(norm2.getOutput());
        Tensor_OP().add(afterAttention, mlp.getOutput(), output);
    }

    @Override public Tensor getOutput() { return output; }

    @Override
    public void diff() {
        initBack();
        mlp.back(delta);
        norm2.back(mlp.diff);
        Tensor_OP().add(delta, norm2.diff, residualDelta);
        attention.back(residualDelta);
        norm1.back(attention.diff);
        Tensor_OP().add(residualDelta, norm1.diff, norm1.diff);
        diff = norm1.diff;
    }

    public void forward(Tensor input, Tensor cos, Tensor sin) {
        this.cos = cos;
        this.sin = sin;
        setInput(input);
        init(input);
        output();
    }

    @Override public void forward() { }
    @Override public void forward(Tensor input) {
        throw new UnsupportedOperationException("Text RoPE required.");
    }
    @Override public void back() { setDelta(); diff(); }
    @Override public void back(Tensor delta) { setDelta(delta); diff(); }

    @Override
    public void update() {
        norm1.update();
        attention.update();
        norm2.update();
        mlp.update();
    }

    @Override
    public void accGrad(float scale) {
        norm1.accGrad(scale);
        attention.accGrad(scale);
        norm2.accGrad(scale);
        mlp.accGrad(scale);
    }

    public void saveModel(RandomAccessFile stream) throws IOException {
        norm1.saveModel(stream);
        attention.saveModel(stream);
        norm2.saveModel(stream);
        mlp.saveModel(stream);
    }

    public void loadModel(RandomAccessFile stream) throws IOException {
        norm1.loadModel(stream, 1, 1, hiddenSize, BNType.fully_bn);
        attention.loadModel(stream);
        norm2.loadModel(stream, 1, 1, hiddenSize, BNType.fully_bn);
        mlp.loadModel(stream);
    }

    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.mutli_head_attention; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public void backTemp() { }
}
