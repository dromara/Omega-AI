package com.omega.engine.nn.layer.dit.minisora;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.engine.nn.layer.FullyLayer;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.active.SiLULayer;
import com.omega.engine.nn.layer.gpu.DiTAdaLNKernel;
import com.omega.engine.nn.layer.normalization.BNType;
import com.omega.engine.nn.layer.normalization.LNLayer;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

/** Video 3D self-attention -> text cross-attention -> SwiGLU FFN.
 * Self-attention/FFN retain Omega AdaLN-Zero; cross uses a normalized residual.
 * No RoPE is applied to cross Q/K (matching the MiniDance cross branch).
 */
public class MiniSoraCrossBlock extends Layer {

    private final int hiddenSize;
    private int batchSize;
    private int tokens;

    public final LNLayer norm1;
    public final MiniSoraSelfAttention attention;
    public final LNLayer crossNorm;
    public final MiniSoraCrossAttention crossAttention;
    public final LNLayer norm2;
    public final MiniSoraSwiGLUFFN mlp;
    public final SiLULayer modulationAct;
    public final FullyLayer adaLNModulation;

    private final DiTAdaLNKernel adaLNKernel;
    private Tensor shiftMsa;
    private Tensor scaleMsa;
    private Tensor gateMsa;
    private Tensor shiftMlp;
    private Tensor scaleMlp;
    private Tensor gateMlp;
    private Tensor attentionInput;
    private Tensor afterAttention;
    private Tensor afterCrossAttention;
    private Tensor crossResidualDelta;
    private Tensor mlpInput;
    private Tensor branchDelta;
    private Tensor residualDelta;
    private Tensor normDelta;
    private Tensor dShiftMsa;
    private Tensor dScaleMsa;
    private Tensor dGateMsa;
    private Tensor dShiftMlp;
    private Tensor dScaleMlp;
    private Tensor dGateMlp;
    private Tensor dModulation;

    public MiniSoraCrossBlock(int hiddenSize, int heads, int initialTokens, int textTokens,
                         float mlpRatio, Network network) {
        this.network = network;
        this.hiddenSize = hiddenSize;
        this.tokens = initialTokens;
        this.width = hiddenSize;
        this.oWidth = hiddenSize;
        norm1 = new LNLayer(1, 1, hiddenSize, false,
                BNType.fully_bn, network);
        attention = new MiniSoraSelfAttention(hiddenSize, heads,
                initialTokens, true, true, network);
        crossNorm = new LNLayer(1, 1, hiddenSize, true, BNType.fully_bn, network);
        crossAttention = new MiniSoraCrossAttention(hiddenSize, hiddenSize, heads,
                initialTokens, textTokens, true, true, network);
        norm2 = new LNLayer(1, 1, hiddenSize, false,
                BNType.fully_bn, network);
        int mlpHidden = ((int) (hiddenSize * mlpRatio * 2.0f / 3.0f) / 64) * 64;
        mlp = new MiniSoraSwiGLUFFN(hiddenSize, mlpHidden,
                hiddenSize, true, network);
        modulationAct = new SiLULayer(network);
        adaLNModulation = new FullyLayer(hiddenSize, hiddenSize * 6,
                true, network);
        // Self-attention/FFN gates start at zero. The cross residual is ungated,
        // as in MiniDance; FinalLayer still makes the initial prediction zero.
        adaLNModulation.weight.clearGPU();
        adaLNModulation.bias.clearGPU();
        adaLNKernel = new DiTAdaLNKernel(network.cudaManager);
    }

    @Override public void init() { init(input); }

    public void init(Tensor input) {
        if (input.number % tokens != 0) {
            throw new IllegalArgumentException(
                    "MiniSora Cross video input is not divisible by token count.");
        }
        number = input.number;
        batchSize = input.number / tokens;
        attentionInput = tokenTensor(attentionInput);
        afterAttention = tokenTensor(afterAttention);
        afterCrossAttention = tokenTensor(afterCrossAttention);
        mlpInput = tokenTensor(mlpInput);
        output = tokenTensor(output);
        shiftMsa = conditionTensor(shiftMsa);
        scaleMsa = conditionTensor(scaleMsa);
        gateMsa = conditionTensor(gateMsa);
        shiftMlp = conditionTensor(shiftMlp);
        scaleMlp = conditionTensor(scaleMlp);
        gateMlp = conditionTensor(gateMlp);
    }

    @Override
    public void initBack() {
        branchDelta = tokenTensor(branchDelta);
        residualDelta = tokenTensor(residualDelta);
        crossResidualDelta = tokenTensor(crossResidualDelta);
        normDelta = tokenTensor(normDelta);
        diff = tokenTensor(diff);
        dShiftMsa = conditionTensor(dShiftMsa);
        dScaleMsa = conditionTensor(dScaleMsa);
        dGateMsa = conditionTensor(dGateMsa);
        dShiftMlp = conditionTensor(dShiftMlp);
        dScaleMlp = conditionTensor(dScaleMlp);
        dGateMlp = conditionTensor(dGateMlp);
        // FullyLayer.backward expects delta to have the same logical layout as
        // its output: [B, 1, 1, 6 * hidden].  Keeping it as [B, 6, 1, hidden]
        // has the same element count, but makes FullyLayer's bias reduction use
        // B * 6 rows while its one-vector is only allocated for B rows.
        if (!sameShape(dModulation, batchSize, 1, 1, hiddenSize * 6)) {
            dModulation = Tensor.createGPUTensor(dModulation,
                    batchSize, 1, 1, hiddenSize * 6, true);
        }
    }

    private Tensor tokenTensor(Tensor value) {
        if (!sameShape(value, number, 1, 1, hiddenSize)) {
            return Tensor.createGPUTensor(value, number, 1, 1,
                    hiddenSize, true);
        }
        return value;
    }

    private Tensor conditionTensor(Tensor value) {
        if (!sameShape(value, batchSize, 1, 1, hiddenSize)) {
            return Tensor.createGPUTensor(value, batchSize, 1, 1,
                    hiddenSize, true);
        }
        return value;
    }

    private boolean sameShape(Tensor value, int n, int c, int h, int w) {
        return value != null && value.number == n && value.channel == c
                && value.height == h && value.width == w;
    }

    @Override public void initParam() { }
    @Override public void output() { }

    private void modulate(Tensor normalized, Tensor shift, Tensor scale,
                          Tensor result) {
        Tensor_OP().add(scale, 1.0f, scale);
        Tensor_OP().mul(normalized, scale, result,
                batchSize, tokens, 1, hiddenSize, 1);
        Tensor_OP().addAxis(result, shift, result,
                batchSize, tokens, 1, hiddenSize, 1);
    }

    public void output(Tensor timeEmbedding, Tensor context, Tensor cos, Tensor sin) {
        modulationAct.forward(timeEmbedding);
        adaLNModulation.forward(modulationAct.getOutput());
        adaLNKernel.split6(adaLNModulation.getOutput(), shiftMsa, scaleMsa,
                gateMsa, shiftMlp, scaleMlp, gateMlp,
                batchSize, hiddenSize);

        norm1.forward(input);
        modulate(norm1.getOutput(), shiftMsa, scaleMsa, attentionInput);
        attention.forward(attentionInput, cos, sin);
        Tensor_OP().mul(attention.getOutput(), gateMsa, afterAttention,
                batchSize, tokens, 1, hiddenSize, 1);
        Tensor_OP().add(input, afterAttention, afterAttention);

        crossNorm.forward(afterAttention);
        crossAttention.forward(crossNorm.getOutput(), context);
        Tensor_OP().add(afterAttention, crossAttention.getOutput(), afterCrossAttention);

        norm2.forward(afterCrossAttention);
        modulate(norm2.getOutput(), shiftMlp, scaleMlp, mlpInput);
        mlp.forward(mlpInput);
        Tensor_OP().mul(mlp.getOutput(), gateMlp, output,
                batchSize, tokens, 1, hiddenSize, 1);
        Tensor_OP().add(afterCrossAttention, output, output);
    }

    @Override public Tensor getOutput() { return output; }
    @Override public void diff() { }

    private void modulateBackward(Tensor normalized, Tensor scale,
                                  Tensor delta, Tensor dShift,
                                  Tensor dScale, Tensor dNormalized) {
        Tensor_OP().addAxisBack(dShift, delta,
                batchSize, tokens, 1, hiddenSize, 1);
        Tensor_OP().mul_right_back(normalized, delta, dScale,
                batchSize, tokens, 1, hiddenSize, 1);
        Tensor_OP().mul_left_back(scale, delta, dNormalized,
                batchSize, tokens, 1, hiddenSize, 1);
    }

    public void diff(Tensor delta) {
        initBack();
        setDelta(delta);

        Tensor_OP().mul_left_back(gateMlp, delta, branchDelta,
                batchSize, tokens, 1, hiddenSize, 1);
        mlp.back(branchDelta);
        Tensor_OP().mul_right_back(mlp.getOutput(), delta, dGateMlp,
                batchSize, tokens, 1, hiddenSize, 1);
        modulateBackward(norm2.getOutput(), scaleMlp, mlp.diff,
                dShiftMlp, dScaleMlp, normDelta);
        norm2.back(normDelta);
        Tensor_OP().add(delta, norm2.diff, crossResidualDelta);

        crossAttention.back(crossResidualDelta);
        crossNorm.back(crossAttention.diff);
        Tensor_OP().add(crossResidualDelta, crossNorm.diff, residualDelta);

        Tensor_OP().mul_left_back(gateMsa, residualDelta, branchDelta,
                batchSize, tokens, 1, hiddenSize, 1);
        attention.back(branchDelta);
        Tensor_OP().mul_right_back(attention.getOutput(), residualDelta,
                dGateMsa, batchSize, tokens, 1, hiddenSize, 1);
        modulateBackward(norm1.getOutput(), scaleMsa, attention.diff,
                dShiftMsa, dScaleMsa, normDelta);
        norm1.back(normDelta);
        Tensor_OP().add(residualDelta, norm1.diff, diff);

        adaLNKernel.set6(dModulation, dShiftMsa, dScaleMsa, dGateMsa,
                dShiftMlp, dScaleMlp, dGateMlp, batchSize, hiddenSize);
        adaLNModulation.back(dModulation);
        modulationAct.back(adaLNModulation.diff);
    }

    public Tensor getTimeEmbeddingDiff() { return modulationAct.diff; }

    /** MiniSoraCrossAttention sums K- and V-projection input derivatives here. */
    public Tensor getContextDiff() { return crossAttention.kLinerLayer.diff; }

    public void forward(Tensor input, Tensor timeEmbedding, Tensor context, Tensor cos,
                        Tensor sin) {
        tokens = input.number / timeEmbedding.number;
        attention.setTime(tokens);
        crossAttention.setSequenceLengths(tokens, context.number / timeEmbedding.number);
        setInput(input);
        init(input);
        output(timeEmbedding, context, cos, sin);
    }

    @Override public void forward() { }
    @Override public void forward(Tensor input) { }
    @Override public void back() { diff(delta); }
    @Override public void back(Tensor delta) { diff(delta); }

    @Override
    public void update() {
        norm1.update();
        attention.update();
        crossNorm.update();
        crossAttention.update();
        norm2.update();
        mlp.update();
        adaLNModulation.update();
    }

    @Override
    public void accGrad(float scale) {
        norm1.accGrad(scale);
        attention.accGrad(scale);
        crossNorm.accGrad(scale);
        crossAttention.accGrad(scale);
        norm2.accGrad(scale);
        mlp.accGrad(scale);
        adaLNModulation.accGrad(scale);
    }

    public void saveModel(RandomAccessFile stream) throws IOException {
        norm1.saveModel(stream);
        attention.saveModel(stream);
        crossNorm.saveModel(stream);
        crossAttention.saveModel(stream);
        norm2.saveModel(stream);
        mlp.saveModel(stream);
        adaLNModulation.saveModel(stream);
    }

    public void loadModel(RandomAccessFile stream) throws IOException {
        norm1.loadModel(stream, 1, 1, hiddenSize, BNType.fully_bn);
        attention.loadModel(stream);
        crossNorm.loadModel(stream, 1, 1, hiddenSize, BNType.fully_bn);
        crossAttention.loadModel(stream);
        norm2.loadModel(stream, 1, 1, hiddenSize, BNType.fully_bn);
        mlp.loadModel(stream);
        adaLNModulation.loadModel(stream);
    }

    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.mlp; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public void backTemp() { }
}
