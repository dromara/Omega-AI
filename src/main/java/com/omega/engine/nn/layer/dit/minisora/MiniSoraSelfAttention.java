package com.omega.engine.nn.layer.dit.minisora;

import static jcuda.jcublas.cublasOperation.CUBLAS_OP_N;
import static jcuda.jcublas.cublasOperation.CUBLAS_OP_T;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.common.utils.RandomUtils;
import com.omega.engine.gpu.cudnn.SoftmaxCudnnKernel;
import com.omega.engine.nn.layer.FullyLayer;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.gpu.AttentionKernel;
import com.omega.engine.nn.layer.gpu.CudnnFlashAttentionKernel;
import com.omega.engine.nn.layer.gpu.RoPEKernel;
import com.omega.engine.nn.layer.normalization.BNType;
import com.omega.engine.nn.layer.normalization.RMSLayer;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterFactory;

/**
 * MiniSora self-attention with MiniT2I-style split-half RoPE and dynamic
 * token counts.  The caller supplies either a text-only 1D table or a joint
 * [text 1D, video 3D] table.  RoPE is applied to each block's newly projected
 * Q/K tensors; V is intentionally left unchanged.
 */
public class MiniSoraSelfAttention extends Layer {

    private final int embedDim;
    private final int heads;
    private final int headDim;
    private final boolean qkNormEnabled;
    private int tokens;
    private int batch;

    public final RMSLayer qNorm;
    public final RMSLayer kNorm;
    public final FullyLayer qLinerLayer;
    public final FullyLayer kLinerLayer;
    public final FullyLayer vLinerLayer;
    public final FullyLayer oLinerLayer;

    private final AttentionKernel attentionKernel;
    private final RoPEKernel ropeKernel;
    private SoftmaxCudnnKernel softmaxKernel;
    private CudnnFlashAttentionKernel flashAttention;
    private int flashBatch = -1;
    private int flashTokens = -1;

    private Tensor q;
    private Tensor k;
    private Tensor v;
    private Tensor rotatedQ;
    private Tensor rotatedK;
    private Tensor dq;
    private Tensor dk;
    private Tensor dv;
    private Tensor workspace;
    private Tensor attentionOutput;
    private Tensor probabilities;
    private Tensor attentionDelta;
    private Tensor merged;
    private final int[] permutation = {0, 2, 1, 3};
    private Tensor cos;
    private Tensor sin;

    public MiniSoraSelfAttention(int embedDim, int heads, int initialTokens,
                                 boolean bias, boolean qkNorm, Network network) {
        if (embedDim % heads != 0) {
            throw new IllegalArgumentException("embedDim must be divisible by heads.");
        }
        this.network = network;
        this.setUpdater(UpdaterFactory.create(network));
        this.embedDim = embedDim;
        this.heads = heads;
        this.headDim = embedDim / heads;
        this.tokens = initialTokens;
        this.qkNormEnabled = qkNorm;
        this.width = embedDim;
        this.oWidth = embedDim;
        qNorm = qkNorm ? new RMSLayer(1, 1, headDim, true, BNType.fully_bn, network) : null;
        kNorm = qkNorm ? new RMSLayer(1, 1, headDim, true, BNType.fully_bn, network) : null;
        qLinerLayer = linear(embedDim, embedDim, bias);
        kLinerLayer = linear(embedDim, embedDim, bias);
        vLinerLayer = linear(embedDim, embedDim, bias);
        oLinerLayer = linear(embedDim, embedDim, bias);
        attentionKernel = new AttentionKernel(cuda());
        ropeKernel = new RoPEKernel(cuda());
        softmaxKernel = new SoftmaxCudnnKernel(tokens, 1, 1, cuda());
    }

    private FullyLayer linear(int inputSize, int outputSize, boolean bias) {
        FullyLayer layer = new FullyLayer(inputSize, outputSize, bias, network);
        RandomUtils.xavier_uniform(layer.weight, 1, inputSize, outputSize);
        if (layer.bias != null) layer.bias.clearGPU();
        return layer;
    }

    public void setTime(int value) {
        if (value <= 0) throw new IllegalArgumentException("tokens must be positive.");
        if (tokens != value) {
            tokens = value;
            softmaxKernel = new SoftmaxCudnnKernel(tokens, 1, 1, cuda());
            closeFlashAttention();
        }
    }

    private void ensureFlashAttention() {
        if (!useFlashAttention()) {
            closeFlashAttention();
            return;
        }
        if (flashAttention == null || flashBatch != batch || flashTokens != tokens) {
            closeFlashAttention();
            flashAttention = new CudnnFlashAttentionKernel(batch, heads, tokens, headDim);
            flashBatch = batch;
            flashTokens = tokens;
        }
    }

    private void closeFlashAttention() {
        if (flashAttention != null) flashAttention.close();
        flashAttention = null;
        flashBatch = -1;
        flashTokens = -1;
    }

    private boolean useFlashAttention() {
        return network.CUDNN_SDPA && tokens >= 64
                && CudnnFlashAttentionKernel.isLoaded();
    }

    @Override public void init() { init(input); }

    private void init(Tensor value) {
        restoreAttentionViews();
        if (value.number % tokens != 0) {
            throw new IllegalArgumentException("Self-attention input is not divisible by tokens.");
        }
        number = value.number;
        batch = number / tokens;
        restoreProjectionViews();
        if (q == null || q.number != batch || q.height != tokens) {
            q = Tensor.createGPUTensor(q, batch, heads, tokens,
                    headDim, true);
            k = Tensor.createGPUTensor(k, batch, heads, tokens,
                    headDim, true);
            v = Tensor.createGPUTensor(v, batch, heads, tokens,
                    headDim, true);
            rotatedQ = Tensor.createGPUTensor(rotatedQ, batch, heads,
                    tokens, headDim, true);
            rotatedK = Tensor.createGPUTensor(rotatedK, batch, heads,
                    tokens, headDim, true);
            dq = Tensor.createGPUTensor(dq, batch, heads, tokens,
                    headDim, true);
            dk = Tensor.createGPUTensor(dk, batch, heads, tokens,
                    headDim, true);
            dv = Tensor.createGPUTensor(dv, batch, heads, tokens,
                    headDim, true);
            attentionOutput = Tensor.createGPUTensor(attentionOutput,
                    batch, heads, tokens, headDim, true);
            merged = Tensor.createGPUTensor(merged, number, 1, 1,
                    embedDim, true);
        }
        ensureFlashAttention();
        if (!isUsingFlashAttention()) {
            if (workspace == null || workspace.number != batch
                    || workspace.height != tokens) {
                workspace = Tensor.createGPUTensor(workspace, batch, heads,
                        tokens, tokens, true);
                probabilities = Tensor.createGPUTensor(probabilities,
                        batch, heads, tokens, tokens, true);
                attentionDelta = Tensor.createGPUTensor(attentionDelta,
                        batch, heads, tokens, tokens, true);
            }
        }
        resizeNormOutput(qNorm, q);
        resizeNormOutput(kNorm, k);
    }

    private void resizeNormOutput(RMSLayer norm, Tensor reference) {
        if (norm == null) return;
        if (norm.getOutput() != null
                && (norm.getOutput().number != reference.number
                || norm.getOutput().channel != reference.channel
                || norm.getOutput().height != reference.height
                || norm.getOutput().width != reference.width)) {
            norm.getOutput().resize(reference.number, reference.channel,
                    reference.height, reference.width, true);
        }
        if (norm.diff != null
                && (norm.diff.number != reference.number
                || norm.diff.channel != reference.channel
                || norm.diff.height != reference.height
                || norm.diff.width != reference.width)) {
            norm.diff.resize(reference.number, reference.channel,
                    reference.height, reference.width, true);
        }
    }

    private void restoreProjectionViews() {
        if (qLinerLayer.getOutput() != null) {
            qLinerLayer.getOutput().viewOrg();
            kLinerLayer.getOutput().viewOrg();
            vLinerLayer.getOutput().viewOrg();
            oLinerLayer.getOutput().viewOrg();
        }
    }

    /**
     * Backward temporarily views q/k/v as flattened projection gradients.
     * Restore their persistent BHSD layouts before the next iteration so init()
     * does not mistake a view-only shape change for a capacity change and
     * release/reallocate every attention buffer.
     */
    private void restoreAttentionViews() {
        if (q != null) q.viewOrg();
        if (k != null) k.viewOrg();
        if (v != null) v.viewOrg();
    }

    @Override public void initBack() { }
    @Override public void initParam() { }

    @Override
    public void output() {
        qLinerLayer.forward(input);
        kLinerLayer.forward(input);
        vLinerLayer.forward(input);
        Tensor qProjection = qLinerLayer.getOutput().view(batch, tokens, heads, headDim);
        Tensor kProjection = kLinerLayer.getOutput().view(batch, tokens, heads, headDim);
        Tensor vProjection = vLinerLayer.getOutput().view(batch, tokens, heads, headDim);
        Tensor_OP().permute(qProjection, q, permutation);
        Tensor_OP().permute(kProjection, k, permutation);
        Tensor_OP().permute(vProjection, v, permutation);
        Tensor normalizedQ = q;
        Tensor normalizedK = k;
        if (qkNormEnabled) {
            qNorm.forward(q);
            kNorm.forward(k);
            normalizedQ = qNorm.getOutput();
            normalizedK = kNorm.getOutput();
        }
        ropeKernel.rope_2d_rotate_half(cos, sin, normalizedQ, rotatedQ,
                tokens, heads, headDim);
        ropeKernel.rope_2d_rotate_half(cos, sin, normalizedK, rotatedK,
                tokens, heads, headDim);
        if (flashAttention != null) {
            flashAttention.forward(rotatedQ, rotatedK, v, attentionOutput);
        } else {
            attentionForward(rotatedQ, rotatedK);
        }
        attentionKernel.unpermute(attentionOutput, merged, batch, tokens, heads, headDim);
        oLinerLayer.forward(merged);
        output = oLinerLayer.getOutput();
    }

    private void attentionForward(Tensor query, Tensor key) {
        float scale = (float) (1.0 / Math.sqrt(headDim));
        GPU_OP().bmmEX(CUBLAS_OP_T, CUBLAS_OP_N, tokens, tokens, headDim, 1.0f,
                key.getGpuData(), headDim, tokens * headDim,
                query.getGpuData(), headDim, tokens * headDim, 0.0f,
                workspace.getGpuData(), tokens, tokens * tokens, batch * heads);
        Tensor_OP().mul(workspace, scale, workspace);
        softmaxKernel.softmax(workspace, probabilities, batch * heads * tokens);
        GPU_OP().bmmEX(CUBLAS_OP_N, CUBLAS_OP_N, headDim, tokens, tokens, 1.0f,
                v.getGpuData(), headDim, tokens * headDim,
                probabilities.getGpuData(), tokens, tokens * tokens, 0.0f,
                attentionOutput.getGpuData(), headDim, tokens * headDim, batch * heads);
    }

    private void attentionBackward() {
        if (flashAttention != null) {
            flashAttention.backward(attentionOutput, dq, dk, dv);
            return;
        }
        GPU_OP().bmmEX(CUBLAS_OP_T, CUBLAS_OP_N, tokens, tokens, headDim, 1.0f,
                v.getGpuData(), headDim, tokens * headDim,
                attentionOutput.getGpuData(), headDim, tokens * headDim, 0.0f,
                attentionDelta.getGpuData(), tokens, tokens * tokens, batch * heads);
        GPU_OP().bmmEX(CUBLAS_OP_N, CUBLAS_OP_T, headDim, tokens, tokens, 1.0f,
                attentionOutput.getGpuData(), headDim, tokens * headDim,
                probabilities.getGpuData(), tokens, tokens * tokens, 0.0f,
                dv.getGpuData(), headDim, tokens * headDim, batch * heads);
        softmaxKernel.softmax_backward(probabilities, attentionDelta, attentionDelta);
        Tensor_OP().mul(attentionDelta, (float) (1.0 / Math.sqrt(headDim)), attentionDelta);
        GPU_OP().bmmEX(CUBLAS_OP_N, CUBLAS_OP_N, headDim, tokens, tokens, 1.0f,
                rotatedK.getGpuData(), headDim, tokens * headDim,
                attentionDelta.getGpuData(), tokens, tokens * tokens, 0.0f,
                dq.getGpuData(), headDim, tokens * headDim, batch * heads);
        GPU_OP().bmmEX(CUBLAS_OP_N, CUBLAS_OP_T, headDim, tokens, tokens, 1.0f,
                rotatedQ.getGpuData(), headDim, tokens * headDim,
                attentionDelta.getGpuData(), tokens, tokens * tokens, 0.0f,
                dk.getGpuData(), headDim, tokens * headDim, batch * heads);
    }

    @Override
    public void diff() {
        oLinerLayer.back(delta, merged);
        attentionKernel.unpermute_backward(attentionOutput, merged,
                batch, tokens, heads, headDim);
        attentionBackward();
        ropeKernel.rope_2d_back_rotate_half(cos, sin, dq, rotatedQ,
                tokens, heads, headDim);
        ropeKernel.rope_2d_back_rotate_half(cos, sin, dk, rotatedK,
                tokens, heads, headDim);
        Tensor queryDelta = rotatedQ;
        Tensor keyDelta = rotatedK;
        if (qkNormEnabled) {
            qNorm.back(rotatedQ, dq);
            kNorm.back(rotatedK, dk);
            queryDelta = qNorm.diff;
            keyDelta = kNorm.diff;
        }
        q.view(qLinerLayer.getOutput().shape());
        k.view(kLinerLayer.getOutput().shape());
        v.view(vLinerLayer.getOutput().shape());
        Tensor_OP().permute(queryDelta, q, permutation);
        Tensor_OP().permute(keyDelta, k, permutation);
        Tensor_OP().permute(dv, v, permutation);
        Tensor qDelta = q.view(qLinerLayer.getOutput().getOrgShape());
        Tensor kDelta = k.view(kLinerLayer.getOutput().getOrgShape());
        Tensor vDelta = v.view(vLinerLayer.getOutput().getOrgShape());
        restoreProjectionViews();
        qLinerLayer.back(qDelta, qLinerLayer.getOutput());
        kLinerLayer.back(kDelta, kLinerLayer.getOutput());
        vLinerLayer.back(vDelta, vLinerLayer.getOutput());
        Tensor_OP().add(qLinerLayer.diff, kLinerLayer.diff, qLinerLayer.diff);
        Tensor_OP().add(qLinerLayer.diff, vLinerLayer.diff, qLinerLayer.diff);
        diff = qLinerLayer.diff;
        restoreAttentionViews();
    }

    public void forward(Tensor input, Tensor cos, Tensor sin) {
        this.cos = cos;
        this.sin = sin;
        setInput(input);
        init(input);
        output();
    }

    public boolean isUsingFlashAttention() {
        return flashAttention != null;
    }

    public long getFlashAllocatedBytes() {
        return flashAttention == null ? 0L : flashAttention.getAllocatedBytes();
    }

    @Override public void forward() { }
    @Override public void forward(Tensor input) { throw new UnsupportedOperationException("RoPE tables required."); }
    @Override public void back() { setDelta(); diff(); }
    @Override public void back(Tensor delta) { setDelta(delta); diff(); }
    @Override public Tensor getOutput() { return output; }

    @Override
    public void update() {
        if (qkNormEnabled) { qNorm.update(); kNorm.update(); }
        qLinerLayer.update(); kLinerLayer.update(); vLinerLayer.update(); oLinerLayer.update();
    }

    @Override
    public void accGrad(float scale) {
        if (qkNormEnabled) { qNorm.accGrad(scale); kNorm.accGrad(scale); }
        qLinerLayer.accGrad(scale); kLinerLayer.accGrad(scale);
        vLinerLayer.accGrad(scale); oLinerLayer.accGrad(scale);
    }

    public void saveModel(RandomAccessFile stream) throws IOException {
        if (qkNormEnabled) { qNorm.saveModel(stream); kNorm.saveModel(stream); }
        qLinerLayer.saveModel(stream); kLinerLayer.saveModel(stream);
        vLinerLayer.saveModel(stream); oLinerLayer.saveModel(stream);
    }

    public void loadModel(RandomAccessFile stream) throws IOException {
        if (qkNormEnabled) {
            // Gamma is shared across heads and tokens: only headDim values
            // are saved, matching the RMSLayer constructor and training.
            qNorm.loadModel(stream, 1, 1, headDim, BNType.fully_bn);
            kNorm.loadModel(stream, 1, 1, headDim, BNType.fully_bn);
        }
        qLinerLayer.loadModel(stream); kLinerLayer.loadModel(stream);
        vLinerLayer.loadModel(stream); oLinerLayer.loadModel(stream);
    }

    @Override public void showDiff() { }
    @Override public LayerType getLayerType() { return LayerType.mutli_head_attention; }
    @Override public float[][][][] output(float[][][][] input) { return null; }
    @Override public void initCache() { }
    @Override public void backTemp() { }
}
