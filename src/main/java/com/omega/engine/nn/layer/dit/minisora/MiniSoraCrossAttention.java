package com.omega.engine.nn.layer.dit.minisora;

import static jcuda.jcublas.cublasOperation.CUBLAS_OP_N;
import static jcuda.jcublas.cublasOperation.CUBLAS_OP_T;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.common.utils.RandomUtils;
import com.omega.engine.gpu.GPUOP;
import com.omega.engine.gpu.cudnn.SoftmaxCudnnKernel;
import com.omega.engine.nn.layer.FullyLayer;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.gpu.AttentionKernel;
import com.omega.engine.nn.layer.gpu.CudnnCrossFlashAttentionKernel;
import com.omega.engine.nn.layer.normalization.BNType;
import com.omega.engine.nn.layer.normalization.RMSLayer;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterFactory;

/** MiniSora cross-attention; padding replacement is handled by text embedding. */
public class MiniSoraCrossAttention extends Layer {

    private final int embedDim;
    private final int contextDim;
    private final int heads;
    private final int headDim;
    private final boolean qkNormEnabled;
    private int queryTokens;
    private int keyTokens;
    private int batch;

    public final RMSLayer qNorm;
    public final RMSLayer kNorm;
    public final FullyLayer qLinerLayer;
    public final FullyLayer kLinerLayer;
    public final FullyLayer vLinerLayer;
    public final FullyLayer oLinerLayer;

    private final AttentionKernel attentionKernel;
    private SoftmaxCudnnKernel softmaxKernel;
    private CudnnCrossFlashAttentionKernel flashAttention;
    private int flashBatch = -1;
    private int flashQueryTokens = -1;
    private int flashKeyTokens = -1;
    private Tensor q;
    private Tensor k;
    private Tensor v;
    private Tensor dq;
    private Tensor dk;
    private Tensor dv;
    private Tensor workspace;
    private Tensor attentionOutput;
    private Tensor probabilities;
    private Tensor attentionDelta;
    private Tensor merged;
    private Tensor context;
    private final int[] permutation = {0, 2, 1, 3};

    public MiniSoraCrossAttention(int embedDim, int contextDim, int heads,
                                  int initialQueryTokens, int initialKeyTokens,
                                  boolean bias, boolean qkNorm, Network network) {
        if (embedDim % heads != 0) {
            throw new IllegalArgumentException("embedDim must be divisible by heads.");
        }
        this.network = network;
        this.setUpdater(UpdaterFactory.create(network));
        this.embedDim = embedDim;
        this.contextDim = contextDim;
        this.heads = heads;
        this.headDim = embedDim / heads;
        this.queryTokens = initialQueryTokens;
        this.keyTokens = initialKeyTokens;
        this.qkNormEnabled = qkNorm;
        this.width = embedDim;
        this.oWidth = embedDim;
        qNorm = qkNorm ? new RMSLayer(1, 1, headDim, true, BNType.fully_bn, network) : null;
        kNorm = qkNorm ? new RMSLayer(1, 1, headDim, true, BNType.fully_bn, network) : null;
        qLinerLayer = linear(embedDim, embedDim, bias);
        kLinerLayer = linear(contextDim, embedDim, bias);
        vLinerLayer = linear(contextDim, embedDim, bias);
        oLinerLayer = linear(embedDim, embedDim, bias);
        attentionKernel = new AttentionKernel(cuda());
        softmaxKernel = new SoftmaxCudnnKernel(keyTokens, 1, 1, cuda());
    }

    private FullyLayer linear(int inputSize, int outputSize, boolean bias) {
        FullyLayer layer = new FullyLayer(inputSize, outputSize, bias, network);
        RandomUtils.xavier_uniform(layer.weight, 1, inputSize, outputSize);
        if (layer.bias != null) layer.bias.clearGPU();
        return layer;
    }

    public void setSequenceLengths(int queryTokens, int keyTokens) {
        if (queryTokens <= 0 || keyTokens <= 0) {
            throw new IllegalArgumentException("Sequence lengths must be positive.");
        }
        this.queryTokens = queryTokens;
        if (this.keyTokens != keyTokens) {
            this.keyTokens = keyTokens;
            softmaxKernel = new SoftmaxCudnnKernel(keyTokens, 1, 1, cuda());
        }
        if (flashQueryTokens != queryTokens || flashKeyTokens != keyTokens) {
            closeFlashAttention();
        }
    }

    @Override public void init() { init(input); }

    private void init(Tensor value) {
        restoreAttentionViews();
        if (value.number % queryTokens != 0) {
            throw new IllegalArgumentException("Cross-attention input is not divisible by query tokens.");
        }
        number = value.number;
        batch = number / queryTokens;
        if (context.number != batch * keyTokens) {
            throw new IllegalArgumentException("Context shape does not match [B,K,D].");
        }
        restoreProjectionViews();
        if (q == null || q.number != batch || q.height != queryTokens
                || k == null || k.height != keyTokens) {
            q = Tensor.createGPUTensor(q, batch, heads, queryTokens,
                    headDim, true);
            k = Tensor.createGPUTensor(k, batch, heads, keyTokens,
                    headDim, true);
            v = Tensor.createGPUTensor(v, batch, heads, keyTokens,
                    headDim, true);
            dq = Tensor.createGPUTensor(dq, batch, heads, queryTokens,
                    headDim, true);
            dk = Tensor.createGPUTensor(dk, batch, heads, keyTokens,
                    headDim, true);
            dv = Tensor.createGPUTensor(dv, batch, heads, keyTokens,
                    headDim, true);
            attentionOutput = Tensor.createGPUTensor(attentionOutput,
                    batch, heads, queryTokens, headDim, true);
            merged = Tensor.createGPUTensor(merged, number, 1, 1,
                    embedDim, true);
        }
        if (useFlashAttention()) {
            ensureFlashAttention();
        } else {
            closeFlashAttention();
            if (workspace == null || workspace.number != batch
                    || workspace.height != queryTokens
                    || workspace.width != keyTokens) {
                workspace = Tensor.createGPUTensor(workspace, batch, heads,
                        queryTokens, keyTokens, true);
                probabilities = Tensor.createGPUTensor(probabilities,
                        batch, heads, queryTokens, keyTokens, true);
                attentionDelta = Tensor.createGPUTensor(attentionDelta,
                        batch, heads, queryTokens, keyTokens, true);
            }
        }
        resizeNormOutput(qNorm, q);
        resizeNormOutput(kNorm, k);
    }

    private boolean useFlashAttention() {
        // cuDNN 8.x SDPA backward requires both sequence dimensions >= 64.
        return network.CUDNN_SDPA && queryTokens >= 64 && keyTokens >= 64
                && CudnnCrossFlashAttentionKernel.isLoaded();
    }

    private void ensureFlashAttention() {
        if (flashAttention == null || flashBatch != batch
                || flashQueryTokens != queryTokens || flashKeyTokens != keyTokens) {
            closeFlashAttention();
            flashAttention = new CudnnCrossFlashAttentionKernel(batch, heads,
                    queryTokens, keyTokens, headDim);
            flashBatch = batch;
            flashQueryTokens = queryTokens;
            flashKeyTokens = keyTokens;
        }
    }

    private void closeFlashAttention() {
        if (flashAttention != null) flashAttention.close();
        flashAttention = null;
        flashBatch = -1;
        flashQueryTokens = -1;
        flashKeyTokens = -1;
    }

    public boolean isUsingFlashAttention() {
        return useFlashAttention() && flashAttention != null;
    }

    public long getFlashAllocatedBytes() {
        return flashAttention == null ? 0L : flashAttention.getAllocatedBytes();
    }

    private void resizeNormOutput(RMSLayer norm, Tensor reference) {
        if (norm != null && norm.getOutput() != null
                && (norm.getOutput().number != reference.number
                || norm.getOutput().channel != reference.channel
                || norm.getOutput().height != reference.height
                || norm.getOutput().width != reference.width)) {
            norm.getOutput().resize(reference.number, reference.channel,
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
     * Backward temporarily flattens the persistent BHSD Q/K/V buffers so
     * their storage can be reused as projection gradients.  Restore the
     * logical attention layouts before shape checks on the next iteration.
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
        kLinerLayer.forward(context);
        vLinerLayer.forward(context);
        Tensor qProjection = qLinerLayer.getOutput().view(batch, queryTokens, heads, headDim);
        Tensor kProjection = kLinerLayer.getOutput().view(batch, keyTokens, heads, headDim);
        Tensor vProjection = vLinerLayer.getOutput().view(batch, keyTokens, heads, headDim);
        Tensor_OP().permute(qProjection, q, permutation);
        Tensor_OP().permute(kProjection, k, permutation);
        Tensor_OP().permute(vProjection, v, permutation);
        Tensor attentionQ = q;
        Tensor attentionK = k;
        if (qkNormEnabled) {
            qNorm.forward(q);
            kNorm.forward(k);
            attentionQ = qNorm.getOutput();
            attentionK = kNorm.getOutput();
        }
        if (useFlashAttention()) {
            flashAttention.forward(attentionQ, attentionK, v, attentionOutput);
        } else {
            attentionForward(attentionQ, attentionK);
        }
        attentionKernel.unpermute(attentionOutput, merged,
                batch, queryTokens, heads, headDim);
        oLinerLayer.forward(merged);
        output = oLinerLayer.getOutput();
    }

    private void attentionForward(Tensor query, Tensor key) {
        float scale = (float) (1.0 / Math.sqrt(headDim));
        GPUOP.getInstance().bmmEX(CUBLAS_OP_T, CUBLAS_OP_N,
                keyTokens, queryTokens, headDim, 1.0f,
                key.getGpuData(), headDim, keyTokens * headDim,
                query.getGpuData(), headDim, queryTokens * headDim, 0.0f,
                workspace.getGpuData(), keyTokens, queryTokens * keyTokens, batch * heads);
        Tensor_OP().mul(workspace, scale, workspace);
        softmaxKernel.softmax(workspace, probabilities, batch * heads * queryTokens);
        GPUOP.getInstance().bmmEX(CUBLAS_OP_N, CUBLAS_OP_N,
                headDim, queryTokens, keyTokens, 1.0f,
                v.getGpuData(), headDim, keyTokens * headDim,
                probabilities.getGpuData(), keyTokens, queryTokens * keyTokens, 0.0f,
                attentionOutput.getGpuData(), headDim,
                queryTokens * headDim, batch * heads);
    }

    private void attentionBackward(Tensor query, Tensor key) {
        if (useFlashAttention()) {
            flashAttention.backward(attentionOutput, dq, dk, dv);
            return;
        }
        GPUOP.getInstance().bmmEX(CUBLAS_OP_T, CUBLAS_OP_N,
                keyTokens, queryTokens, headDim, 1.0f,
                v.getGpuData(), headDim, keyTokens * headDim,
                attentionOutput.getGpuData(), headDim, queryTokens * headDim, 0.0f,
                attentionDelta.getGpuData(), keyTokens,
                queryTokens * keyTokens, batch * heads);
        GPUOP.getInstance().bmmEX(CUBLAS_OP_N, CUBLAS_OP_T,
                headDim, keyTokens, queryTokens, 1.0f,
                attentionOutput.getGpuData(), headDim, queryTokens * headDim,
                probabilities.getGpuData(), keyTokens, queryTokens * keyTokens, 0.0f,
                dv.getGpuData(), headDim, keyTokens * headDim, batch * heads);
        softmaxKernel.softmax_backward(probabilities, attentionDelta, attentionDelta);
        Tensor_OP().mul(attentionDelta, (float) (1.0 / Math.sqrt(headDim)), attentionDelta);
        GPUOP.getInstance().bmmEX(CUBLAS_OP_N, CUBLAS_OP_N,
                headDim, queryTokens, keyTokens, 1.0f,
                key.getGpuData(), headDim, keyTokens * headDim,
                attentionDelta.getGpuData(), keyTokens, queryTokens * keyTokens, 0.0f,
                dq.getGpuData(), headDim, queryTokens * headDim, batch * heads);
        GPUOP.getInstance().bmmEX(CUBLAS_OP_N, CUBLAS_OP_T,
                headDim, keyTokens, queryTokens, 1.0f,
                query.getGpuData(), headDim, queryTokens * headDim,
                attentionDelta.getGpuData(), keyTokens, queryTokens * keyTokens, 0.0f,
                dk.getGpuData(), headDim, keyTokens * headDim, batch * heads);
    }

    @Override
    public void diff() {
        oLinerLayer.back(delta, merged);
        attentionKernel.unpermute_backward(attentionOutput, merged,
                batch, queryTokens, heads, headDim);
        Tensor attentionQ = qkNormEnabled ? qNorm.getOutput() : q;
        Tensor attentionK = qkNormEnabled ? kNorm.getOutput() : k;
        attentionBackward(attentionQ, attentionK);
        Tensor queryDelta = dq;
        Tensor keyDelta = dk;
        if (qkNormEnabled) {
            // Reuse normalized Q/K after attention backward. The subsequent permutation needs distinct buffers.
            qNorm.back(dq, qNorm.getOutput());
            kNorm.back(dk, kNorm.getOutput());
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
        Tensor_OP().add(kLinerLayer.diff, vLinerLayer.diff, kLinerLayer.diff);
        diff = qLinerLayer.diff;
        restoreAttentionViews();
    }

    public void forward(Tensor input, Tensor context) {
        this.context = context;
        setInput(input);
        init(input);
        output();
    }

    @Override public void forward() { }
    @Override public void forward(Tensor input) { throw new UnsupportedOperationException("Context required."); }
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
            // Q/K gamma each contain headDim values, independent of sequence
            // lengths and head count, just as in the training forward path.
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
