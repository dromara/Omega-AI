package com.omega.engine.nn.layer.wanvae;

import static jcuda.jcublas.cublasOperation.CUBLAS_OP_N;
import static jcuda.jcublas.cublasOperation.CUBLAS_OP_T;

import java.util.Map;

import com.omega.engine.gpu.SoftmaxKernel;
import com.omega.engine.nn.layer.ConvolutionLayer;
import com.omega.engine.nn.layer.wanvae.kernel.WanVAEKernel;
import com.omega.engine.nn.network.Network;
import com.omega.engine.tensor.Tensor;

public class WanAttentionBlock {

    public final WanRMSNorm3D norm;
    public final ConvolutionLayer toQKV;
    public final ConvolutionLayer proj;

    private final int channels;
    private final int depth;
    private final int height;
    private final int width;
    private final int tokens;
    private final Network network;
    private final WanVAEKernel kernel;
    private final SoftmaxKernel softmax;

    private Tensor btchw;
    private Tensor q;
    private Tensor k;
    private Tensor v;
    private Tensor logits;
    private Tensor attention;
    private Tensor attended;
    private Tensor attended2d;
    private Tensor projected5d;
    private Tensor output;
    private boolean sharedOutput;

    public WanAttentionBlock(int channels, int depth, int height, int width,
            Network network) {
        this.channels = channels;
        this.depth = depth;
        this.height = height;
        this.width = width;
        this.tokens = height * width;
        this.network = network;
        this.norm = new WanRMSNorm3D(channels, depth, height, width, network);
        this.toQKV = new ConvolutionLayer(channels, channels * 3, width, height, 1, 1, 0,
                1, true, network);
        this.proj = new ConvolutionLayer(channels, channels, width, height, 1, 1, 0, 1,
                true, network);
        discardHostParameters(toQKV);
        discardHostParameters(proj);
        this.kernel = new WanVAEKernel(network.cudaManager);
        this.softmax = new SoftmaxKernel(network.cudaManager);
    }

    private static void discardHostParameters(ConvolutionLayer layer) {
        layer.weight.data = null;
        if (layer.bias != null) layer.bias.data = null;
    }

    public Tensor forward(Tensor input) {
        return forward(input, null);
    }

    public Tensor forward(Tensor input, Tensor outputBuffer) {
        int batchTime = input.number * depth;
        Tensor normalized = WanVAEUtils.cache("attention_a", input.shape());
        norm.forward(input, normalized);
        btchw = WanVAEUtils.cache("attention_b", batchTime, channels, height, width);
        kernel.ncthwToBtchw(normalized, btchw, channels, depth, height, width);
        Tensor qkvOutput = WanVAEUtils.cache("attention_a", batchTime,
                channels * 3, height, width);
        toQKV.forward(btchw, qkvOutput);

        q = WanVAEUtils.cache("attention_c", batchTime, 1, tokens, channels);
        k = WanVAEUtils.cache("attention_d", batchTime, 1, tokens, channels);
        v = WanVAEUtils.cache("attention_e", batchTime, 1, tokens, channels);
        kernel.splitQKV(qkvOutput, q, k, v, channels, height, width);

        logits = WanVAEUtils.cache("attention_f", batchTime, 1, tokens, tokens);
        float scale = (float)(1.0 / Math.sqrt(channels));
        network.cudaManager.getOp().bmmEX(CUBLAS_OP_T, CUBLAS_OP_N, tokens, tokens, channels,
                scale, k.getGpuData(), channels, tokens * channels, q.getGpuData(),
                channels, tokens * channels, 0.0f, logits.getGpuData(), tokens,
                tokens * tokens, batchTime);
        attention = WanVAEUtils.cache("attention_c", logits.shape());
        // Workspace buffers may grow between encoder and decoder. softmax_out rebuilds
        // the CUDA argument list so it never retains a pointer freed by cache growth.
        softmax.softmax_out(logits, attention);

        attended = WanVAEUtils.cache("attention_d", batchTime, 1, tokens, channels);
        network.cudaManager.getOp().bmmEX(CUBLAS_OP_N, CUBLAS_OP_N, channels, tokens, tokens,
                1.0f, v.getGpuData(), channels, tokens * channels,
                attention.getGpuData(), tokens, tokens * tokens, 0.0f,
                attended.getGpuData(), channels, tokens * channels, batchTime);

        attended2d = WanVAEUtils.cache("attention_f", batchTime, channels, height,
                width);
        kernel.btscToBtchw(attended, attended2d, channels, height, width);
        Tensor projOutput = WanVAEUtils.cache("attention_e", batchTime, channels,
                height, width);
        proj.forward(attended2d, projOutput);
        projected5d = WanVAEUtils.cache("attention_f", input.shape());
        kernel.btchwToNcthw(projOutput, projected5d, input.number, channels, depth,
                height, width);
        if (outputBuffer == null) {
            output = Tensor.createGPUTensor(output, input.shape(), true);
            sharedOutput = false;
        } else {
            output = outputBuffer.viewOrg(input.number, input.channel, input.height,
                    input.width);
            sharedOutput = true;
        }
        network.tensorOP.add(projected5d, input, output);
        return output;
    }

    public void registerState(Map<String, Tensor> state, String prefix) {
        norm.registerState(state, prefix + ".norm");
        state.put(prefix + ".to_qkv.weight", toQKV.weight);
        state.put(prefix + ".to_qkv.bias", toQKV.bias);
        state.put(prefix + ".proj.weight", proj.weight);
        state.put(prefix + ".proj.bias", proj.bias);
    }

    public void releaseOutput() {
        if (!sharedOutput) WanVAEUtils.release(output);
    }
}
