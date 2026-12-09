package com.omega.example.opensora.utils;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.normalization.NormalizationLayer;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.utils.EMAKernel;
import com.omega.engine.nn.network.video.MiniSoraCross;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

/** Weight-only EMA shadow. Construct after the online model's first forward,
 * before its first optimizer update, so lazy norm parameters are initialized.
 * Never forwards/backpropagates the shadow during training. */
public final class MiniSoraCrossEMA implements AutoCloseable {
    public final MiniSoraCross model;
    private final List<Tensor> onlineParams;
    private final List<Tensor> shadowParams;
    private final EMAKernel kernel;
    private int updates;
    private final float maxDecay;

    public MiniSoraCrossEMA(MiniSoraCross online, float maxDecay) {
        if (!Float.isFinite(maxDecay) || maxDecay < 0 || maxDecay > 1)
            throw new IllegalArgumentException("EMA decay must be in [0,1].");
        this.maxDecay = maxDecay;
        model = new MiniSoraCross(LossType.MSE, UpdaterType.adamw, online.config);
        model.RUN_MODEL = RunModel.EVAL;
        if (online.paramLayers.size() != model.paramLayers.size())
            throw new IllegalStateException("EMA parameter layer count mismatch.");
        for (int i = 0; i < online.paramLayers.size(); i++) {
            Layer source = online.paramLayers.get(i), dest = model.paramLayers.get(i);
            if (source.getClass() != dest.getClass())
                throw new IllegalStateException("EMA layer class mismatch at " + i);
            dest.freeze = true;
            if (source instanceof NormalizationLayer) {
                NormalizationLayer s = (NormalizationLayer) source;
                NormalizationLayer d = (NormalizationLayer) dest;
                if (s.hasParams != d.hasParams) throw new IllegalStateException("EMA norm mismatch.");
                if (s.hasParams) {
                    if (s.gamma == null) throw new IllegalStateException("Forward online before EMA init.");
                    d.gamma = copy(s.gamma, d.gamma);
                    d.beta = copy(s.beta, d.beta);
                }
            } else {
                dest.weight = copy(source.weight, dest.weight);
                dest.bias = copy(source.bias, dest.bias);
            }
        }
        onlineParams = parameters(online);
        shadowParams = parameters(model);
        if (onlineParams.size() != shadowParams.size()) throw new IllegalStateException("EMA count mismatch.");
        for (int i = 0; i < onlineParams.size(); i++) {
            Tensor s = onlineParams.get(i), d = shadowParams.get(i);
            if (!Arrays.equals(s.shape(), d.shape()) || s.getGpuData().equals(d.getGpuData()))
                throw new IllegalStateException("EMA shape/storage mismatch at " + i);
        }
        kernel = new EMAKernel(online.cudaManager);
    }

    private static Tensor copy(Tensor source, Tensor dest) {
        if (source == null) {
            if (dest != null) throw new IllegalStateException("Unexpected EMA parameter.");
            return null;
        }
        if (dest == null) dest = source.createLike();
        if (!Arrays.equals(source.shape(), dest.shape())) throw new IllegalStateException("EMA shape mismatch.");
        source.copyGPU(dest);
        return dest;
    }

    public static List<Tensor> parameters(MiniSoraCross model) {
        List<Tensor> result = new ArrayList<Tensor>();
        for (Layer layer : model.paramLayers) {
            if (layer instanceof NormalizationLayer) {
                NormalizationLayer n = (NormalizationLayer) layer;
                if (n.hasParams) { add(result, n.gamma); add(result, n.beta); }
            } else { add(result, layer.weight); add(result, layer.bias); }
        }
        return result;
    }

    private static void add(List<Tensor> result, Tensor tensor) { if (tensor != null) result.add(tensor); }

    /** Call exactly once after each successful optimizer update, not per microbatch. */
    public void updateAfterOptimizer(int completedSteps) {
        if (completedSteps != updates + 1) throw new IllegalStateException("EMA/optimizer step mismatch.");
        float decay = Math.min(maxDecay, (1.0f + updates) / (10.0f + updates));
        kernel.update(shadowParams, onlineParams, decay);
        updates++;
    }

    /** Restore only with the paired online/EMA checkpoint, before the next update. */
    public void restoreUpdates(int count) {
        if (updates != 0 || count < 0) throw new IllegalStateException("Invalid EMA restore.");
        updates = count;
    }

    public int getUpdates() { return updates; }
    public long getMetadataUploads() { return kernel.getMetadataUploads(); }
    public long parameterCount() {
        long count = 0; for (Tensor t : onlineParams) count += t.dataLength; return count;
    }
    @Override public void close() { kernel.free(); }
}
