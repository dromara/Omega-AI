package com.omega.example.opensora.utils;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.normalization.NormalizationLayer;
import com.omega.engine.nn.network.video.MiniSoraCross;
import com.omega.engine.tensor.Tensor;

/** Fixed-shape microbatch gradient mean. Adam/EMA/clipping run once per full batch.
 * Independent buffers avoid the legacy accGrad first-copy scaling semantics. */
public final class MiniSoraCrossGradientAccumulator {
    private final MiniSoraCross model;
    private final int microbatches;
    private List<Tensor> gradients;
    private final List<Tensor> sums = new ArrayList<Tensor>();
    private int collected;

    public MiniSoraCrossGradientAccumulator(MiniSoraCross model, int microbatches) {
        if (microbatches < 2) throw new IllegalArgumentException("At least two microbatches required.");
        this.model = model; this.microbatches = microbatches;
    }

    /** Some normalization kernels add into parameter gradients; clear before each backward. */
    public static void clearCurrent(MiniSoraCross model) {
        for (Layer layer : model.paramLayers) {
            if (layer.freeze) continue;
            if (layer instanceof NormalizationLayer) {
                NormalizationLayer n = (NormalizationLayer) layer;
                if (n.diffGamma != null) n.diffGamma.clearGPU();
                if (n.diffBeta != null) n.diffBeta.clearGPU();
            } else {
                if (layer.diffW != null) layer.diffW.clearGPU();
                if (layer.diffB != null) layer.diffB.clearGPU();
            }
        }
    }

    public void collect() {
        if (collected >= microbatches) throw new IllegalStateException("Too many microbatches.");
        List<Tensor> current = gradients(model);
        if (gradients == null) {
            gradients = current;
            for (Tensor gradient : gradients) sums.add(gradient.createLike());
        }
        if (current.size() != gradients.size()) throw new IllegalStateException("Gradient count changed.");
        for (int i = 0; i < gradients.size(); i++) {
            Tensor gradient = gradients.get(i), sum = sums.get(i);
            if (!gradient.getGpuData().equals(current.get(i).getGpuData()))
                throw new IllegalStateException("Gradient storage changed for fixed microbatch.");
            if (collected == 0) model.tensorOP.mul(gradient, 1f / microbatches, sum);
            else model.tensorOP.mulPlus(gradient, 1f / microbatches, sum);
        }
        collected++;
    }

    public void finish() {
        if (collected != microbatches) throw new IllegalStateException("Incomplete effective batch.");
        for (int i = 0; i < gradients.size(); i++) sums.get(i).copyGPU(gradients.get(i));
        collected = 0;
    }

    public static List<Tensor> gradients(MiniSoraCross model) {
        List<Tensor> result = new ArrayList<Tensor>();
        for (Layer layer : model.paramLayers) {
            if (layer.freeze) continue;
            if (layer.accDW != null || layer.accDB != null)
                throw new IllegalStateException("Cannot mix two gradient accumulation mechanisms.");
            if (layer instanceof NormalizationLayer) {
                NormalizationLayer n = (NormalizationLayer) layer;
                if (n.hasParams) { add(result, n.gamma, n.diffGamma); add(result, n.beta, n.diffBeta); }
            } else { add(result, layer.weight, layer.diffW); add(result, layer.bias, layer.diffB); }
        }
        return result;
    }

    private static void add(List<Tensor> result, Tensor weight, Tensor gradient) {
        if (weight == null) return;
        if (gradient == null || !Arrays.equals(weight.shape(), gradient.shape()))
            throw new IllegalStateException("Missing/mismatched parameter gradient.");
        result.add(gradient);
    }
}
