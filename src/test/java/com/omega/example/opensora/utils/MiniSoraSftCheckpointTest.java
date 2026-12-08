package com.omega.example.opensora.utils;

import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.dit.minisora.MiniSoraConfig;
import com.omega.engine.nn.layer.normalization.NormalizationLayer;
import com.omega.engine.nn.network.video.MiniSora;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;
import com.omega.example.transformer.utils.ModelUtils;

/** Reload ordinary/EMA smoke checkpoints with exact EOF and finite-parameter checks. */
public class MiniSoraSftCheckpointTest {
    public static void main(String[] args) throws Exception {
        try {
            MiniSora model = new MiniSora(LossType.MSE, UpdaterType.adamw,
                    MiniSoraConfig.ltxBase49(128));
            for (String path : args) {
                ModelUtils.loadModel(model, path);
                long values = 0;
                for (Layer layer : model.paramLayers) {
                    if (layer instanceof NormalizationLayer) {
                        NormalizationLayer norm = (NormalizationLayer) layer;
                        if (norm.hasParams) {
                            values += check(norm.gamma);
                            values += check(norm.beta);
                        }
                    } else {
                        values += check(layer.weight);
                        values += check(layer.bias);
                    }
                }
                System.out.println("SFT_CHECKPOINT_PASS values=" + values + " path=" + path);
            }
        } finally { CUDAMemoryManager.freeAll(); }
    }

    private static long check(Tensor tensor) {
        if (tensor == null) return 0;
        for (float value : tensor.syncHost()) {
            if (!Float.isFinite(value)) throw new AssertionError("Nonfinite checkpoint parameter.");
        }
        return tensor.dataLength;
    }
}
