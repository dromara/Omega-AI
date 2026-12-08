package com.omega.example.opensora.utils;

import java.util.Arrays;
import com.omega.common.utils.RandomUtils;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.gpu.CUDAModules;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.dit.minisora.MiniSoraConfig;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.video.MiniSora;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

/** Real Wan33 input shape with a small DiT; does not require VAE/T5 weights. */
public final class MiniSoraWanShapeGpuTest {
    private static void finiteNonzero(Tensor tensor) {
        boolean nonzero = false;
        for (float value : tensor.syncHost()) {
            if (!Float.isFinite(value)) throw new AssertionError("Nonfinite output/gradient");
            nonzero |= value != 0;
        }
        if (!nonzero) throw new AssertionError("Zero output/gradient");
    }
    public static void main(String[] args) throws Exception {
        try {
            CUDAModules.initContext();
            MiniSoraConfig config = new MiniSoraConfig(48, 16, 16, 9, 2, 64, 2, 1, 1, 32, 4, 4, 10000);
            MiniSora model = new MiniSora(LossType.MSE, UpdaterType.adamw, config);
            model.CUDNN = true; model.CUDNN_SDPA = false;
            model.PROPAGATE_DOWN = true; model.RUN_MODEL = RunModel.TRAIN;
            model.number = 1; model.init();
            model.main.blocks.get(0).adaLNModulation.weight.setData(RandomUtils.order(
                    model.main.blocks.get(0).adaLNModulation.weight.dataLength, 1e-6f, 1e-5f));
            model.main.finalLayer.projection.weight.setData(RandomUtils.order(
                    model.main.finalLayer.projection.weight.dataLength, 1e-6f, 1e-5f));
            Tensor x = new Tensor(1, 432, 16, 16,
                    RandomUtils.order(MiniSoraWanData.ELEMENTS, 1e-6f, -.05f), true);
            Tensor t = new Tensor(1, 1, 1, 1, new float[] {.5f}, true);
            Tensor context = new Tensor(4, 1, 1, 32, RandomUtils.order(128, .001f, -.05f), true);
            Tensor mask = new Tensor(1, 1, 1, 4, new float[] {1, 1, 0, 0}, true);
            Tensor delta = new Tensor(1, 432, 16, 16,
                    RandomUtils.order(MiniSoraWanData.ELEMENTS, -1e-7f, .01f), true);
            Tensor y = model.forward(x, t, context, mask);
            if (!Arrays.equals(y.shape(), x.shape()) || model.main.patchEmbedding.getTokens() != 576)
                throw new AssertionError("Incorrect Wan33 patch/unpatch shape");
            finiteNonzero(y);
            model.back(delta);
            finiteNonzero(model.main.diff);
            finiteNonzero(model.main.patchEmbedding.projection.diffW);
            finiteNonzero(model.main.blocks.get(0).attention.kLinerLayer.diffW);
            Object outputPointer = y.getGpuData();
            Object gradientPointer = model.main.diff.getGpuData();
            model.forward(x, t, context, mask); model.back(delta);
            if (!outputPointer.equals(model.getOutput().getGpuData()) || !gradientPointer.equals(model.main.diff.getGpuData()))
                throw new AssertionError("Same-batch buffers were reallocated");
            System.out.println("WAN33_GPU_PASS shape=[1,432,16,16] tokens=576 forward_backward=finite buffers=reused");
        } finally { CUDAMemoryManager.freeAll(); }
    }
}
