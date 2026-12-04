package com.omega.engine.nn.layer.dit.minisora;

import com.omega.common.utils.RandomUtils;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.gpu.CUDAModules;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.gpu.CudnnFlashAttentionKernel;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.video.MiniSora;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

/** Full-network smoke test with both image and text sequences on SDPA. */
public class MiniSoraFlashForwardBackwardTest {

    public static void main(String[] args) throws Exception {
        try {
            CUDAModules.initContext();
            MiniSoraConfig config = new MiniSoraConfig(
                    2, 16, 16, 2, 2, 64, 1, 1,
                    32, 64, 4.0f, 10000.0f);
            MiniSora model = new MiniSora(LossType.MSE, UpdaterType.adamw, config);
            model.CUDNN = true;
            model.CUDNN_SDPA = true;
            model.PROPAGATE_DOWN = true;
            model.RUN_MODEL = RunModel.TRAIN;
            model.number = 1;
            model.init();

            MiniSoraBlock block = model.main.blocks.get(0);
            block.adaLNModulation.weight.setData(RandomUtils.order(
                    block.adaLNModulation.weight.dataLength, 1.0e-5f, 1.0e-4f));
            model.main.finalLayer.projection.weight.setData(RandomUtils.order(
                    model.main.finalLayer.projection.weight.dataLength, 1.0e-4f, 1.0e-4f));

            Tensor latent = new Tensor(1, 2, 16, 16,
                    RandomUtils.order(512, 0.0004f, -0.1f), true);
            Tensor time = new Tensor(1, 1, 1, 1, new float[]{0.35f}, true);
            Tensor context = new Tensor(64, 1, 1, 32,
                    RandomUtils.order(2048, 0.0001f, -0.1f), true);
            float[] maskData = new float[64];
            for (int i = 0; i < 48; i++) maskData[i] = 1.0f;
            Tensor mask = new Tensor(1, 1, 1, 64, maskData, true);
            Tensor delta = new Tensor(1, 2, 16, 16,
                    RandomUtils.order(512, -0.0001f, 0.03f), true);

            Tensor output = model.forward(latent, time, context, mask);
            if (CudnnFlashAttentionKernel.isLoaded()
                    && (!block.attention.isUsingFlashAttention()
                    || !model.main.textBlocks.get(0).attention
                            .isUsingFlashAttention())) {
                throw new AssertionError(
                        "Text and joint blocks must both select cuDNN SDPA.");
            }
            System.out.println("joint SDPA selected="
                    + block.attention.isUsingFlashAttention());
            assertFinite(output, "output");
            model.back(delta);
            assertFinite(model.main.diff, "input gradient");
            assertFinite(block.attention.kLinerLayer.diffW,
                    "joint-attention weight gradient");
            assertFinite(model.main.textProjection.getMaskTokenDiff(),
                    "mask-token gradient");
            System.out.println("MiniSora masked joint-attention full-network test passed.");
        } finally {
            CUDAMemoryManager.free();
        }
    }

    private static void assertFinite(Tensor tensor, String name) {
        float[] values = tensor.syncHost();
        for (int i = 0; i < values.length; i++) {
            if (!Float.isFinite(values[i])) {
                throw new AssertionError(name + " contains non-finite value at " + i);
            }
        }
    }
}
