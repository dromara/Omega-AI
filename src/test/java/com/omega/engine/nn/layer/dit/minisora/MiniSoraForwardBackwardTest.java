package com.omega.engine.nn.layer.dit.minisora;

import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.Path;

import com.omega.common.utils.RandomUtils;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.gpu.CUDAModules;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.video.MiniSora;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

/** Small GPU smoke test covering MiniSora forward and full backward. */
public class MiniSoraForwardBackwardTest {

    public static void main(String[] args) throws Exception {
        try {
            CUDAModules.initContext();
            MiniSoraConfig config = new MiniSoraConfig(
                    2, 4, 4, 2, 2, 64, 1, 1,
                    32, 4, 4.0f, 10000.0f);
            MiniSora model = new MiniSora(LossType.MSE, UpdaterType.adamw, config);
            model.CUDNN = true;
            model.CUDNN_SDPA = false;
            model.PROPAGATE_DOWN = true;
            model.RUN_MODEL = RunModel.TRAIN;
            model.number = 1;
            model.init();

            // Open the zero-initialized AdaLN gates so the smoke test exercises
            // both joint-attention and MLP gradients on its first step.
            MiniSoraBlock block = model.main.blocks.get(0);
            block.adaLNModulation.weight.setData(RandomUtils.order(
                    block.adaLNModulation.weight.dataLength, 1.0e-5f, 1.0e-4f));
            model.main.finalLayer.projection.weight.setData(RandomUtils.order(
                    model.main.finalLayer.projection.weight.dataLength, 1.0e-4f, 1.0e-4f));

            Tensor latent = new Tensor(1, 2, 4, 4,
                    RandomUtils.order(32, 0.01f, -0.1f), true);
            Tensor time = new Tensor(1, 1, 1, 1, new float[]{0.35f}, true);
            Tensor context = new Tensor(4, 1, 1, 32,
                    RandomUtils.order(128, 0.001f, -0.05f), true);
            Tensor mask = new Tensor(1, 1, 1, 4,
                    new float[]{1.0f, 1.0f, 0.0f, 0.0f}, true);
            Tensor delta = new Tensor(1, 2, 4, 4,
                    RandomUtils.order(32, -0.002f, 0.03f), true);

            Tensor output = model.forward(latent, time, context, mask);
            assertShape(output, 1, 2, 4, 4);
            assertFinite(output, "output");
            float[] maskedReference = output.syncHost().clone();
            float[] changedContextData = context.syncHost().clone();
            for (int i = 2 * 32; i < changedContextData.length; i++) {
                changedContextData[i] += 1000.0f + i;
            }
            Tensor changedContext = new Tensor(4, 1, 1, 32, changedContextData, true);
            Tensor maskedOutput = model.forward(latent, time, changedContext, mask);
            assertArrayClose(maskedReference, maskedOutput.syncHost(), 2.0e-5f,
                    "masked context invariance");
            model.back(delta);
            assertFinite(model.main.diff, "input gradient");
            assertFinite(block.attention.kLinerLayer.diffW,
                    "joint-attention gradient");
            float[] contextGradient = model.main.textProjection.diff.syncHost();
            for (int i = 2 * 32; i < contextGradient.length; i++) {
                if (Math.abs(contextGradient[i]) > 1.0e-6f) {
                    throw new AssertionError("Masked text token received gradient at " + i);
                }
            }
            assertFinite(model.main.textProjection.getMaskTokenDiff(),
                    "mask-token gradient");
            assertNonZero(model.main.textProjection.getMaskTokenDiff(),
                    "mask-token gradient");

            // Exercise dynamic image/video/image sequence-length switching.
            Tensor videoLatent = new Tensor(1, 4, 4, 4,
                    RandomUtils.order(64, 0.005f, -0.1f), true);
            Tensor videoDelta = new Tensor(1, 4, 4, 4,
                    RandomUtils.order(64, -0.001f, 0.03f), true);
            Tensor videoOutput = model.forward(videoLatent, time, context, mask);
            assertShape(videoOutput, 1, 4, 4, 4);
            assertFinite(videoOutput, "video output");
            model.back(videoDelta);
            assertFinite(model.main.diff, "video input gradient");

            Tensor imageOutputAgain = model.forward(latent, time, context, mask);
            assertShape(imageOutputAgain, 1, 2, 4, 4);
            assertFinite(imageOutputAgain, "image output after video batch");
            // Load into a fresh model before any forward. Previously the Q/K
            // norm loader consumed heads*tokens*headDim floats instead of
            // headDim, shifting every later parameter and eventually EOF'ing.
            float[] beforeSave = imageOutputAgain.syncHost().clone();
            Path checkpoint = Files.createTempFile("minisora-roundtrip-", ".model");
            try {
                try (RandomAccessFile stream = new RandomAccessFile(
                        checkpoint.toFile(), "rw")) {
                    model.saveModel(stream);
                }
                MiniSora restored = new MiniSora(
                        LossType.MSE, UpdaterType.adamw, config);
                restored.CUDNN = true;
                restored.CUDNN_SDPA = false;
                restored.RUN_MODEL = RunModel.EVAL;
                try (RandomAccessFile stream = new RandomAccessFile(
                        checkpoint.toFile(), "r")) {
                    restored.loadModel(stream);
                    if (stream.getFilePointer() != stream.length()) {
                        throw new AssertionError("Checkpoint was not consumed exactly.");
                    }
                }
                int headDim = config.hiddenSize / config.heads;
                if (restored.main.blocks.get(0).attention.qNorm.gamma.dataLength
                        != headDim
                        || restored.main.textBlocks.get(0).attention.kNorm.gamma.dataLength
                        != headDim) {
                    throw new AssertionError("Q/K norm gamma must have headDim entries.");
                }
                assertArrayClose(beforeSave,
                        restored.forward(latent, time, context, mask).syncHost(),
                        2.0e-5f, "checkpoint inference roundtrip");
                System.out.println("MiniSora fresh-model checkpoint roundtrip passed.");
            } finally {
                Files.deleteIfExists(checkpoint);
            }
            System.out.println("MiniSora forward/backward GPU smoke test passed.");
        } finally {
            CUDAMemoryManager.free();
        }
    }

    private static void assertShape(Tensor tensor, int n, int c, int h, int w) {
        if (tensor.number != n || tensor.channel != c
                || tensor.height != h || tensor.width != w) {
            throw new AssertionError("Unexpected tensor shape: " + tensor.shape());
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

    private static void assertNonZero(Tensor tensor, String name) {
        for (float value : tensor.syncHost()) {
            if (Math.abs(value) > 1.0e-8f) return;
        }
        throw new AssertionError(name + " is entirely zero.");
    }

    private static void assertArrayClose(float[] expected, float[] actual,
                                         float tolerance, String name) {
        if (expected.length != actual.length) {
            throw new AssertionError(name + " length mismatch.");
        }
        for (int i = 0; i < expected.length; i++) {
            if (Math.abs(expected[i] - actual[i]) > tolerance) {
                throw new AssertionError(name + " differs at " + i + ": "
                        + expected[i] + " vs " + actual[i]);
            }
        }
    }
}
