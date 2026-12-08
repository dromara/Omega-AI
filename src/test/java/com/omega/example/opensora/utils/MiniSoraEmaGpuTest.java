package com.omega.example.opensora.utils;

import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import com.omega.common.utils.RandomUtils;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.dit.minisora.MiniSoraConfig;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.utils.EMAKernel;
import com.omega.engine.nn.network.video.MiniSora;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;
import com.omega.example.opensora.dit.test.MiniSoraEmaPretrainTest;
import jcuda.driver.JCudaDriver;
import jcuda.runtime.JCuda;

/** GPU tests: every parameter's EMA equation, no online trajectory change,
 * pointer-cache reuse/invalidation, checkpoint coverage and optimizer resume.
 * Uses small real MiniSora blocks, not mocks or a second training architecture. */
public final class MiniSoraEmaGpuTest {
    private static final MiniSoraConfig CONFIG = new MiniSoraConfig(2, 4, 4, 2, 2,
            64, 2, 1, 1, 32, 4, 4, 10000);

    public static void main(String[] args) throws Exception {
        JCuda.setExceptionsEnabled(true); JCudaDriver.setExceptionsEnabled(true);
        try {
            cacheTest();
            MiniSora online = create();
            online.main.blocks.get(0).adaLNModulation.weight.setData(RandomUtils.order(
                    online.main.blocks.get(0).adaLNModulation.weight.dataLength, .00001f, .0001f));
            online.main.finalLayer.projection.weight.setData(RandomUtils.order(
                    online.main.finalLayer.projection.weight.dataLength, .0001f, .0001f));
            Tensor x = new Tensor(1, 4, 4, 4, RandomUtils.order(64, .005f, -.1f), true);
            Tensor t = new Tensor(1, 1, 1, 1, new float[] {.4f}, true);
            Tensor context = new Tensor(4, 1, 1, 32, RandomUtils.order(128, .001f, -.05f), true);
            Tensor mask = new Tensor(1, 1, 1, 4, new float[] {1, 1, 0, 0}, true);
            Tensor target = new Tensor(1, 4, 4, 4, RandomUtils.order(64, -.001f, .03f), true);
            online.forward(x, t, context, mask);
            MiniSoraEMA ema = new MiniSoraEMA(online, .999f);
            compare(online, ema.model, 0, "initial independent clone");
            Path initial = Files.createTempFile("minisora-ema-init-", ".model");
            try (RandomAccessFile out = new RandomAccessFile(initial.toFile(), "rw")) { online.saveModel(out); }
            MiniSora baseline = create();
            MiniSoraEmaCheckpoint.loadWeights(baseline, initial);
            Files.delete(initial);
            List<Tensor> params = MiniSoraEMA.parameters(online);
            float[][] expected = new float[params.size()][];
            for (int i = 0; i < params.size(); i++) expected[i] = params.get(i).syncHost().clone();
            Path output = Files.createTempDirectory("minisora-ema-checkpoint-");
            MiniSora resumed = null; MiniSoraEMA resumedEma = null;
            double maxError = 0;
            for (int step = 1; step <= 3; step++) {
                update(online, x, t, context, mask, target);
                ema.updateAfterOptimizer(step);
                update(baseline, x, t, context, mask, target);
                JCudaDriver.cuCtxSynchronize();
                compare(online, baseline, 1e-7f, "EMA on/off online trajectory");
                float d = MiniSoraSftSampling.emaDecay(step - 1);
                List<Tensor> shadows = MiniSoraEMA.parameters(ema.model);
                for (int i = 0; i < params.size(); i++) {
                    float[] p = params.get(i).syncHost(), e = shadows.get(i).syncHost();
                    for (int j = 0; j < p.length; j++) {
                        expected[i][j] = d * expected[i][j] + (1 - d) * p[j];
                        maxError = Math.max(maxError, Math.abs(expected[i][j] - e[j]));
                        if (!Float.isFinite(e[j]) || Math.abs(expected[i][j] - e[j]) > 2e-6f)
                            throw new AssertionError("EMA equation at parameter " + i + ":" + j);
                    }
                }
                if (step == 2) {
                    Path saved = MiniSoraEmaCheckpoint.save(output, online, ema, step, "tiny-test", 2);
                    MiniSoraEmaCheckpoint.State state = MiniSoraEmaCheckpoint.verify(saved, "tiny-test");
                    resumed = create();
                    MiniSoraEmaCheckpoint.loadWeights(resumed, saved.resolve("online.model"));
                    MiniSoraEmaCheckpoint.restoreOptimizer(resumed, saved, state);
                    resumedEma = new MiniSoraEMA(resumed, .999f);
                    MiniSoraEmaCheckpoint.loadWeights(resumedEma.model, saved.resolve("ema.model"));
                    resumedEma.restoreUpdates(state.emaUpdates);
                    compare(online, resumed, 0, "online weight roundtrip");
                    compare(ema.model, resumedEma.model, 0, "EMA weight roundtrip");
                    try { MiniSoraEmaCheckpoint.verify(saved, "wrong-recipe"); throw new AssertionError("Bad recipe accepted"); }
                    catch (java.io.IOException expectedFailure) { }
                }
            }
            update(resumed, x, t, context, mask, target);
            resumedEma.updateAfterOptimizer(3);
            JCudaDriver.cuCtxSynchronize();
            compare(online, resumed, 1e-7f, "AdamW resume next update");
            compare(ema.model, resumedEma.model, 1e-7f, "EMA resume next update");
            if (ema.getUpdates() != 3 || ema.getMetadataUploads() != 1) throw new AssertionError("EMA counter/cache");
            try { ema.updateAfterOptimizer(5); throw new AssertionError("Skipped optimizer step accepted"); }
            catch (IllegalStateException expectedFailure) { }
            // Fixed latent, time and text: EMA serialization preserves inference too.
            ema.model.CUDNN = true; ema.model.CUDNN_SDPA = false;
            resumedEma.model.CUDNN = true; resumedEma.model.CUDNN_SDPA = false;
            float[] a = ema.model.forward(x, t, context, mask).syncHost().clone();
            float[] b = resumedEma.model.forward(x, t, context, mask).syncHost();
            for (int i = 0; i < a.length; i++) if (Math.abs(a[i] - b[i]) > 2e-6)
                throw new AssertionError("Restored EMA inference differs");
            System.out.println("EMA_GPU_PASS parameters=" + ema.parameterCount()
                    + " tensors=" + params.size() + " max_cpu_error=" + maxError
                    + " metadata_uploads=" + ema.getMetadataUploads()
                    + " online_trajectory=unchanged adam_resume=pass inference_roundtrip=pass checkpoint=" + output);
            ema.close(); resumedEma.close();
        } finally { JCudaDriver.cuCtxSynchronize(); CUDAMemoryManager.freeAll(); }
    }

    private static MiniSora create() throws Exception {
        MiniSora model = new MiniSora(LossType.MSE, UpdaterType.adamw, CONFIG);
        model.CUDNN = true; model.CUDNN_SDPA = false; model.RUN_MODEL = RunModel.TRAIN;
        model.learnRate = .0001f;
        MiniSoraEmaPretrainTest.configureAdam(model);
        model.init(); return model;
    }

    private static void update(MiniSora model, Tensor x, Tensor t, Tensor context, Tensor mask, Tensor target) {
        Tensor prediction = model.forward(x, t, context, mask);
        model.loss(prediction, target);
        model.back(model.lossDiff(prediction, target));
        model.update();
    }

    private static void compare(MiniSora a, MiniSora b, float tolerance, String label) {
        JCudaDriver.cuCtxSynchronize();
        List<Tensor> pa = MiniSoraEMA.parameters(a), pb = MiniSoraEMA.parameters(b);
        if (pa.size() != pb.size()) throw new AssertionError(label + " count");
        for (int i = 0; i < pa.size(); i++) {
            float[] x = pa.get(i).syncHost(), y = pb.get(i).syncHost();
            for (int j = 0; j < x.length; j++) if (!Float.isFinite(x[j]) || !Float.isFinite(y[j])
                    || Math.abs(x[j] - y[j]) > tolerance) throw new AssertionError(label + " at " + i + ":" + j
                            + " " + x[j] + " vs " + y[j]);
        }
    }

    private static void cacheTest() {
        MiniSora owner = new MiniSora(LossType.MSE, UpdaterType.adamw, CONFIG);
        EMAKernel kernel = new EMAKernel(owner.cudaManager);
        Tensor source = new Tensor(1, 1, 1, 257, RandomUtils.order(257, .01f, -.1f), true);
        Tensor shadow = new Tensor(1, 1, 1, 257, true);
        kernel.update(Arrays.asList(shadow), Arrays.asList(source), 0);
        kernel.update(Arrays.asList(shadow), Arrays.asList(source), .9f);
        JCudaDriver.cuCtxSynchronize();
        if (kernel.getMetadataUploads() != 1) throw new AssertionError("Metadata uploaded repeatedly");
        Tensor replacement = new Tensor(1, 1, 1, 257, RandomUtils.order(257, -.01f, .2f), true);
        kernel.update(Arrays.asList(shadow), Arrays.asList(replacement), 0);
        JCudaDriver.cuCtxSynchronize();
        if (kernel.getMetadataUploads() != 2 || !Arrays.equals(shadow.syncHost(), replacement.syncHost()))
            throw new AssertionError("Pointer change did not invalidate metadata");
        kernel.free();
    }
}
