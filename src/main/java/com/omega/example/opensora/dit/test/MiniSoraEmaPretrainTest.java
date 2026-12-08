package com.omega.example.opensora.dit.test;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.stream.Stream;

import com.google.gson.GsonBuilder;
import com.omega.common.utils.MatrixOperation;
import com.omega.common.utils.RandomUtils;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.gpu.GPUOP;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.dit.minisora.MiniSoraConfig;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.T5Encoder;
import com.omega.engine.nn.network.video.MiniSora;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;
import com.omega.example.dit.models.ICPlan;
import com.omega.example.opensora.dataset.MiniSoraPretrainDataset;
import com.omega.example.opensora.utils.MiniSoraEMA;
import com.omega.example.opensora.utils.MiniSoraEmaCheckpoint;
import com.omega.example.opensora.utils.MiniSoraFlow;
import com.omega.example.opensora.utils.MiniSoraPretrainSampling;
import com.omega.example.opensora.utils.MiniSoraSftSampling;
import com.omega.example.transformer.utils.ModelUtils;
import com.omega.example.transformer.utils.SentencePieceTokenizer;
import jcuda.driver.JCudaDriver;
import jcuda.runtime.JCuda;

/** Independent from-scratch MiniSora pretraining with a weight-only EMA shadow.
 * MiniDance release schedule: 64000 optimizer steps, batch32, lr2e-4,
 * warmup1000, cosine floor0.1, EMA0.999 ramp, AdamW(.9,.95), clip1.
 * Omega keeps T5, LTX49, joint attention and fixed video batches (p_image=0).
 * Captions are English metadata; unconditional captions use EOS before T5.
 * Resume requires this entry's paired checkpoint, not an ordinary .model alone.
 */
public final class MiniSoraEmaPretrainTest {
    private static final String P = "omega.minisora.pretrain.";

    public static void mini_sora_ema_pretrain() throws Exception {
        String dataset = System.getProperty(P + "dataset", "/root/gpufree-data/minidance_scenery_256_f49_24fps");
        Path output = Paths.get(System.getProperty(P + "output", dataset + "/pretrain_ema_models"));
        String resume = System.getProperty(P + "resume");
        int batch = Integer.getInteger(P + "batch", 32);
        int total = Integer.getInteger(P + "steps", 64000);
        int warmup = Integer.getInteger(P + "warmup", 1000);
        int saveEvery = Integer.getInteger(P + "saveEvery", 2000);
        int logEvery = Integer.getInteger(P + "logEvery", 50);
        int keep = Integer.getInteger(P + "keep", 2);
        // For validation only: retain the full LR recipe while stopping after N updates.
        int stopAfter = Integer.getInteger(P + "stopAfter", total);
        long seed = Long.getLong(P + "seed", 0L);
        float peak = Float.parseFloat(System.getProperty(P + "lr", "2e-4"));
        float decay = Float.parseFloat(System.getProperty(P + "ema", "0.999"));
        if (batch <= 0 || saveEvery <= 0 || logEvery <= 0 || keep < 2
                || stopAfter <= 0 || stopAfter > total || !Float.isFinite(decay) || decay < 0 || decay > 1)
            throw new IllegalArgumentException("Invalid pretraining config.");
        MiniSoraSftSampling.learningRate(0, total, warmup, peak);
        MiniSoraConfig config = MiniSoraConfig.ltxBase49(128);
        Path latentFile = Paths.get(dataset, "minisora_latent.bin");
        Path metadata = Paths.get(dataset, "metadata_simple.jsonl");
        Path stats = Paths.get(dataset, "minisora_mean_std.bin");
        Path manifest = Paths.get(dataset, "latent_manifest.json");
        if (!Files.isRegularFile(manifest)) throw new IllegalArgumentException("Missing latent validation manifest.");
        SentencePieceTokenizer tokenizer = new SentencePieceTokenizer("/root/gpufree-data/models/t5/spiece.model");
        MiniSoraPretrainDataset data = new MiniSoraPretrainDataset(dataset, tokenizer, batch,
                config.inChannels * config.maxFrames, config.latentHeight, config.latentWidth, 128, .1f, seed);
        if (data.number != 43562) throw new IllegalArgumentException("Expected 43562 validated pretrain clips.");
        long recordBytes = (long) config.inChannels * config.maxFrames
                * config.latentHeight * config.latentWidth * Float.BYTES;
        if (Files.size(latentFile) != recordBytes * data.number)
            throw new IllegalArgumentException("Latent file contains a truncated/trailing record.");
        Map<String, Object> run = new LinkedHashMap<String, Object>();
        run.put("format", "MiniSora EMA pretrain v1");
        run.put("model", config); run.put("batch", batch); run.put("total_steps", total);
        run.put("warmup", warmup); run.put("peak_lr", peak); run.put("lr_floor_ratio", .1);
        run.put("ema_decay", decay); run.put("seed", seed); run.put("samples", data.number);
        run.put("dataset", dataset); run.put("latent_bytes", Files.size(latentFile));
        run.put("latent_manifest_sha256", MiniSoraEmaCheckpoint.sha256(manifest));
        run.put("metadata_sha256", MiniSoraEmaCheckpoint.sha256(metadata));
        run.put("stats_sha256", MiniSoraEmaCheckpoint.sha256(stats));
        run.put("caption", "en; 10% empty EOS before T5; uniform shuffle; drop_last");
        run.put("time", "shift(sigmoid(N(0,1)),3)");
        run.put("flow", "x_t=(1-t)*x0+t*noise; target=noise-x0");
        run.put("normalization", "(raw_LTX_latent-mean)/std, once");
        run.put("adamw", "betas=(0.9,0.95); weight_decay=0; clip_norm=1");
        run.put("p_image", 0); run.put("rng", "independent step/epoch-derived streams v1");
        run.put("official_reference", "https://github.com/JuniverseLi/minidance#readme");
        String recipe = new GsonBuilder().setPrettyPrinting().create().toJson(run);
        MiniSoraEmaCheckpoint.State restore = null;
        Path restorePath = resume == null ? null : Paths.get(resume);
        if (restorePath != null) restore = MiniSoraEmaCheckpoint.verify(restorePath, recipe);
        if (restore == null && Files.exists(output)) {
            try (Stream<Path> entries = Files.list(output)) {
                if (entries.findAny().isPresent()) throw new IllegalStateException("Refusing nonempty output: " + output);
            }
        }
        Files.createDirectories(output);
        if (restore == null) MiniSoraEmaCheckpoint.writeSync(output.resolve("run_config.json"), recipe);
        System.out.println("MiniSora EMA PRETRAIN samples=" + data.number + " batch=" + batch
                + " steps=" + total + " warmup=" + warmup + " peak_lr=" + peak
                + " from_scratch=" + (restore == null) + " stop_after=" + stopAfter);

        RandomUtils.setSeed(seed);
        T5Encoder t5 = new T5Encoder(LossType.MSE, UpdaterType.adamw, 32128, 24, 16, 128, 1024, 2816, false);
        t5.CUDNN = true; t5.RUN_MODEL = RunModel.EVAL;
        for (Layer layer : t5.paramLayers) layer.freeze = true;
        ModelUtils.loadModel(t5, "/root/gpufree-data/models/t5/t5_encoder.model");
        MiniSora model = new MiniSora(LossType.MSE, UpdaterType.adamw, config);
        model.CUDNN = true; model.CUDNN_SDPA = true; model.RUN_MODEL = RunModel.TRAIN;
        configureAdam(model);
        if (restore != null) {
            MiniSoraEmaCheckpoint.loadWeights(model, restorePath.resolve("online.model"));
            MiniSoraEmaCheckpoint.restoreOptimizer(model, restorePath, restore);
        }
        model.init();
        Tensor mean = new Tensor(config.inChannels, 1, 1, 1, true);
        Tensor std = new Tensor(config.inChannels, 1, 1, 1, true);
        MiniSoraTest.loadMS(stats.toString(), mean, std);
        int channels = config.inChannels * config.maxFrames;
        int thw = config.maxFrames * config.latentHeight * config.latentWidth;
        Tensor latent = new Tensor(batch, channels, 8, 8, true);
        Tensor label = new Tensor(batch * 128, 1, 1, 1, true);
        Tensor t5Mask = new Tensor(batch, 1, 1, 128, true);
        Tensor textMask = new Tensor(batch, 1, 1, 128, true);
        Tensor time = new Tensor(batch, 1, 1, 1, true);
        Tensor noise = new Tensor(batch, channels, 8, 8, true);
        Tensor xt = new Tensor(batch, channels, 8, 8, true);
        Tensor target = new Tensor(batch, channels, 8, 8, true);
        ICPlan icplan = new ICPlan(model.tensorOP);
        MiniSoraFlow flow = new MiniSoraFlow(model);
        MiniSoraEMA ema = null;
        int step = restore == null ? 0 : restore.step;
        int stepsPerEpoch = data.number / batch;
        int epoch = -1; int[][] indices = null;
        double lossSum = 0, normSum = 0; int count = 0;
        long start = System.nanoTime(), windowStart = start;
        try {
            while (step < stopAfter) {
                int currentEpoch = step / stepsPerEpoch, iteration = step % stepsPerEpoch;
                boolean resetPrefetch = currentEpoch != epoch;
                if (resetPrefetch) { epoch = currentEpoch; indices = data.epoch(epoch); }
                int[] next = indices[(iteration + 1) % indices.length];
                data.loadData(indices[iteration], next, latent, label, t5Mask, textMask,
                        resetPrefetch ? 0 : iteration);
                Tensor context = t5.forward(label, t5Mask);
                icplan.latend_norm(latent, mean, std, thw);
                MiniSoraPretrainSampling.times(time.data, batch, seed, step, 3);
                time.hostToDevice();
                GPUOP.getInstance().cudaRandn(noise, MiniSoraPretrainSampling.seed(seed, step, 4));
                flow.prepare(latent, noise, time, xt, target);
                model.learnRate = MiniSoraSftSampling.learningRate(step, total, warmup, peak);
                Tensor prediction = model.forward(xt, time, context, textMask);
                if (ema == null) {
                    ema = new MiniSoraEMA(model, decay);
                    if (restore != null) {
                        MiniSoraEmaCheckpoint.loadWeights(ema.model, restorePath.resolve("ema.model"));
                        ema.restoreUpdates(restore.emaUpdates);
                    }
                    System.out.println("EMA initialized parameters=" + ema.parameterCount()
                            + " fp32_MiB=" + ema.parameterCount() * 4 / 1048576.0);
                }
                float value = MatrixOperation.sum(model.loss(prediction, target).syncHost()) / batch;
                if (!Float.isFinite(value)) throw new IllegalStateException("Nonfinite loss before update " + (step + 1));
                model.back(model.lossDiff(prediction, target));
                float norm = model.gradNormFast().syncHost()[0];
                if (!Float.isFinite(norm)) throw new IllegalStateException("Nonfinite gradient before update " + (step + 1));
                model.clipGradNormFast(1);
                model.update();
                ema.updateAfterOptimizer(step + 1);
                JCudaDriver.cuCtxSynchronize();
                step++; count++; lossSum += value; normSum += norm;
                if (step == 1 || step % logEvery == 0 || step == stopAfter) {
                    long now = System.nanoTime();
                    System.out.println("pretrain{" + step + "/" + total + "} epoch=" + (epoch + 1)
                            + " lr=" + model.learnRate + " loss=" + lossSum / count
                            + " grad_norm=" + normSum / count + " ema_updates=" + ema.getUpdates()
                            + " ema_metadata_uploads=" + ema.getMetadataUploads()
                            + " ms/step=" + (now - windowStart) / 1e6 / count
                            + " elapsed_s=" + (now - start) / 1e9);
                    count = 0; lossSum = normSum = 0; windowStart = now;
                }
                if (step % saveEvery == 0 || step == stopAfter) {
                    Path saved = MiniSoraEmaCheckpoint.save(output, model, ema, step, recipe, keep);
                    System.out.println("PAIRED_CHECKPOINT_SAVED " + saved + " optimizer_state=true");
                    windowStart = System.nanoTime();
                }
            }
            MiniSoraEmaCheckpoint.writeSync(output.resolve(step == total ? "TRAINING_COMPLETE" : "STOPPED_AFTER_VALIDATION"),
                    "steps=" + step + " total=" + total + "\n");
            System.out.println("MINISORA_EMA_PRETRAIN_" + (step == total ? "COMPLETE" : "VALIDATION_STOP") + " steps=" + step);
        } finally {
            JCudaDriver.cuCtxSynchronize();
            if (ema != null) ema.close();
        }
    }

    public static void configureAdam(MiniSora model) {
        model.weight_decay = 0;
        Map<String, Float> params = new LinkedHashMap<String, Float>();
        params.put("beta1", .9f); params.put("beta2", .95f); params.put("weight_decay", 0f);
        model.updaterParams = params;
        for (Layer layer : model.paramLayers) if (layer.updater != null) layer.updater.params = params;
    }

    /** Inference continues to use MiniSoraTest, explicitly selecting EMA + empty-EOS CFG. */
    public static void mini_sora_ema_test() throws Exception {
        System.setProperty("omega.minisora.emptyPromptCfg", "true");
        if (System.getProperty("omega.minisora.inferenceModel") == null)
            throw new IllegalArgumentException("Set omega.minisora.inferenceModel to the selected ema.model.");
        MiniSoraTest.mini_sora_test();
    }

    public static void main(String[] args) throws Exception {
        JCuda.setExceptionsEnabled(true); JCudaDriver.setExceptionsEnabled(true);
        try {
            if (args.length == 1 && "sample".equals(args[0])) mini_sora_ema_test();
            else mini_sora_ema_pretrain();
        } finally { CUDAMemoryManager.freeAll(); }
    }
}
