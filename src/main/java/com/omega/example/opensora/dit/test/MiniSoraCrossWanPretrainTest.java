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
import com.omega.engine.nn.layer.gpu.CudnnCrossFlashAttentionKernel;
import com.omega.engine.nn.layer.gpu.CudnnFlashAttentionKernel;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.T5Encoder;
import com.omega.engine.nn.network.video.MiniSoraCross;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;
import com.omega.example.dit.models.ICPlan;
import com.omega.example.opensora.dataset.MiniSoraPretrainDataset;
import com.omega.example.opensora.utils.MiniSoraCrossEMA;
import com.omega.example.opensora.utils.MiniSoraCrossEmaCheckpoint;
import com.omega.example.opensora.utils.MiniSoraFlow;
import com.omega.example.opensora.utils.MiniSoraCrossGradientAccumulator;
import com.omega.example.opensora.utils.MiniSoraPretrainSampling;
import com.omega.example.opensora.utils.MiniSoraSftSampling;
import com.omega.example.opensora.utils.MiniSoraWanData;
import com.omega.example.transformer.utils.ModelUtils;
import com.omega.example.transformer.utils.SentencePieceTokenizer;
import jcuda.driver.JCudaDriver;
import jcuda.runtime.JCuda;

/** Independent from-scratch MiniSoraCross pretraining with a weight-only EMA shadow.
 * MiniDance release schedule: 64000 optimizer steps, target batch32, lr2e-4,
 * warmup1000, cosine floor0.1, EMA0.999 ramp, AdamW(.9,.95), clip1.
 * Omega keeps T5, Wan2.2 33-frame latents, video self-attention + text cross-attention and fixed video batches (p_image=0).
 * Default effective batch32 (two physical batch16 passes on the 48GB server).
 * This is a separate from-scratch model, not an LTX checkpoint continuation.
 * Captions are English metadata; unconditional captions use EOS before T5.
 * Resume requires this entry's paired checkpoint, not an ordinary .model alone.
 */
public final class MiniSoraCrossWanPretrainTest {
    public static final String FORMAT = "MiniSoraCross Wan2.2 33-frame EMA pretrain v1";
    private static final String P = MiniSoraCrossWanTest.P;

    public static void mini_sora_cross_wan_pretrain() throws Exception {
        String dataset = MiniSoraCrossWanTest.dataDirectory().toString();
        Path output = Paths.get(System.getProperty(P + "output", dataset + "/cross_pretrain_ema_models"));
        String resume = System.getProperty(P + "resume");
        int effectiveBatch = Integer.getInteger(P + "batch", 32);
        int batch = Integer.getInteger(P + "microBatch", Math.min(16, effectiveBatch));
        if (batch <= 0 || effectiveBatch < batch || effectiveBatch % batch != 0)
            throw new IllegalArgumentException("Effective batch must be divisible by microBatch.");
        int accumulation = effectiveBatch / batch;
        int total = Integer.getInteger(P + "steps", 64000);
        int warmup = Integer.getInteger(P + "warmup", 1000);
        int saveEvery = Integer.getInteger(P + "saveEvery", 10000);
        int logEvery = Integer.getInteger(P + "logEvery", 50);
        int keep = Integer.getInteger(P + "keep", 7);
        // For validation only: retain the full LR recipe while stopping after N updates.
        int stopAfter = Integer.getInteger(P + "stopAfter", total);
        long seed = Long.getLong(P + "seed", 0L);
        float peak = Float.parseFloat(System.getProperty(P + "lr", "2e-4"));
        float decay = Float.parseFloat(System.getProperty(P + "ema", "0.999"));
        if (batch <= 0 || saveEvery <= 0 || logEvery <= 0 || keep < 2
                || stopAfter <= 0 || stopAfter > total || !Float.isFinite(decay) || decay < 0 || decay > 1)
            throw new IllegalArgumentException("Invalid pretraining config.");
        MiniSoraSftSampling.learningRate(0, total, warmup, peak);
        MiniSoraConfig config = MiniSoraConfig.wanBase33(128);
        Path latentFile = Paths.get(dataset, "minisora_latent.bin");
        Path metadata = Paths.get(dataset, "metadata_simple.jsonl");
        Path stats = Paths.get(dataset, "minisora_mean_std.bin");
        Path manifest = Paths.get(dataset, "latent_manifest.json");
        MiniSoraWanData.Manifest validated = MiniSoraWanData.verify(Paths.get(dataset),
                Boolean.parseBoolean(System.getProperty(P + "verifyLatents", "true")));
        Path tokenizerPath = MiniSoraCrossWanTest.required("tokenizer", "/root/gpufree-data/models/t5/spiece.model");
        Path t5Path = MiniSoraCrossWanTest.required("t5", "/root/gpufree-data/models/t5/t5_encoder.model");
        SentencePieceTokenizer tokenizer = new SentencePieceTokenizer(tokenizerPath.toString());
        MiniSoraPretrainDataset data = new MiniSoraPretrainDataset(dataset, tokenizer, batch,
                config.inChannels * config.maxFrames, config.latentHeight, config.latentWidth, 128, .1f, seed);
        if (data.number != validated.videos) throw new IllegalArgumentException("Wan metadata/latent count mismatch.");
        long recordBytes = (long) config.inChannels * config.maxFrames
                * config.latentHeight * config.latentWidth * Float.BYTES;
        if (Files.size(latentFile) != recordBytes * data.number)
            throw new IllegalArgumentException("Latent file contains a truncated/trailing record.");
        Map<String, Object> run = new LinkedHashMap<String, Object>();
        boolean flash = Boolean.parseBoolean(System.getProperty(P + "flash", "true"));
        String videoAttention = flash && CudnnFlashAttentionKernel.isLoaded() ? "cudnn_sdpa" : "cublas";
        String textCrossAttention = flash && CudnnCrossFlashAttentionKernel.isLoaded() ? "cudnn_sdpa" : "cublas";
        run.put("format", FORMAT);
        run.put("gradient_revision", "out_of_place_qk_permute_v1");
        run.put("video_attention", videoAttention);
        run.put("text_cross_attention", textCrossAttention);
        run.put("architecture", "video_self_3d -> text_cross -> ffn; text_refiner_once; external_learned_padding");
        run.put("model", config); run.put("batch", effectiveBatch); run.put("micro_batch", batch); run.put("gradient_accumulation", accumulation); run.put("total_steps", total);
        run.put("warmup", warmup); run.put("peak_lr", peak); run.put("lr_floor_ratio", .1);
        run.put("ema_decay", decay); run.put("seed", seed); run.put("samples", data.number);
        run.put("dataset", dataset); run.put("latent_bytes", Files.size(latentFile));
        run.put("latent_manifest_sha256", MiniSoraCrossEmaCheckpoint.sha256(manifest));
        run.put("metadata_sha256", MiniSoraCrossEmaCheckpoint.sha256(metadata));
        run.put("stats_sha256", MiniSoraCrossEmaCheckpoint.sha256(stats));
        run.put("t5_sha256", MiniSoraCrossEmaCheckpoint.sha256(t5Path));
        run.put("tokenizer_sha256", MiniSoraCrossEmaCheckpoint.sha256(tokenizerPath));
        run.put("caption", "en; 10% empty EOS before T5; uniform shuffle; drop_last");
        run.put("time", "shift(sigmoid(N(0,1)),3)");
        run.put("flow", "x_t=(1-t)*x0+t*noise; target=noise-x0");
        run.put("normalization", "(raw_Wan22_posterior_mean-mean)/std, once");
        run.put("adamw", "betas=(0.9,0.95); weight_decay=0; clip_norm=1");
        run.put("p_image", 0); run.put("rng", "independent step/epoch-derived streams v1");
        run.put("official_reference", "https://github.com/JuniverseLi/minidance#readme");
        String recipe = new GsonBuilder().setPrettyPrinting().create().toJson(run);
        MiniSoraCrossEmaCheckpoint.State restore = null;
        Path restorePath = resume == null ? null : Paths.get(resume);
        if (restorePath != null) restore = MiniSoraCrossEmaCheckpoint.verify(restorePath, recipe);
        if (restore == null && Files.exists(output)) {
            try (Stream<Path> entries = Files.list(output)) {
                if (entries.findAny().isPresent()) throw new IllegalStateException("Refusing nonempty output: " + output);
            }
        }
        Files.createDirectories(output);
        if (restore == null) MiniSoraCrossEmaCheckpoint.writeSync(output.resolve("run_config.json"), recipe);
        System.out.println("MiniSoraCross WAN33 EMA PRETRAIN samples=" + data.number + " batch=" + effectiveBatch + " micro_batch=" + batch + " accumulation=" + accumulation
                + " steps=" + total + " warmup=" + warmup + " peak_lr=" + peak
                + " from_scratch=" + (restore == null) + " stop_after=" + stopAfter
                + " video_attention=" + videoAttention + " text_cross_attention=" + textCrossAttention);

        RandomUtils.setSeed(seed);
        T5Encoder t5 = new T5Encoder(LossType.MSE, UpdaterType.adamw, 32128, 24, 16, 128, 1024, 2816, false);
        t5.CUDNN = true; t5.RUN_MODEL = RunModel.EVAL;
        for (Layer layer : t5.paramLayers) layer.freeze = true;
        ModelUtils.loadModel(t5, t5Path.toString());
        MiniSoraCross model = new MiniSoraCross(LossType.MSE, UpdaterType.adamw, config);
        model.CUDNN = true; model.CUDNN_SDPA = flash; model.RUN_MODEL = RunModel.TRAIN;
        configureAdam(model);
        if (restore != null) {
            MiniSoraCrossEmaCheckpoint.loadWeights(model, restorePath.resolve("online.model"));
            MiniSoraCrossEmaCheckpoint.restoreOptimizer(model, restorePath, restore);
        }
        model.init();
        Tensor mean = new Tensor(config.inChannels, 1, 1, 1, true);
        Tensor std = new Tensor(config.inChannels, 1, 1, 1, true);
        MiniSoraTest.loadMS(stats.toString(), mean, std);
        int channels = config.inChannels * config.maxFrames;
        int thw = config.maxFrames * config.latentHeight * config.latentWidth;
        Tensor latent = new Tensor(batch, channels, config.latentHeight, config.latentWidth, true);
        Tensor label = new Tensor(batch * 128, 1, 1, 1, true);
        Tensor t5Mask = new Tensor(batch, 1, 1, 128, true);
        Tensor textMask = new Tensor(batch, 1, 1, 128, true);
        Tensor time = new Tensor(batch, 1, 1, 1, true);
        Tensor noise = new Tensor(batch, channels, config.latentHeight, config.latentWidth, true);
        Tensor xt = new Tensor(batch, channels, config.latentHeight, config.latentWidth, true);
        Tensor target = new Tensor(batch, channels, config.latentHeight, config.latentWidth, true);
        ICPlan icplan = new ICPlan(model.tensorOP);
        MiniSoraFlow flow = new MiniSoraFlow(model);
        MiniSoraCrossEMA ema = null;
        int step = restore == null ? 0 : restore.step;
        int stepsPerEpoch = data.number / effectiveBatch;
        if (stepsPerEpoch == 0) throw new IllegalArgumentException("Dataset is smaller than effective batch.");
        MiniSoraCrossGradientAccumulator accumulator = accumulation > 1 ? new MiniSoraCrossGradientAccumulator(model, accumulation) : null;
        float[] logicalTimes = new float[effectiveBatch];
        int epoch = -1; int[][] indices = null;
        double lossSum = 0, normSum = 0; int count = 0;
        long start = System.nanoTime(), windowStart = start;
        try {
            while (step < stopAfter) {
                int currentEpoch = step / stepsPerEpoch, iteration = step % stepsPerEpoch;
                boolean resetPrefetch = currentEpoch != epoch;
                if (resetPrefetch) { epoch = currentEpoch; indices = data.epoch(epoch); }
                MiniSoraPretrainSampling.times(logicalTimes, effectiveBatch, seed, step, 3);
                double stepLoss = 0;
                for (int micro = 0; micro < accumulation; micro++) {
                    int microIteration = iteration * accumulation + micro;
                    int[] next = indices[(microIteration + 1) % (stepsPerEpoch * accumulation)];
                    data.loadData(indices[microIteration], next, latent, label, t5Mask, textMask,
                    resetPrefetch && micro == 0 ? 0 : microIteration);
                    Tensor context = t5.forward(label, t5Mask);
                    icplan.latend_norm(latent, mean, std, thw);
                    System.arraycopy(logicalTimes, micro * batch, time.data, 0, batch);
                    time.hostToDevice();
                    GPUOP.getInstance().cudaRandn(noise, MiniSoraPretrainSampling.seed(seed, (long) step * accumulation + micro, 4));
                    flow.prepare(latent, noise, time, xt, target);
                    model.learnRate = MiniSoraSftSampling.learningRate(step, total, warmup, peak);
                    Tensor prediction = model.forward(xt, time, context, textMask);
                    if (ema == null) {
                        ema = new MiniSoraCrossEMA(model, decay);
                        if (restore != null) {
                            MiniSoraCrossEmaCheckpoint.loadWeights(ema.model, restorePath.resolve("ema.model"));
                            ema.restoreUpdates(restore.emaUpdates);
                        }
                        System.out.println("EMA initialized parameters=" + ema.parameterCount()
                        + " fp32_MiB=" + ema.parameterCount() * 4 / 1048576.0);
                    }
                    float value = MatrixOperation.sum(model.loss(prediction, target).syncHost()) / batch;
                    if (!Float.isFinite(value)) throw new IllegalStateException("Nonfinite loss before update " + (step + 1));
                    MiniSoraCrossGradientAccumulator.clearCurrent(model);
                    model.back(model.lossDiff(prediction, target));
                    if (accumulator != null) accumulator.collect();
                    stepLoss += value / accumulation;
                }
                if (accumulator != null) accumulator.finish();
                float norm = model.gradNormFast().syncHost()[0];
                if (!Float.isFinite(norm)) throw new IllegalStateException("Nonfinite gradient before update " + (step + 1));
                model.clipGradNormFast(1);
                model.update();
                ema.updateAfterOptimizer(step + 1);
                JCudaDriver.cuCtxSynchronize();
                step++; count++; lossSum += stepLoss; normSum += norm;
                if (step == 1 || step % logEvery == 0 || step == stopAfter) {
                    long now = System.nanoTime();
                    System.out.println("wan33_cross_pretrain{" + step + "/" + total + "} epoch=" + (epoch + 1)
                            + " lr=" + model.learnRate + " loss=" + lossSum / count
                            + " grad_norm=" + normSum / count + " ema_updates=" + ema.getUpdates()
                            + " ema_metadata_uploads=" + ema.getMetadataUploads()
                            + " ms/step=" + (now - windowStart) / 1e6 / count
                            + " elapsed_s=" + (now - start) / 1e9);
                    count = 0; lossSum = normSum = 0; windowStart = now;
                }
                if (step % saveEvery == 0 || step == stopAfter) {
                    Path saved = MiniSoraCrossEmaCheckpoint.save(output, model, ema, step, recipe, keep);
                    System.out.println("PAIRED_CHECKPOINT_SAVED " + saved + " optimizer_state=true");
                    windowStart = System.nanoTime();
                }
            }
            MiniSoraCrossEmaCheckpoint.writeSync(output.resolve(step == total ? "TRAINING_COMPLETE" : "STOPPED_AFTER_VALIDATION"),
                    "steps=" + step + " total=" + total + "\n");
            System.out.println("MINISORA_CROSS_WAN33_EMA_PRETRAIN_" + (step == total ? "COMPLETE" : "VALIDATION_STOP") + " steps=" + step);
        } finally {
            JCudaDriver.cuCtxSynchronize();
            if (ema != null) ema.close();
        }
    }

    public static void configureAdam(MiniSoraCross model) {
        model.weight_decay = 0;
        Map<String, Float> params = new LinkedHashMap<String, Float>();
        params.put("beta1", .9f); params.put("beta2", .95f); params.put("weight_decay", 0f);
        model.updaterParams = params;
        for (Layer layer : model.paramLayers) if (layer.updater != null) layer.updater.params = params;
    }

    public static void main(String[] args) throws Exception {
        JCuda.setExceptionsEnabled(true); JCudaDriver.setExceptionsEnabled(true);
        try {
            if (args.length == 1 && "sample".equals(args[0])) MiniSoraCrossWanTest.mini_sora_cross_wan_test();
            else mini_sora_cross_wan_pretrain();
        } finally { CUDAMemoryManager.freeAll(); }
    }
}
