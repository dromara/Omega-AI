package com.omega.example.opensora.dit.test;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.Map;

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
import com.omega.example.opensora.dataset.MiniSoraSftDataset;
import com.omega.example.opensora.utils.MiniSoraFlow;
import com.omega.example.opensora.utils.MiniSoraSftSampling;
import com.omega.example.opensora.utils.MiniSoraEMA;
import com.omega.example.transformer.utils.ModelUtils;
import com.omega.example.transformer.utils.SentencePieceTokenizer;

import jcuda.driver.JCudaDriver;
import jcuda.runtime.JCuda;

/**
 * Independent SFT entry for the existing T5/LTX MiniSora checkpoint.
 * MiniDance SFT defaults: 3000 steps, lr=5e-5, warmup=100,
 * scene-balanced replacement sampling, CFG dropout=0.1 and EMA=0.999.
 * Omega adaptation: English short captions and fixed 49-frame video batches
 * (p_image=0), retaining pretraining's model layout and reusable GPU buffers.
 * Legacy pretraining initializes from ordinary weights. To fine-tune EMA
 * pretraining, set omega.minisora.sft.init to the selected step_XXXXXX/ema.model.
 * Both SFT copies start there with fresh moments and EMA counters. These SFT
 * .model files contain weights, not Adam state.
 */
public class MiniSoraSftTest {
    private static final String PREFIX = "omega.minisora.sft.";

    public static void mini_sora_sft() throws Exception {
        String dataset = System.getProperty(PREFIX + "dataset",
                "/root/gpufree-data/minidance_sft_256_f49_24fps");
        Path initial = Paths.get(System.getProperty(PREFIX + "init",
                "/root/gpufree-data/minidance_scenery_256_f49_24fps/models/minisora_b.model"));
        Path output = Paths.get(System.getProperty(PREFIX + "output", dataset + "/sft_models"));
        int batch = Integer.getInteger(PREFIX + "batch", 30);
        int steps = Integer.getInteger(PREFIX + "steps", 3000);
        int warmup = Integer.getInteger(PREFIX + "warmup", 100);
        int saveEvery = Integer.getInteger(PREFIX + "saveEvery", 500);
        int logEvery = Integer.getInteger(PREFIX + "logEvery", 50);
        long seed = Long.getLong(PREFIX + "seed", 0L);
        float peak = Float.parseFloat(System.getProperty(PREFIX + "lr", "5e-5"));
        if (batch <= 0 || saveEvery <= 0 || logEvery <= 0) {
            throw new IllegalArgumentException("SFT batch/save/log intervals must be positive.");
        }
        MiniSoraSftSampling.learningRate(0, steps, warmup, peak);
        requireFile(initial);
        requireFile(Paths.get(dataset, "READY"));
        requireFile(Paths.get(dataset, "verification.json"));
        if (Files.exists(output)) {
            try (java.util.stream.Stream<Path> entries = Files.list(output)) {
                if (entries.findAny().isPresent()) {
                    throw new IOException("Refusing to overwrite a nonempty SFT output: " + output);
                }
            }
        }
        Files.createDirectories(output);
        RandomUtils.setSeed(seed);
        final int contextLength = 128;
        MiniSoraConfig config = MiniSoraConfig.ltxBase49(contextLength);
        SentencePieceTokenizer tokenizer = new SentencePieceTokenizer(
                "/root/gpufree-data/models/t5/spiece.model");
        MiniSoraSftDataset data = new MiniSoraSftDataset(dataset, tokenizer, batch,
                config.inChannels * config.maxFrames, config.latentHeight,
                config.latentWidth, contextLength, 0.1f, seed);
        if (data.number != 11496) throw new IllegalArgumentException("Expected 11496 official SFT samples.");

        Map<String, Object> run = new LinkedHashMap<String, Object>();
        run.put("initial_checkpoint", initial.toString());
        run.put("dataset", dataset);
        run.put("samples", data.number);
        run.put("steps", steps);
        run.put("batch", batch);
        run.put("warmup", warmup);
        run.put("peak_lr", peak);
        run.put("lr_floor_ratio", 0.1);
        run.put("save_every", saveEvery);
        run.put("seed", seed);
        run.put("model_config", config);
        run.put("scene_sampling", "replacement; max(scene_count,100)^-0.5; drop_last");
        run.put("caption", "official short English; 10% true empty prompt with EOS before T5");
        run.put("flow", "x_t=(1-t)*x0+t*noise; target=noise-x0");
        run.put("time", "shift(sigmoid(N(0,1)),3)");
        run.put("normalization", "(raw_LTX_latent-mean)/std, applied once");
        run.put("adamw", "fresh moments; betas=(0.9,0.95); weight_decay=0; clip_norm=1");
        run.put("ema", "min(0.999,(1+zero_based_step)/(10+zero_based_step))");
        run.put("p_image", 0.0);
        run.put("initialization", "copy configured init weights into online and EMA; reset AdamW moments and EMA step");
        Files.write(output.resolve("run_config.json"), new GsonBuilder().setPrettyPrinting()
                .create().toJson(run).getBytes(StandardCharsets.UTF_8));
        System.out.println("MiniSora SFT init=" + initial + " samples=" + data.number
                + " batch=" + batch + " steps=" + steps + " peak_lr=" + peak
                + " warmup=" + warmup + " p_image=0.0; fresh AdamW + EMA.");

        T5Encoder t5 = new T5Encoder(LossType.MSE, UpdaterType.adamw,
                32128, 24, 16, contextLength, 1024, 2816, false);
        t5.CUDNN = true;
        t5.RUN_MODEL = RunModel.EVAL;
        for (Layer layer : t5.paramLayers) layer.freeze = true;
        ModelUtils.loadModel(t5, "/root/gpufree-data/models/t5/t5_encoder.model");
        MiniSora model = new MiniSora(LossType.MSE, UpdaterType.adamw, config);
        model.CUDNN = true;
        model.CUDNN_SDPA = true;
        model.learnRate = peak;
        // Updaters are constructed inside the model constructor; replace their
        // captured parameter maps before their first AdamW kernel is created.
        model.weight_decay = 0;
        Map<String, Float> adam = new LinkedHashMap<String, Float>();
        adam.put("beta1", 0.9f);
        adam.put("beta2", 0.95f);
        adam.put("weight_decay", 0.0f);
        model.updaterParams = adam;
        for (Layer layer : model.paramLayers) {
            if (layer.updater != null) layer.updater.params = adam;
        }
        ModelUtils.loadModel(model, initial.toString());
        model.init();
        model.RUN_MODEL = RunModel.TRAIN;
        MiniSoraEMA emaController = new MiniSoraEMA(model, 0.999f);
        try {
        MiniSora ema = emaController.model;

        Tensor mean = new Tensor(config.inChannels, 1, 1, 1, true);
        Tensor std = new Tensor(config.inChannels, 1, 1, 1, true);
        MiniSoraTest.loadMS(dataset + "/minisora_mean_std.bin", mean, std);
        int channels = config.inChannels * config.maxFrames;
        int thw = config.maxFrames * config.latentHeight * config.latentWidth;
        Tensor latent = new Tensor(batch, channels, config.latentHeight, config.latentWidth, true);
        Tensor label = new Tensor(batch * contextLength, 1, 1, 1, true);
        Tensor t5Mask = new Tensor(batch, 1, 1, contextLength, true);
        Tensor textMask = new Tensor(batch, 1, 1, contextLength, true);
        Tensor time = new Tensor(batch, 1, 1, 1, true);
        Tensor noise = new Tensor(batch, channels, config.latentHeight, config.latentWidth, true);
        Tensor xt = new Tensor(batch, channels, config.latentHeight, config.latentWidth, true);
        Tensor target = new Tensor(batch, channels, config.latentHeight, config.latentWidth, true);
        ICPlan icplan = new ICPlan(model.tensorOP);
        MiniSoraFlow flow = new MiniSoraFlow(model);
        int step = 0;
        double lossWindow = 0, gradWindow = 0;
        int windowCount = 0;
        long start = System.nanoTime(), windowStart = start;
        while (step < steps) {
            int[][] indices = data.shuffle();
            if (indices.length == 0) throw new IllegalStateException("SFT batch exceeds dataset.");
            for (int it = 0; it < indices.length && step < steps; it++) {
                model.learnRate = MiniSoraSftSampling.learningRate(step, steps, warmup, peak);
                int[] next = indices[(it + 1) % indices.length];
                data.loadData(indices[it], next, latent, label, t5Mask, textMask, it);
                JCudaDriver.cuCtxSynchronize();
                Tensor context = t5.forward(label, t5Mask);
                // Keep the current model's raw-latent normalization and flow convention.
                icplan.latend_norm(latent, mean, std, thw);
                for (int b = 0; b < batch; b++) {
                    double z = RandomUtils.getInstance().nextGaussian();
                    time.data[b] = MiniSoraFlow.shiftTime((float) (1 / (1 + Math.exp(-z))), 3.0f);
                }
                time.hostToDevice();
                GPUOP.getInstance().cudaRandn(noise);
                flow.prepare(latent, noise, time, xt, target);
                Tensor prediction = model.forward(xt, time, context, textMask);
                Tensor loss = model.loss(prediction, target);
                float value = MatrixOperation.sum(loss.syncHost()) / batch;
                if (!Float.isFinite(value)) throw new IllegalStateException("Nonfinite loss before step " + (step + 1));
                model.back(model.lossDiff(prediction, target));
                float norm = model.gradNormFast().syncHost()[0];
                if (!Float.isFinite(norm)) throw new IllegalStateException("Nonfinite gradient before step " + (step + 1));
                model.clipGradNormFast(1.0f);
                model.update();
                emaController.updateAfterOptimizer(step + 1);
                JCudaDriver.cuCtxSynchronize();
                step++;
                lossWindow += value;
                gradWindow += norm;
                windowCount++;
                if (step == 1 || step % logEvery == 0 || step == steps) {
                    long now = System.nanoTime();
                    System.out.println("sft{" + step + "/" + steps + "} lr=" + model.learnRate
                            + " loss=" + lossWindow / windowCount
                            + " grad_norm=" + gradWindow / windowCount
                            + " ms/step=" + (now - windowStart) / 1e6 / windowCount
                            + " elapsed_s=" + (now - start) / 1e9);
                    lossWindow = gradWindow = 0;
                    windowCount = 0;
                    windowStart = now;
                }
                if (step % saveEvery == 0 || step == steps) {
                    String stem = step == steps ? "minisora_sft" : String.format("minisora_sft_%06d", step);
                    saveCheckpoint(model, output.resolve(stem + ".model"), Files.size(initial));
                    saveCheckpoint(ema, output.resolve(stem + "_ema.model"), Files.size(initial));
                    Files.write(output.resolve("progress.json"), ("{\"step\":" + step
                            + ",\"total\":" + steps + ",\"loss\":" + value
                            + ",\"model\":\"" + stem + ".model\",\"ema\":\""
                            + stem + "_ema.model\",\"optimizer_state_saved\":false}")
                            .getBytes(StandardCharsets.UTF_8));
                    // Exclude checkpoint serialization from the next training window timing.
                    windowStart = System.nanoTime();
                }
            }
        }
        Files.write(output.resolve("TRAINING_COMPLETE"), ("SFT completed " + steps + " steps\n")
                .getBytes(StandardCharsets.UTF_8));
        System.out.println("MINISORA_SFT_COMPLETE steps=" + steps + " output=" + output);
        } finally {
            JCudaDriver.cuCtxSynchronize();
            emaController.close();
        }
    }

    private static void saveCheckpoint(MiniSora model, Path path, long expectedBytes) throws Exception {
        if (Files.exists(path)) throw new IOException("Checkpoint already exists: " + path);
        Path partial = path.resolveSibling(path.getFileName() + ".partial");
        Files.createFile(partial);
        try (RandomAccessFile file = new RandomAccessFile(partial.toFile(), "rw")) {
            model.saveModel(file);
            file.getFD().sync();
            if (file.length() != expectedBytes || file.getFilePointer() != expectedBytes) {
                throw new IOException("Checkpoint size mismatch: " + file.length() + "/" + expectedBytes);
            }
        }
        Files.move(partial, path, StandardCopyOption.ATOMIC_MOVE);
        System.out.println("Saved SFT checkpoint: " + path);
    }

    private static void requireFile(Path path) throws IOException {
        if (!Files.isRegularFile(path) || Files.size(path) == 0) throw new IOException("Missing file: " + path);
    }

    /** Local SFT inference uses the same empty-EOS CFG branch as SFT training. */
    public static void mini_sora_sft_test() throws Exception {
        System.setProperty("omega.minisora.emptyPromptCfg", "true");
        if (System.getProperty("omega.minisora.inferenceModel") == null) {
            System.setProperty("omega.minisora.inferenceModel",
                    "D:\\models\\minisora\\minisora_sft_ema.model");
        }
        if (System.getProperty("omega.minisora.inferenceOutput") == null) {
            System.setProperty("omega.minisora.inferenceOutput", "D:\\models\\minisora\\samples_sft");
        }
        MiniSoraTest.mini_sora_test();
    }

    public static void main(String[] args) throws Exception {
        JCuda.setExceptionsEnabled(true);
        JCudaDriver.setExceptionsEnabled(true);
        try {
            if (args.length == 1 && "sample".equals(args[0])) mini_sora_sft_test();
            else mini_sora_sft();
        }
        finally { CUDAMemoryManager.freeAll(); }
    }
}
