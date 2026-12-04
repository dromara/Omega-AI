package com.omega.example.opensora.dit.test;

import java.awt.image.BufferedImage;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import com.omega.common.utils.ImageUtils;
import com.omega.common.utils.MatrixOperation;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.gpu.GPUOP;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.dit.minisora.MiniSoraConfig;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.T5Encoder;
import com.omega.engine.nn.network.vae.LTXVideo_VAE;
import com.omega.engine.nn.network.video.MiniSora;
import com.omega.engine.optimizer.MBSGDOptimizer;
import com.omega.engine.optimizer.lr.LearnRateUpdate;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;
import com.omega.example.dit.models.ICPlan;
import com.omega.example.dit.utils.DatasetCreater;
import com.omega.example.opensora.dataset.MiniSoraDataset;
import com.omega.example.opensora.utils.MiniSoraFlow;
import com.omega.example.opensora.utils.VideoReaderExample;
import com.omega.example.opensora.utils.VideoWriter;
import com.omega.example.transformer.utils.LagJsonReader;
import com.omega.example.transformer.utils.SentencePieceTokenizer;
import com.omega.example.transformer.utils.ModelUtils;
import com.omega.example.transformer.utils.bpe.BinDataType;

/** MiniSora training entry kept separate from the legacy VideoDiT tests. */
public class MiniSoraTest {

    private static final float MASKED_ATTENTION_VALUE = -3.4028e+38f;

    /**
     * Encode the prepared 48-frame MiniDance clips with the LTX-Video 0.9
     * VAE. Latents are written in metadata order as contiguous float32 data.
     * The resulting logical layout is [N,128,6,8,8], stored in Omega's
     * flattened [N,768,8,8] representation.
     */
    public static void createMiniSoraVideoLatendByJson() throws Exception {
        String datasetPath =
                "/root/gpufree-data/minidance_scenery_256_f48_24fps";
        String metadataPath = datasetPath + "/metadata_simple.jsonl";
        String outputPath = datasetPath + "/minisora_latent.bin";
        String vaeModelPath = "/root/gpufree-data/ltx_vae.model";

        requireFile(metadataPath);
        requireFile(vaeModelPath);

        List<Map<String, Object>> metadata = LagJsonReader.readRowJsonFile2Obj(metadataPath);
        if (metadata == null || metadata.isEmpty()) {
            throw new IOException("Empty MiniSora metadata: "
                    + metadataPath);
        }

        int numFrames = 48;
        int height = 256;
        int width = 256;
        int patchSizeT = 1;
        int patchSize = 4;
        int[] blockOutChannels = new int[] {128, 256, 512, 512};
        int[] layersPerBlock = new int[] {4, 3, 3, 3, 4};
        boolean[] spatioTemporalScaling =
                new boolean[] {true, true, true, false};

        LTXVideo_VAE vae = new LTXVideo_VAE(
                LossType.MSE, UpdaterType.adamw, numFrames, height, width,
                patchSizeT, patchSize, blockOutChannels, layersPerBlock,
                spatioTemporalScaling);
        vae.CUDNN = true;
        vae.RUN_MODEL = RunModel.EVAL;
        ModelUtils.loadModel(vae, vaeModelPath);

        int batchSize = 4;
        int inputChannels = 3 * numFrames;
        int totalBatches = (metadata.size() + batchSize - 1) / batchSize;
        Tensor input = null;

        File outputFile = new File(outputPath);
        try (FileOutputStream writer = new FileOutputStream(outputFile)) {
            for (int batch = 0; batch < totalBatches; batch++) {
                long start = System.nanoTime();
                int offset = batch * batchSize;
                int currentBatch = Math.min(
                        batchSize, metadata.size() - offset);
                if (input == null || input.number != currentBatch) {
                    input = new Tensor(currentBatch, inputChannels,
                            height, width, true);
                }

                for (int index = 0; index < currentBatch; index++) {
                    Map<String, Object> record = metadata.get(offset + index);
                    Object pathValue = record.get("path");
                    if (pathValue == null
                            || pathValue.toString().trim().isEmpty()) {
                        throw new IOException(
                                "Missing video path at metadata index "
                                + (offset + index));
                    }
                    File videoFile = new File(pathValue.toString());
                    if (!videoFile.isAbsolute()) {
                        videoFile = new File(datasetPath,
                                pathValue.toString());
                    }
                    requireFile(videoFile.getAbsolutePath());
                    VideoReaderExample.loadVideo2Tensor(
                            videoFile.getAbsolutePath(), numFrames,
                            height, width, input, index);
                }

                input.hostToDevice();
                Tensor latent = vae.encode(input);
                if (latent.number != currentBatch
                        || latent.channel != 128
                        || latent.height != 6 * 8
                        || latent.width != 8) {
                    throw new IllegalStateException(
                            "Unexpected LTX latent shape: ["
                            + latent.number + "," + latent.channel + ","
                            + latent.height + "," + latent.width + "]");
                }
                DatasetCreater.writeTensor(latent, writer);

                double costMs = (System.nanoTime() - start) / 1e6;
                System.out.println((batch + 1) + "/" + totalBatches
                        + " videos=" + (offset + currentBatch) + "/"
                        + metadata.size() + " cost[" + costMs
                        + "ms] finish.");
            }
        }

        long expectedBytes = (long) metadata.size() * 128L * 6L
                * 8L * 8L * Float.BYTES;
        if (outputFile.length() != expectedBytes) {
            throw new IOException("MiniSora latent file size mismatch. "
                    + "expected=" + expectedBytes + ", actual="
                    + outputFile.length());
        }
        System.out.println("create [" + metadata.size()
                + "] MiniSora latents finish: " + outputPath);
    }

    /**
     * Train MiniSora on pre-encoded 48-frame, 256x256 clips.
     *
     * LTX latent layout: [B,128,6,8,8]. Omega tensors flatten C and T to
     * [B,768,8,8]. Text is tokenized from metadata and passed through the
     * frozen T5 encoder during every training batch.
     */
    public static void mini_sora_train() throws Exception {
        String datasetPath ="/root/gpufree-data/minidance_scenery_256_f48_24fps";
        String latentPath = datasetPath + "/minisora_latent.bin";
        String metadataPath = datasetPath + "/metadata_simple.jsonl";
        String meanStdPath = "/root/gpufree-data/"
                + "minidance_scenery_256_f48_24fps/"
                + "minisora_mean_std.bin";
        requireFile(latentPath);
        requireFile(metadataPath);
        requireFile(meanStdPath);

        String modelPath = datasetPath + "/models";
        File modelDirectory = new File(modelPath);
        if (!modelDirectory.exists() && !modelDirectory.mkdirs()) {
            throw new IOException("Unable to create model directory: "
                    + modelPath);
        }
        String weightPath = modelPath + "/minisora_b_";

        int batchSize = 16;
        int maxContext = 128;
        int t5EmbedDim = 1024;

        /**
         * t5
         */
        String tokenizer_path = "/root/gpufree-data/models/t5/spiece.model";
		SentencePieceTokenizer tokenizer = new SentencePieceTokenizer(tokenizer_path);
		int voc_size = 32128;
		int num_layers = 24;
		int head_num = 16;
		int d_ff = 2816;
		T5Encoder t5 = new T5Encoder(LossType.MSE, UpdaterType.adamw, voc_size, num_layers, head_num, maxContext, t5EmbedDim, d_ff, false);
		t5.CUDNN = true;
		t5.RUN_MODEL = RunModel.EVAL;
		String t5_model_path = "/root/gpufree-data/models/t5/t5_encoder.model";
		com.omega.example.transformer.utils.ModelUtils.loadModel(t5, t5_model_path);

        MiniSoraConfig config = MiniSoraConfig.ltxBase48(maxContext);
        int latentChannels = config.inChannels * config.maxFrames;
        MiniSoraDataset dataLoader = new MiniSoraDataset(
                latentPath, metadataPath, "en", tokenizer, batchSize,
                latentChannels, config.latentHeight, config.latentWidth,
                maxContext, BinDataType.float32);

        MiniSora dit = new MiniSora(LossType.MSE, UpdaterType.adamw, config);
        dit.CUDNN = true;
        dit.CUDNN_SDPA = true;
        dit.learnRate = 2e-4f;

        // To resume training, load a checkpoint with the exact same config.
        // ModelUtils.loadModel(dit, modelPath + "/minisora_b_1.model");

        Tensor mean = new Tensor(config.inChannels, 1, 1, 1, true);
        Tensor std = new Tensor(config.inChannels, 1, 1, 1, true);
        loadMS(meanStdPath, mean, std);

        ICPlan icplan = new ICPlan(dit.tensorOP);
        MiniSoraFlow flow = new MiniSoraFlow(dit);

        float ltxVaeScalingFactor = 1.0f;
        float timestepShift = 3.0f;
        float captionDropProbability = 0.1f;
        int checkpointEveryEpochs = 1;
        MBSGDOptimizer optimizer = new MBSGDOptimizer(
                dit, 100, 0.00001f, batchSize,
                LearnRateUpdate.NONE, false);
        optimizer.train_mini_sora_flow(
                t5, dataLoader, flow, icplan, weightPath, mean, std,
                ltxVaeScalingFactor, timestepShift, captionDropProbability,
                checkpointEveryEpochs);

        String saveModelPath = modelPath + "/minisora_b.model";
        ModelUtils.saveModel(dit, saveModelPath);
    }

    /**
     * MiniSora text-to-video inference.
     *
     * The sampler follows MiniDance's official Rectified Flow implementation:
     * shifted Euler timesteps from 1 to 0, with standard classifier-free
     * guidance. Each prompt is sampled independently to keep peak memory low.
     */
    public static void mini_sora_test() throws Exception {
        String datasetPath =
                "/root/gpufree-data/minidance_scenery_256_f48_24fps";
        String modelPath = datasetPath + "/models/minisora_b.model";
        String outputPath = datasetPath + "/samples";
        String meanStdPath = datasetPath + "/minisora_mean_std.bin";
        String tokenizerPath = "/root/gpufree-data/models/t5/spiece.model";
        String t5ModelPath =
                "/root/gpufree-data/models/t5/t5_encoder.model";
        String vaeModelPath = "/root/gpufree-data/ltx_vae.model";

        requireFile(modelPath);
        requireFile(meanStdPath);
        requireFile(tokenizerPath);
        requireFile(t5ModelPath);
        requireFile(vaeModelPath);
        File outputDirectory = new File(outputPath);
        if (!outputDirectory.exists() && !outputDirectory.mkdirs()) {
            throw new IOException("Unable to create sample directory: "
                    + outputPath);
        }

        int batchSize = 1;
        int maxContext = 128;
        int textDim = 1024;
        int numFrames = 48;
        int height = 256;
        int width = 256;
        int sampleSteps = 30;
        int outputFps = 24;
        float cfgScale = 5.0f;
        float timestepShift = 3.0f;
        float latentScalingFactor = 1.0f;

        SentencePieceTokenizer tokenizer =
                new SentencePieceTokenizer(tokenizerPath);
        T5Encoder t5 = new T5Encoder(
                LossType.MSE, UpdaterType.adamw, 32128, 24, 16,
                maxContext, textDim, 2816, false);
        t5.CUDNN = true;
        t5.RUN_MODEL = RunModel.EVAL;
        ModelUtils.loadModel(t5, t5ModelPath);

        MiniSoraConfig config = MiniSoraConfig.ltxBase48(maxContext);
        MiniSora dit = new MiniSora(
                LossType.MSE, UpdaterType.adamw, config);
        dit.CUDNN = true;
        dit.CUDNN_SDPA = true;
        dit.RUN_MODEL = RunModel.EVAL;
        ModelUtils.loadModel(dit, modelPath);

        int patchSizeT = 1;
        int patchSize = 4;
        int[] blockOutChannels = new int[] {128, 256, 512, 512};
        int[] layersPerBlock = new int[] {4, 3, 3, 3, 4};
        boolean[] spatioTemporalScaling =
                new boolean[] {true, true, true, false};
        LTXVideo_VAE vae = new LTXVideo_VAE(
                LossType.MSE, UpdaterType.adamw, numFrames, height, width,
                patchSizeT, patchSize, blockOutChannels, layersPerBlock,
                spatioTemporalScaling);
        vae.CUDNN = true;
        vae.RUN_MODEL = RunModel.EVAL;
        ModelUtils.loadModel(vae, vaeModelPath);

        Tensor mean = new Tensor(config.inChannels, 1, 1, 1, true);
        Tensor std = new Tensor(config.inChannels, 1, 1, 1, true);
        loadMS(meanStdPath, mean, std);
        ICPlan icplan = new ICPlan(dit.tensorOP);

        Tensor label = new Tensor(
                batchSize * maxContext, 1, 1, 1, true);
        Tensor t5Mask = new Tensor(
                batchSize, 1, 1, maxContext, true);
        Tensor attentionMask = new Tensor(
                batchSize, 1, 1, maxContext, true);
        Tensor nullLabel = new Tensor(
                batchSize * maxContext, 1, 1, 1, true);
        Tensor nullT5Mask = new Tensor(
                batchSize, 1, 1, maxContext, true);
        Tensor nullAttentionMask = new Tensor(
                batchSize, 1, 1, maxContext, true);
        Tensor time = new Tensor(batchSize, 1, 1, 1, true);
        Tensor latent = new Tensor(
                batchSize, config.inChannels * config.maxFrames,
                config.latentHeight, config.latentWidth, true);
        Tensor video = new Tensor(
                batchSize * numFrames, 3, height, width, true);

        // The unconditional branch must use the empty prompt's own masks.
        loadT5Prompt(tokenizer, "", maxContext, nullLabel,
                nullT5Mask, nullAttentionMask);
        Tensor nullOutput = t5.forward(nullLabel, nullT5Mask);
        Tensor nullContext = Tensor.createGPUTensor(
                null, nullOutput.shape(), true);
        nullOutput.copyGPU(nullContext);

        Tensor context = null;
        String[] prompts = buildMiniSoraPrompts();
        int thw = config.maxFrames * config.latentHeight
                * config.latentWidth;
        for (int promptIndex = 0; promptIndex < prompts.length;
                promptIndex++) {
            String prompt = prompts[promptIndex];
            loadT5Prompt(tokenizer, prompt, maxContext, label,
                    t5Mask, attentionMask);
            Tensor contextOutput = t5.forward(label, t5Mask);
            context = Tensor.createGPUTensor(
                    context, contextOutput.shape(), true);
            contextOutput.copyGPU(context);

            GPUOP.getInstance().cudaRandn(latent);
            sampleMiniSoraEulerCfg(dit, latent, time, context,
                    attentionMask, nullContext, nullAttentionMask,
                    sampleSteps, cfgScale, timestepShift);

            if (latentScalingFactor != 1.0f) {
                dit.tensorOP.mul(latent,
                        1.0f / latentScalingFactor, latent);
            }
            icplan.latend_un_norm(latent, mean, std, thw);
            Tensor result = vae.decode(latent);
            vae.tensorOP.permute(
                    result,
                    video,
                    new int[] {batchSize, 3, numFrames, height, width},
                    new int[] {batchSize, numFrames, 3, height, width},
                    new int[] {0, 2, 1, 3, 4});
            video.data = MatrixOperation.clampSelf(
                    video.syncHost(), -1.0f, 1.0f);

            String fileName = String.format(
                    "minisora_%02d.mp4", promptIndex + 1);
            writeVideo(video, numFrames, height, width, outputFps,
                    new File(outputDirectory, fileName).getAbsolutePath());
            System.out.println("sample [" + (promptIndex + 1) + "/"
                    + prompts.length + "] " + fileName + " <- " + prompt);
        }
    }

    /** Official MiniDance Euler + CFG sampler, adapted to Omega tensors. */
    private static Tensor sampleMiniSoraEulerCfg(
            MiniSora dit, Tensor latent, Tensor time,
            Tensor context, Tensor attentionMask,
            Tensor nullContext, Tensor nullAttentionMask,
            int steps, float cfgScale, float shift) {
        if (steps <= 0 || shift <= 0.0f) {
            throw new IllegalArgumentException(
                    "steps and timestep shift must be positive.");
        }
        for (int step = 0; step < steps; step++) {
            float rawTime = 1.0f - step / (float) steps;
            float rawNextTime =
                    1.0f - (step + 1) / (float) steps;
            float shiftedTime = MiniSoraFlow.shiftTime(rawTime, shift);
            float shiftedNextTime =
                    MiniSoraFlow.shiftTime(rawNextTime, shift);
            for (int batch = 0; batch < time.dataLength; batch++) {
                time.data[batch] = shiftedTime;
            }
            time.hostToDevice();

            Tensor velocity = dit.forwardWithCfg(
                    latent, time, context, attentionMask,
                    nullContext, nullAttentionMask, cfgScale);
            // x_{i+1} = x_i + (shifted_t_{i+1}-shifted_t_i) * v.
            dit.tensorOP.mulPlus(
                    velocity, shiftedNextTime - shiftedTime, latent);
        }
        return latent;
    }

    /** Build T5 ids plus the T5 additive mask and MiniSora 0/1 mask. */
    private static void loadT5Prompt(
            SentencePieceTokenizer tokenizer, String prompt,
            int maxContext, Tensor label, Tensor t5Mask,
            Tensor attentionMask) {
        int[] ids = tokenizer.encodeInt(prompt, maxContext);
        int pad = tokenizer.pad();
        boolean emptyPrompt = prompt == null || prompt.trim().isEmpty();
        for (int token = 0; token < maxContext; token++) {
            int id = token < ids.length ? ids[token] : pad;
            // SentencePieceTokenizer currently returns all PAD for "".
            // Keep one valid EOS token so T5 never receives an all-masked row.
            if (emptyPrompt && token == 0 && id == pad) {
                id = tokenizer.eos();
            }
            label.data[token] = id;
            if (id == pad) {
                t5Mask.data[token] = MASKED_ATTENTION_VALUE;
                attentionMask.data[token] = 0.0f;
            } else {
                t5Mask.data[token] = 0.0f;
                attentionMask.data[token] = 1.0f;
            }
        }
        label.hostToDevice();
        t5Mask.hostToDevice();
        attentionMask.hostToDevice();
    }

    /** Eight MiniDance demo prompts followed by four in-domain prompts. */
    public static String[] buildMiniSoraPrompts() {
        return new String[] {
            "Ocean waves rolling onto a sandy beach at sunset, golden light on the water.",
            "A waterfall cascading down mossy rocks into a clear pool.",
            "Aerial view of a turquoise river winding through autumn forest.",
            "Golden wheat field swaying in the wind at sunset.",
            "Sunlight streaming through tall pine trees in a misty forest.",
            "Ocean waves crashing against dark rocks.",
            "海上日落，金色余晖映在水面。",
            "湖面倒映着雪山，微风吹起涟漪。",
            "White clouds drifting slowly over layers of green mountains.",
            "Snowflakes falling gently across a quiet pine forest.",
            "The northern lights flowing across a clear night sky above a frozen lake.",
            "Morning fog moving through a lush valley as sunlight appears behind the mountains."
        };
    }

    private static void writeVideo(
            Tensor video, int frames, int height, int width,
            int fps, String outputPath) throws Exception {
        ImageUtils imageUtils = new ImageUtils();
        List<BufferedImage> images = new ArrayList<BufferedImage>(frames);
        for (int frame = 0; frame < frames; frame++) {
            float[] data = video.getByNumber(frame);
            int[][] rgb = ImageUtils.color2argb(
                    data, 3, height, width);
            images.add(imageUtils.convertRGBImage(rgb));
        }
        VideoWriter writer = new VideoWriter(
                outputPath, fps, width, height);
        writer.writeAll(images);
    }

    private static void requireFile(String path) throws IOException {
        File file = new File(path);
        if (!file.isFile() || file.length() == 0L) {
            throw new IOException("Missing or empty MiniSora data file: "
                    + path);
        }
    }

    public static void loadMS(String meanStdPath, Tensor mean, Tensor std)
            throws IOException {
        try (RandomAccessFile file = new RandomAccessFile(meanStdPath, "r")) {
            com.omega.engine.nn.network.utils.ModelUtils.loadParams(
                    file, mean);
            com.omega.engine.nn.network.utils.ModelUtils.loadParams(
                    file, std);
            validateLtxStats(mean, std);
            System.out.println("load mean std success...");
        }
    }

    private static void validateLtxStats(Tensor mean, Tensor std)
            throws IOException {
        float[] meanData = mean.syncHost();
        float[] stdData = std.syncHost();
        for (int channel = 0; channel < stdData.length; channel++) {
            if (!Float.isFinite(meanData[channel])
                    || !Float.isFinite(stdData[channel])
                    || stdData[channel] <= 0.0f) {
                throw new IOException(
                        "Invalid LTX latent statistics at channel "
                        + channel + ": mean=" + meanData[channel]
                        + ", std=" + stdData[channel]);
            }
        }
    }

    public static void main(String[] args) {
        try {
//            createMiniSoraVideoLatendByJson();
//            mini_sora_train();
            mini_sora_test();
        } catch (Exception e) {
            e.printStackTrace();
        } finally {
            try {
                CUDAMemoryManager.freeAll();
            } catch (Exception e) {
                e.printStackTrace();
            }
        }
    }
}
