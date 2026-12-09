package com.omega.example.opensora.dit.test;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import com.omega.common.utils.ImageUtils;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.gpu.GPUOP;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.dit.minisora.MiniSoraConfig;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.T5Encoder;
import com.omega.engine.nn.network.vae.Wan2_2_VAE;
import com.omega.engine.nn.network.vae.WanVAEWeightLoader;
import com.omega.engine.nn.network.video.MiniSoraCross;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;
import com.omega.example.opensora.utils.MiniSoraCrossEmaCheckpoint;
import com.omega.example.opensora.utils.MiniSoraFlow;
import com.omega.example.opensora.utils.MiniSoraWanData;
import com.omega.example.opensora.utils.VideoWriter;
import com.omega.example.transformer.utils.SentencePieceTokenizer;

import jcuda.driver.JCudaDriver;
import jcuda.runtime.JCuda;

/** Independent Wan33 Cross model training and inference entry. */
public final class MiniSoraCrossWanTest {
    public static final String P = "omega.minisora.cross.wan33.";
    public static final String SOURCE = MiniSoraWanTest.SOURCE;
    private MiniSoraCrossWanTest() { }

    public static Path dataDirectory() {
		return Paths.get(System.getProperty(P + "data", System.getProperty(P + "source", SOURCE) + "/wan22_33"));
	}

    public static Path required(String property, String fallback) throws IOException {
		Path path = Paths.get(System.getProperty(P + property, fallback));
		if (!Files.isRegularFile(path) || Files.size(path) == 0)
			throw new IOException("Missing file: " + path + "; configure -D" + P + property + "=...");
		return path;
	}

    public static void mini_sora_cross_wan_test() throws Exception {
        String directory = "D:\\models\\minisora_wan\\crossattn\\";
        mini_sora_cross_wan_test(directory + "ema.model", directory + "samples");
    }

    static void mini_sora_cross_wan_test(String defaultModelPath, String defaultOutputPath) throws Exception {
		String modelPath = System.getProperty(P + "model", defaultModelPath);
		String outputPath = System.getProperty(P + "samples", defaultOutputPath);
		String tokenizerPath = System.getProperty(P + "tokenizer", "D:\\models\\t5_L\\spiece.model");
		String t5ModelPath = System.getProperty(P + "t5", "D:\\models\\t5_L\\t5_encoder.model");
		String vaeManifestPath = System.getProperty(P + "vaeManifest", "D:\\models\\wan2.2_vae\\wan22_vae.json");
		String vaeModelPath = System.getProperty(P + "vaeWeights", "D:\\models\\wan2.2_vae\\wan22_vae.bin");

		int batchSize = 1;
		int maxContext = 128;
		int textDim = 1024;
		int numFrames = 33;
		int height = 256;
		int width = 256;
		int sampleSteps = Integer.getInteger(P + "sampleSteps", 30);
		int outputFps = 12;
		float cfgScale = Float.parseFloat(System.getProperty(P + "cfg", "5"));
		float timestepShift = Float.parseFloat(System.getProperty(P + "timestepShift", "3"));
		Long seed = System.getProperty(P + "seed") == null ? null : Long.valueOf(System.getProperty(P + "seed"));
		if (sampleSteps <= 0 || !Float.isFinite(cfgScale) || cfgScale < 0 || !Float.isFinite(timestepShift)
				|| timestepShift <= 0)
			throw new IllegalArgumentException("Invalid sampling steps, CFG or timestep shift.");

		Path checkpoint = required("model", modelPath);
		Path tokenizerFile = required("tokenizer", tokenizerPath);
		Path t5File = required("t5", t5ModelPath);
		required("vaeManifest", vaeManifestPath);
		required("vaeWeights", vaeModelPath);
		// A standalone .model is enough for local inference. Validate the paired
		// training configuration/hash when its state.json is supplied alongside it.
		JsonObject recipe = validateInferenceCheckpoint(checkpoint, maxContext);
		if (recipe != null) verifyTextAssets(recipe, tokenizerFile, t5File);
		Path outputDirectory = Paths.get(outputPath);
		Files.createDirectories(outputDirectory);
		String[] prompts = MiniSoraTest.buildMiniSoraPrompts();
		String custom = System.getProperty(P + "prompt");
		if (custom != null)
			prompts = new String[] { custom };
		for (int index = 0; index < prompts.length; index++) {
			Path output = outputDirectory.resolve(sampleFileName(index));
			if (Files.exists(output))
				throw new IOException("Preview already exists: " + output + "; configure -D" + P + "samples");
		}

		SentencePieceTokenizer tokenizer = new SentencePieceTokenizer(tokenizerPath);
		T5Encoder t5 = new T5Encoder(LossType.MSE, UpdaterType.adamw, 32128, 24, 16, maxContext, textDim, 2816, false);
		t5.CUDNN = true;
		t5.RUN_MODEL = RunModel.EVAL;
		com.omega.example.transformer.utils.ModelUtils.loadModel(t5, t5ModelPath);

		MiniSoraConfig config = MiniSoraConfig.wanBase33(maxContext);
		MiniSoraCross dit = new MiniSoraCross(LossType.MSE, UpdaterType.adamw, config);
		dit.CUDNN = true;
		dit.CUDNN_SDPA = Boolean.parseBoolean(System.getProperty(P + "flash", "false"));
		dit.RUN_MODEL = RunModel.EVAL;
		MiniSoraCrossEmaCheckpoint.loadWeights(dit, checkpoint);

		Wan2_2_VAE vae = Wan2_2_VAE.decoderOnly(numFrames, height, width);
		vae.CUDNN = true;
		vae.RUN_MODEL = RunModel.EVAL;
		WanVAEWeightLoader.load(vae, vaeManifestPath, vaeModelPath);
		if (vae.latentFrames != config.maxFrames || vae.latentHeight != config.latentHeight
				|| vae.latentWidth != config.latentWidth || config.inChannels != 48)
			throw new IllegalStateException("MiniSoraCross latent config does not match the Wan decoder.");

		Tensor label = new Tensor(batchSize * maxContext, 1, 1, 1, true);
		Tensor t5Mask = new Tensor(batchSize, 1, 1, maxContext, true);
		Tensor attentionMask = new Tensor(batchSize, 1, 1, maxContext, true);
		Tensor nullLabel = new Tensor(batchSize * maxContext, 1, 1, 1, true);
		Tensor nullT5Mask = new Tensor(batchSize, 1, 1, maxContext, true);
		Tensor nullAttentionMask = new Tensor(batchSize, 1, 1, maxContext, true);
		Tensor time = new Tensor(batchSize, 1, 1, 1, true);
		Tensor latent = new Tensor(batchSize, config.inChannels * config.maxFrames, config.latentHeight,
				config.latentWidth, true);
		Tensor video = new Tensor(batchSize * numFrames, 3, height, width, true);

		// Match Wan pretraining: an empty caption retains one valid EOS token.
		// Do not zero the entire MiniSoraCross mask as in the legacy LTX trainer.
		loadT5Prompt(tokenizer, "", maxContext, nullLabel, nullT5Mask, nullAttentionMask);
		Tensor nullOutput = t5.forward(nullLabel, nullT5Mask);
		Tensor nullContext = nullOutput.createLike();
		nullOutput.copyGPU(nullContext);
		Tensor context = nullOutput.createLike();

		System.out.println("Wan decode: latent=" + config.inChannels + "x" + config.maxFrames + "x"
				+ config.latentHeight + "x" + config.latentWidth + ", output=" + numFrames + "x" + height + "x" + width
				+ ", fps=" + outputFps + ", steps=" + sampleSteps + ", cfg=" + cfgScale + ", shift=" + timestepShift);
		for (int promptIndex = 0; promptIndex < prompts.length; promptIndex++) {
			String prompt = prompts[promptIndex];
			loadT5Prompt(tokenizer, prompt, maxContext, label, t5Mask, attentionMask);
			t5.forward(label, t5Mask).copyGPU(context);

			if (seed == null)
				GPUOP.getInstance().cudaRandn(latent);
			else
				GPUOP.getInstance().cudaRandn(latent, seed);
			sampleEulerCfg(dit, latent, time, context, attentionMask, nullContext, nullAttentionMask, sampleSteps,
					cfgScale, timestepShift);

			// Wan.decode accepts normalized latents and applies its official
			// 48-channel mean/std internally. No external latend_un_norm here.
			Tensor result = vae.decode(latent);
			String fileName = sampleFileName(promptIndex);
			writeVideo(vae, result, video, outputDirectory.resolve(fileName));
			System.out
					.println("sample [" + (promptIndex + 1) + "/" + prompts.length + "] " + fileName + " <- " + prompt);
		}
		Files.write(outputDirectory.resolve("prompts.json"),
				MiniSoraWanData.JSON.toJson(prompts).getBytes(StandardCharsets.UTF_8));
	}

    private static String sampleFileName(int index) {
        return String.format("minisora_cross_wan33_%02d.mp4", index + 1);
    }

    private static JsonObject validateInferenceCheckpoint(Path checkpoint, int maxContext) throws Exception {
		String name = checkpoint.getFileName().toString();
		Path state = checkpoint.resolveSibling("state.json");
		if ((!name.equals("ema.model") && !name.equals("online.model")) || !Files.exists(state))
			return null;
		if (!Files.isRegularFile(state))
			throw new IOException("Not a checkpoint state file: " + state);
		MiniSoraCrossEmaCheckpoint.State saved = new Gson().fromJson(
				new String(Files.readAllBytes(state), StandardCharsets.UTF_8), MiniSoraCrossEmaCheckpoint.State.class);
		if (saved == null || saved.version != 1 || saved.recipe == null || saved.modelBytes <= 0)
			throw new IOException("Invalid paired checkpoint state: " + state);
		JsonObject recipe = new Gson().fromJson(saved.recipe, JsonObject.class);
		if (recipe == null || !recipe.has("format") || !recipe.has("model")
				|| !MiniSoraCrossWanPretrainTest.FORMAT.equals(recipe.get("format").getAsString())
				|| !new Gson().toJsonTree(MiniSoraConfig.wanBase33(maxContext)).equals(recipe.get("model")))
			throw new IOException("Checkpoint is not from the Wan33 trainer.");
		String expectedHash = "ema.model".equals(name) ? saved.emaSha256 : saved.onlineSha256;
		if (expectedHash == null || Files.size(checkpoint) != saved.modelBytes
				|| !expectedHash.equals(MiniSoraCrossEmaCheckpoint.sha256(checkpoint)))
			throw new IOException("Checkpoint size/hash mismatch: " + checkpoint);
		return recipe;
	}

    static void verifyTextAssets(JsonObject recipe, Path tokenizer, Path t5) throws Exception {
        verifyTextAsset(recipe, "tokenizer_sha256", tokenizer);
        verifyTextAsset(recipe, "t5_sha256", t5);
    }

    private static void verifyTextAsset(JsonObject recipe, String key, Path asset) throws Exception {
        if (!recipe.has(key) || !recipe.get(key).isJsonPrimitive()
                || !recipe.get(key).getAsString().equals(MiniSoraCrossEmaCheckpoint.sha256(asset))) {
            throw new IOException("Text asset hash does not match the checkpoint: " + asset);
        }
    }

    public static void sampleEulerCfg(MiniSoraCross model, Tensor latent, Tensor time, Tensor context, Tensor mask,
			Tensor nullContext, Tensor nullMask, int steps, float cfg) {
		sampleEulerCfg(model, latent, time, context, mask, nullContext, nullMask, steps, cfg, 3.0f);
	}

    public static void sampleEulerCfg(MiniSoraCross model, Tensor latent, Tensor time, Tensor context, Tensor mask,
			Tensor nullContext, Tensor nullMask, int steps, float cfg, float shift) {
		if (steps <= 0 || !Float.isFinite(cfg) || cfg < 0 || !Float.isFinite(shift) || shift <= 0)
			throw new IllegalArgumentException("Invalid Euler config.");
		for (int step = 0; step < steps; step++) {
			float t = MiniSoraFlow.shiftTime(1 - step / (float) steps, shift);
			float next = MiniSoraFlow.shiftTime(1 - (step + 1) / (float) steps, shift);
			Arrays.fill(time.data, t);
			time.hostToDevice();
			Tensor velocity = model.forwardWithCfg(latent, time, context, mask, nullContext, nullMask, cfg);
			model.tensorOP.mulPlus(velocity, next - t, latent);
		}
	}

    private static void loadT5Prompt(SentencePieceTokenizer tokenizer, String text, int maxContext, Tensor label,
			Tensor t5Mask, Tensor mask) {
		int[] ids = text == null || text.trim().isEmpty() ? new int[] { tokenizer.eos() }
				: tokenizer.encodeInt(text, maxContext);
		for (int i = 0; i < maxContext; i++) {
			int id = i < ids.length ? ids[i] : tokenizer.pad();
			label.data[i] = id;
			t5Mask.data[i] = id == tokenizer.pad() ? -3.4028e38f : 0;
			mask.data[i] = id == tokenizer.pad() ? 0 : 1;
		}
		label.hostToDevice();
		t5Mask.hostToDevice();
		mask.hostToDevice();
	}

    private static void writeVideo(Wan2_2_VAE vae, Tensor packed, Tensor frames, Path output) throws Exception {
		if (!Arrays.equals(packed.shape(), new int[] { 1, 99, 256, 256 }))
			throw new IllegalStateException("Wan decoder must return 33 RGB frames.");
		if (Files.exists(output))
			throw new IOException("Refusing to overwrite preview: " + output);
		vae.tensorOP.permute(packed, frames, new int[] { 1, 3, 33, 256, 256 }, new int[] { 1, 33, 3, 256, 256 },
				new int[] { 0, 2, 1, 3, 4 });
		float[] pixels = frames.syncHost();
		for (float pixel : pixels)
			if (!Float.isFinite(pixel) || pixel < -1.0001f || pixel > 1.0001f)
				throw new IllegalStateException("Invalid decoded Wan RGB value: " + pixel);
		List<BufferedImage> images = new ArrayList<BufferedImage>();
		ImageUtils imageUtils = new ImageUtils();
		for (int frame = 0; frame < 33; frame++)
			images.add(imageUtils.convertRGBImage(ImageUtils.color2argb(frames.getByNumber(frame), 3, 256, 256)));
		new VideoWriter(output.toString(), 12, 256, 256).writeAll(images);
		System.out.println("WAN33_VIDEO_SAVED " + output);
	}

    public static void main(String[] args) throws Exception {
        JCuda.setExceptionsEnabled(true); JCudaDriver.setExceptionsEnabled(true);
        try {
            if (args.length == 0 || (args.length == 1 && "sample".equals(args[0]))) mini_sora_cross_wan_test();
            else if (args.length == 1 && "train".equals(args[0])) MiniSoraCrossWanPretrainTest.mini_sora_cross_wan_pretrain();
            else throw new IllegalArgumentException("MiniSoraCrossWanTest: sample|train");
        } finally { CUDAMemoryManager.freeAll(); }
    }
}
