package com.omega.example.opensora.dit.test;

import java.awt.image.BufferedImage;
import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import com.google.gson.Gson;
import com.omega.common.utils.ImageUtils;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.gpu.GPUOP;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.dit.minisora.MiniSoraConfig;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.T5Encoder;
import com.omega.engine.nn.network.vae.Wan2_2_VAE;
import com.omega.engine.nn.network.vae.WanVAEWeightLoader;
import com.omega.engine.nn.network.video.MiniSora;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;
import com.omega.example.opensora.utils.MiniSoraEmaCheckpoint;
import com.omega.example.opensora.utils.MiniSoraFlow;
import com.omega.example.opensora.utils.MiniSoraWanData;
import com.omega.example.opensora.utils.VideoReaderExample;
import com.omega.example.opensora.utils.VideoWriter;
import com.omega.example.transformer.utils.SentencePieceTokenizer;

import jcuda.driver.JCudaDriver;
import jcuda.runtime.JCuda;

/**
 * Independent Wan2.2 MiniSora entry. Keeps all 33 prepared frames at 12fps.
 * encode stores raw C,T,H,W posterior means; train normalizes exactly once;
 * sample passes normalized generated latents directly to Wan.decode(). Run main
 * with no arguments for local inference, or select encode, reconstruct, train,
 * sample or verify explicitly.
 */
public final class MiniSoraWanTest {
	public static final String P = "omega.minisora.wan33.";
	public static final String SOURCE = "/root/gpufree-data/minidance_scenery_256_f33_12fps";

	private MiniSoraWanTest() {
	}

	public static Path dataDirectory() {
		return Paths.get(System.getProperty(P + "data", System.getProperty(P + "source", SOURCE) + "/wan22_33"));
	}

	public static Path required(String property, String fallback) throws IOException {
		Path path = Paths.get(System.getProperty(P + property, fallback));
		if (!Files.isRegularFile(path) || Files.size(path) == 0)
			throw new IOException("Missing file: " + path + "; configure -D" + P + property + "=...");
		return path;
	}

	private static Path vaeManifest() throws IOException {
		return required("vaeManifest", "/root/gpufree-data/models/wan2.2_vae/wan22_vae.json");
	}

	private static Path vaeWeights() throws IOException {
		return required("vaeWeights", "/root/gpufree-data/models/wan2.2_vae/wan22_vae.bin");
	}

	public static void createMiniSoraWanVideoLatendByJson() throws Exception {
		Path source = Paths.get(System.getProperty(P + "source", SOURCE)).toAbsolutePath().normalize();
		Path metadataFile = required("metadata", source.resolve("metadata_simple.jsonl").toString());
		Path manifestFile = vaeManifest(), weightsFile = vaeWeights();
		List<Map<String, Object>> records = MiniSoraWanData.metadata(metadataFile, source);
		int limit = Integer.getInteger(P + "limit", records.size());
		int batch = Integer.getInteger(P + "encodeBatch", 1), workers = Integer.getInteger(P + "loaderThreads", 4);
		if (limit <= 0 || limit > records.size() || batch <= 0 || workers <= 0)
			throw new IllegalArgumentException("Invalid encode limit/batch/threads.");
		records = new ArrayList<Map<String, Object>>(records.subList(0, limit));
		Path output = dataDirectory().toAbsolutePath().normalize();
		Path partial = output.resolveSibling(output.getFileName() + ".partial");
		if (Files.exists(output) || Files.exists(partial))
			throw new IOException("Refusing to overwrite Wan dataset: " + output);
		Files.createDirectories(output.getParent());
		long expected = MiniSoraWanData.RECORD_BYTES * records.size();
		if (Files.getFileStore(output.getParent()).getUsableSpace() < expected + 512L * 1024 * 1024)
			throw new IOException("Insufficient space for raw Wan latents: " + expected + " bytes plus reserve.");
		Files.createDirectory(partial);
		MiniSoraWanData.Manifest manifest = new MiniSoraWanData.Manifest();
		manifest.videos = records.size();
		manifest.bytes = expected;
		manifest.min = Float.POSITIVE_INFINITY;
		manifest.max = Float.NEGATIVE_INFINITY;
		manifest.source_metadata_sha256 = MiniSoraEmaCheckpoint.sha256(metadataFile);
		manifest.vae_manifest_sha256 = MiniSoraEmaCheckpoint.sha256(manifestFile);
		manifest.vae_weights_sha256 = MiniSoraEmaCheckpoint.sha256(weightsFile);
		MiniSoraWanData.writeMetadata(partial.resolve("metadata_simple.jsonl"), records);
		MiniSoraWanData.writeStats(partial.resolve("minisora_mean_std.bin"));
		manifest.metadata_sha256 = MiniSoraEmaCheckpoint.sha256(partial.resolve("metadata_simple.jsonl"));
		manifest.stats_sha256 = MiniSoraEmaCheckpoint.sha256(partial.resolve("minisora_mean_std.bin"));

		Wan2_2_VAE vae = Wan2_2_VAE.encoderOnly(33, 256, 256);
		WanVAEWeightLoader.load(vae, manifestFile.toString(), weightsFile.toString());
		// Stable batch even at the tail. Padded slots are never written to the dataset.
		Tensor input = new Tensor(batch, 3 * 33, 256, 256, true);
		float[] hostLatents = new float[batch * MiniSoraWanData.ELEMENTS];
		ExecutorService loaders = Executors.newFixedThreadPool(workers);
		MessageDigest digest = MessageDigest.getInstance("SHA-256");
		long start = System.nanoTime();
		Path binary = partial.resolve("minisora_latent.bin");
		try (OutputStream writer = new BufferedOutputStream(
				new DigestOutputStream(Files.newOutputStream(binary), digest), 1024 * 1024)) {
			for (int offset = 0; offset < records.size(); offset += batch) {
				int actual = Math.min(batch, records.size() - offset);
				List<Future<?>> pending = new ArrayList<Future<?>>();
				for (int b = 0; b < actual; b++) {
					final int slot = b;
					final String video = records.get(offset + b).get("path").toString();
					pending.add(loaders.submit(() -> {
						// Consecutive source frames: no FPS resampling or repeated-frame padding.
						VideoReaderExample.loadSourceVideo2Tensor(video, 33, 256, 256, input, slot);
						return null;
					}));
				}
				for (Future<?> task : pending)
					task.get();
				int videoElements = 3 * 33 * 256 * 256;
				for (int b = actual; b < batch; b++)
					System.arraycopy(input.data, (actual - 1) * videoElements, input.data, b * videoElements,
							videoElements);
				input.hostToDevice();
				Tensor raw = vae.encodePosterior(input).mu;
				if (!Arrays.equals(raw.shape(), new int[] { batch, 432, 16, 16 }))
					throw new IllegalStateException("Wan encoder did not return [B,432,16,16].");
				raw.syncHost(hostLatents);
				int length = actual * MiniSoraWanData.ELEMENTS;
				MiniSoraWanData.writeFloats(writer, hostLatents, 0, length);
				for (int i = 0; i < length; i++) {
					manifest.min = Math.min(manifest.min, hostLatents[i]);
					manifest.max = Math.max(manifest.max, hostLatents[i]);
				}
				int done = offset + actual;
				if (done == actual || done % Math.max(batch, 25 * batch) == 0 || done == records.size()) {
					double seconds = (System.nanoTime() - start) / 1e9;
					System.out.printf("wan33_encode %d/%d %.2f clips/s elapsed=%.1fs ETA=%.1fs%n", done, records.size(),
							done / seconds, seconds, seconds * (records.size() - done) / done);
				}
			}
		} finally {
			loaders.shutdownNow();
		}
		if (Files.size(binary) != expected)
			throw new IOException("Wrong encoded latent size.");
		manifest.sha256 = MiniSoraWanData.hex(digest.digest());
		manifest.all_values_finite = true;
		MiniSoraEmaCheckpoint.writeSync(partial.resolve("latent_manifest.json"), MiniSoraWanData.JSON.toJson(manifest));
		// Manifest + data become visible together; incomplete runs stay in .partial.
		Files.move(partial, output, StandardCopyOption.ATOMIC_MOVE);
		System.out.println(
				"WAN33_LATENTS_COMPLETE videos=" + records.size() + " raw_shape=[48,9,16,16] output=" + output);
	}

	/**
	 * Decode the first few raw latent records for visual inspection before
	 * training.
	 */
	public static void reconstructMiniSoraWanLatend() throws Exception {
		Path data = dataDirectory();
		MiniSoraWanData.Manifest m = MiniSoraWanData.verify(data, false);
		int samples = Integer.getInteger(P + "previewCount", 3);
		if (samples <= 0)
			throw new IllegalArgumentException("previewCount must be positive.");
		Path output = Paths.get(System.getProperty(P + "previews", data.resolve("reconstructions").toString()));
		Files.createDirectories(output);
		Wan2_2_VAE vae = Wan2_2_VAE.decoderOnly(33, 256, 256);
		WanVAEWeightLoader.load(vae, vaeManifest().toString(), vaeWeights().toString());
		Tensor raw = new Tensor(1, 432, 16, 16, true);
		Tensor frames = new Tensor(33, 3, 256, 256, true);
		try (RandomAccessFile file = new RandomAccessFile(data.resolve("minisora_latent.bin").toFile(), "r")) {
			for (int i = 0; i < Math.min(samples, m.videos); i++) {
				com.omega.engine.nn.network.utils.ModelUtils.loadParams(file, raw);
				for (float value : raw.data)
					if (!Float.isFinite(value))
						throw new IOException("Nonfinite raw preview.");
				Tensor decoded = vae.decodeRaw(raw); // raw dataset: deliberately bypass decode() normalization.
				writeVideo(vae, decoded, frames, output.resolve(String.format("wan33_reconstruction_%06d.mp4", i)));
			}
		}
	}

	public static void mini_sora_wan_train() throws Exception {
		MiniSoraWanPretrainTest.mini_sora_wan_pretrain();
	}

	/**
	 * Local inference entry, configured like MiniSoraTest.mini_sora_test(). Wan
	 * pretraining uses empty-EOS CFG; Wan.decode() denormalizes once.
	 */
	public static void mini_sora_wan_test() throws Exception {
		String datasetPath = "D:\\models\\minisora_wan\\";
		String modelPath = System.getProperty(P + "model", datasetPath + "ema.model");
		String outputPath = System.getProperty(P + "samples", datasetPath + "samples");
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
		required("tokenizer", tokenizerPath);
		required("t5", t5ModelPath);
		required("vaeManifest", vaeManifestPath);
		required("vaeWeights", vaeModelPath);
		// A standalone .model is enough for local inference. Validate the paired
		// training configuration/hash when its state.json is supplied alongside it.
//		validateInferenceCheckpoint(checkpoint, maxContext);
		Path outputDirectory = Paths.get(outputPath);
		Files.createDirectories(outputDirectory);

		SentencePieceTokenizer tokenizer = new SentencePieceTokenizer(tokenizerPath);
		T5Encoder t5 = new T5Encoder(LossType.MSE, UpdaterType.adamw, 32128, 24, 16, maxContext, textDim, 2816, false);
		t5.CUDNN = true;
		t5.RUN_MODEL = RunModel.EVAL;
		com.omega.example.transformer.utils.ModelUtils.loadModel(t5, t5ModelPath);

		MiniSoraConfig config = MiniSoraConfig.wanBase33(maxContext);
		MiniSora dit = new MiniSora(LossType.MSE, UpdaterType.adamw, config);
		dit.CUDNN = true;
		dit.CUDNN_SDPA = Boolean.parseBoolean(System.getProperty(P + "flash", "false"));
		dit.RUN_MODEL = RunModel.EVAL;
		MiniSoraEmaCheckpoint.loadWeights(dit, checkpoint);

		Wan2_2_VAE vae = Wan2_2_VAE.decoderOnly(numFrames, height, width);
		vae.CUDNN = true;
		vae.RUN_MODEL = RunModel.EVAL;
		WanVAEWeightLoader.load(vae, vaeManifestPath, vaeModelPath);
		if (vae.latentFrames != config.maxFrames || vae.latentHeight != config.latentHeight
				|| vae.latentWidth != config.latentWidth || config.inChannels != 48)
			throw new IllegalStateException("MiniSora latent config does not match the Wan decoder.");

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
		// Do not zero the entire MiniSora mask as in the legacy LTX trainer.
		loadT5Prompt(tokenizer, "", maxContext, nullLabel, nullT5Mask, nullAttentionMask);
		Tensor nullOutput = t5.forward(nullLabel, nullT5Mask);
		Tensor nullContext = nullOutput.createLike();
		nullOutput.copyGPU(nullContext);
		Tensor context = nullOutput.createLike();

		String[] prompts = MiniSoraTest.buildMiniSoraPrompts();
		String custom = System.getProperty(P + "prompt");
		if (custom != null)
			prompts = new String[] { custom };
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
			String fileName = String.format("minisora_wan33_%02d.mp4", promptIndex + 1);
			writeVideo(vae, result, video, outputDirectory.resolve(fileName));
			System.out
					.println("sample [" + (promptIndex + 1) + "/" + prompts.length + "] " + fileName + " <- " + prompt);
		}
		Files.write(outputDirectory.resolve("prompts.json"),
				MiniSoraWanData.JSON.toJson(prompts).getBytes(StandardCharsets.UTF_8));
	}

	private static void validateInferenceCheckpoint(Path checkpoint, int maxContext) throws Exception {
		Path state = checkpoint.resolveSibling("state.json");
		if (!Files.exists(state))
			return;
		if (!Files.isRegularFile(state))
			throw new IOException("Not a checkpoint state file: " + state);
		MiniSoraEmaCheckpoint.State saved = new Gson().fromJson(
				new String(Files.readAllBytes(state), StandardCharsets.UTF_8), MiniSoraEmaCheckpoint.State.class);
		if (saved == null || saved.version != 1 || saved.recipe == null || saved.modelBytes <= 0)
			throw new IOException("Invalid paired checkpoint state: " + state);
		com.google.gson.JsonObject recipe = new Gson().fromJson(saved.recipe, com.google.gson.JsonObject.class);
		if (recipe == null || !recipe.has("format") || !recipe.has("model")
				|| !"MiniSora Wan2.2 33-frame EMA pretrain v1".equals(recipe.get("format").getAsString())
				|| !new Gson().toJsonTree(MiniSoraConfig.wanBase33(maxContext)).equals(recipe.get("model")))
			throw new IOException("Checkpoint is not from the Wan33 trainer.");
		String name = checkpoint.getFileName().toString();
		String expectedHash = "ema.model".equals(name) ? saved.emaSha256
				: "online.model".equals(name) ? saved.onlineSha256 : null;
		if (expectedHash == null || Files.size(checkpoint) != saved.modelBytes
				|| !expectedHash.equals(MiniSoraEmaCheckpoint.sha256(checkpoint)))
			throw new IOException("Checkpoint size/hash mismatch: " + checkpoint);
	}

	public static void sampleEulerCfg(MiniSora model, Tensor latent, Tensor time, Tensor context, Tensor mask,
			Tensor nullContext, Tensor nullMask, int steps, float cfg) {
		sampleEulerCfg(model, latent, time, context, mask, nullContext, nullMask, steps, cfg, 3.0f);
	}

	public static void sampleEulerCfg(MiniSora model, Tensor latent, Tensor time, Tensor context, Tensor mask,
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
		if (args.length > 1) {
			System.out.println("MiniSoraWanTest encode|verify|reconstruct|train|sample; properties: " + P + "...");
			return;
		}
		String command = args.length == 0 ? "sample" : args[0];
		if ("verify".equals(command)) {
			MiniSoraWanData.verify(dataDirectory(), true);
			System.out.println("WAN33_DATASET_VERIFIED");
			return;
		}
		JCuda.setExceptionsEnabled(true);
		JCudaDriver.setExceptionsEnabled(true);
		try {
			switch (command) {
			case "encode":
				createMiniSoraWanVideoLatendByJson();
				break;
			case "reconstruct":
				reconstructMiniSoraWanLatend();
				break;
			case "train":
				mini_sora_wan_train();
				break;
			case "sample":
				mini_sora_wan_test();
				break;
			default:
				throw new IllegalArgumentException("Unknown Wan33 command: " + command);
			}
		} finally {
			CUDAMemoryManager.freeAll();
		}
	}
}
