package com.omega.example.opensora.utils;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import com.omega.engine.nn.layer.dit.minisora.MiniSoraConfig;
import com.omega.engine.nn.network.vae.Wan2_2_VAE;

/** CPU-only tests: temporal layout and protection against mixing LTX/Wan datasets. */
public final class MiniSoraWanDataTest {
    interface Checked { void run() throws Exception; }
    private static void reject(Checked action) throws Exception {
        try { action.run(); } catch (IOException expected) { return; }
        throw new AssertionError("Invalid dataset was accepted");
    }
    private static void check(boolean value) { if (!value) throw new AssertionError(); }
    public static void main(String[] args) throws Exception {
        MiniSoraConfig c = MiniSoraConfig.wanBase33(128);
        check(c.inChannels == 48 && c.maxFrames == 9 && c.latentHeight == 16 && c.latentWidth == 16);
        check(c.maxFrames * (c.latentHeight / c.patchSize) * (c.latentWidth / c.patchSize) == 576);
        check((MiniSoraWanData.FRAMES - 1) / 4 + 1 == c.maxFrames && MiniSoraWanData.FPS == 12);
        check(MiniSoraConfig.ltxBase49(128).maxFrames == 7 && MiniSoraConfig.ltxBase49(128).inChannels == 128);
        check(MiniSoraWanData.RECORD_BYTES == 442368);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        MiniSoraWanData.writeFloats(out, new float[] {99, 1.25f, -2.5f, 999}, 1, 2);
        check(Arrays.equals(out.toByteArray(), ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
                .putFloat(1.25f).putFloat(-2.5f).array()));
        reject(() -> MiniSoraWanData.writeFloats(out, new float[] {Float.NaN}, 0, 1));
        Path root = Files.createTempDirectory("wan33-data-test-");
        try {
            Path video = root.resolve("source.mp4"), source = root.resolve("source.jsonl");
            Files.write(video, new byte[] {1}); // Metadata validation needs a file, not GPU/video decoding.
            String row = "{\"id\":\"clip1\",\"path\":\"source.mp4\",\"en\":\"A flowing river\"}\n";
            Files.write(source, row.getBytes(StandardCharsets.UTF_8));
            List<Map<String, Object>> records = MiniSoraWanData.metadata(source, root);
            check(records.size() == 1 && records.get(0).get("path").equals(video.toAbsolutePath().toString()));
            Files.write(source, (row + row).getBytes(StandardCharsets.UTF_8));
            reject(() -> MiniSoraWanData.metadata(source, root));
            Path metadata = root.resolve("metadata_simple.jsonl"), stats = root.resolve("minisora_mean_std.bin");
            MiniSoraWanData.writeMetadata(metadata, records);
            MiniSoraWanData.writeStats(stats); check(Files.size(stats) == 384);
            MiniSoraWanData.validateStats(stats);
            float[] mean = Wan2_2_VAE.latentMeanValues(); mean[0] = 999;
            check(Wan2_2_VAE.latentMeanValues()[0] != 999);
            byte[] bytes = Files.readAllBytes(stats); bytes[0] ^= 1; Files.write(stats, bytes);
            reject(() -> MiniSoraWanData.validateStats(stats)); MiniSoraWanData.writeStats(stats);
            Path raw = root.resolve("minisora_latent.bin"), manifest = root.resolve("latent_manifest.json");
            Files.write(raw, new byte[(int) MiniSoraWanData.RECORD_BYTES]);
            MiniSoraWanData.Manifest m = new MiniSoraWanData.Manifest();
            m.videos = 1; m.bytes = Files.size(raw); m.all_values_finite = true;
            m.sha256 = MiniSoraEmaCheckpoint.sha256(raw);
            m.metadata_sha256 = MiniSoraEmaCheckpoint.sha256(metadata);
            m.stats_sha256 = MiniSoraEmaCheckpoint.sha256(stats);
            Files.write(manifest, MiniSoraWanData.JSON.toJson(m).getBytes(StandardCharsets.UTF_8));
            MiniSoraWanData.verify(root, true);
            m.frames = 49; m.fps = 24;
            Files.write(manifest, MiniSoraWanData.JSON.toJson(m).getBytes(StandardCharsets.UTF_8));
            reject(() -> MiniSoraWanData.verify(root, true));
            m.frames = 33; m.fps = 12; m.raw_latents = false;
            Files.write(manifest, MiniSoraWanData.JSON.toJson(m).getBytes(StandardCharsets.UTF_8));
            reject(() -> MiniSoraWanData.verify(root, true));
            m.raw_latents = true;
            Files.write(manifest, MiniSoraWanData.JSON.toJson(m).getBytes(StandardCharsets.UTF_8));
            Files.write(raw, new byte[(int) m.bytes - 4]);
            reject(() -> MiniSoraWanData.verify(root, true));
            System.out.println("WAN33_DATA_PASS raw=[48,9,16,16] video_tokens=576 record_bytes=442368 stats_bytes=384");
        } finally {
            try (java.util.stream.Stream<Path> paths = Files.walk(root)) {
                for (Path path : (Iterable<Path>) paths.sorted(Comparator.reverseOrder())::iterator) Files.delete(path);
            }
        }
    }
}
