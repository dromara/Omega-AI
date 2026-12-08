package com.omega.example.opensora.utils;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.omega.engine.nn.network.vae.Wan2_2_VAE;

/** CPU-side format contract. Files contain raw posterior mean, never normalized
 * encode()/encodeFrames() output. C,T,H,W are packed in this order, not T,C,H,W. */
public final class MiniSoraWanData {
    public static final int FRAMES = 33, FPS = 12, SIZE = 256;
    public static final int CHANNELS = 48, LATENT_FRAMES = 9, LATENT_SIZE = 16;
    public static final int ELEMENTS = CHANNELS * LATENT_FRAMES * LATENT_SIZE * LATENT_SIZE;
    public static final long RECORD_BYTES = (long) ELEMENTS * Float.BYTES;
    public static final String FORMAT = "wan22_raw_mu_f32_le_cthw_v1";
    public static final Gson JSON = new GsonBuilder().setPrettyPrinting().create();
    private MiniSoraWanData() { }

    public static final class Manifest {
        public int version = 1;
        public String format = FORMAT;
        public String vae = "Wan2.2-48ch";
        public int frames = FRAMES, fps = FPS, height = SIZE, width = SIZE;
        public int[] shape = {CHANNELS, LATENT_FRAMES, LATENT_SIZE, LATENT_SIZE};
        public int videos;
        public long bytes;
        public boolean raw_latents = true, all_values_finite;
        public String sha256, metadata_sha256, stats_sha256;
        public String source_metadata_sha256, vae_manifest_sha256, vae_weights_sha256;
        public String origin, provenance_sha256;
        public float min, max;
    }

    /** Preserve metadata order and resolve paths before moving metadata to a new directory. */
    public static List<Map<String, Object>> metadata(Path path, Path videoRoot) throws IOException {
        List<Map<String, Object>> result = new ArrayList<Map<String, Object>>();
        Set<String> ids = new HashSet<String>();
        Gson parser = new Gson();
        try (BufferedReader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            String line; int row = 0;
            while ((line = reader.readLine()) != null) {
                row++;
                if (row == 1 && line.startsWith("\uFEFF")) line = line.substring(1);
                if (line.trim().isEmpty()) continue;
                Map<?, ?> record;
                try { record = parser.fromJson(line, Map.class); }
                catch (RuntimeException e) { throw new IOException("Expected one JSON object per line at " + row, e); }
                if (record == null || record.get("id") == null || record.get("path") == null
                        || record.get("en") == null || record.get("en").toString().trim().isEmpty())
                    throw new IOException("Missing id/path/en at metadata line " + row);
                String id = record.get("id").toString(), relative = record.get("path").toString();
                if (!ids.add(id) || relative.trim().isEmpty()) throw new IOException("Duplicate id/empty path at " + row);
                Path video = videoRoot.resolve(relative).normalize().toAbsolutePath();
                if (!Files.isRegularFile(video) || Files.size(video) == 0)
                    throw new IOException("Missing prepared video: " + video);
                Map<String, Object> normalized = new LinkedHashMap<String, Object>();
                normalized.put("id", record.get("id")); normalized.put("path", video.toString());
                normalized.put("en", record.get("en").toString()); result.add(normalized);
            }
        }
        if (result.isEmpty()) throw new IOException("Empty metadata: " + path);
        return result;
    }

    public static void writeMetadata(Path file, List<Map<String, Object>> records) throws IOException {
        Gson compact = new Gson();
        try (java.io.BufferedWriter writer = Files.newBufferedWriter(file, StandardCharsets.UTF_8)) {
            for (Map<String, Object> record : records) { writer.write(compact.toJson(record)); writer.newLine(); }
        }
    }

    public static void writeStats(Path path) throws IOException {
        ByteBuffer buffer = ByteBuffer.allocate(2 * CHANNELS * Float.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (float value : Wan2_2_VAE.latentMeanValues()) buffer.putFloat(value);
        for (float value : Wan2_2_VAE.latentStdValues()) buffer.putFloat(value);
        Files.write(path, buffer.array());
    }

    public static void validateStats(Path path) throws IOException {
        byte[] bytes = Files.readAllBytes(path);
        if (bytes.length != 2 * CHANNELS * Float.BYTES) throw new IOException("Expected 384-byte Wan statistics.");
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        for (float[] values : new float[][] {Wan2_2_VAE.latentMeanValues(), Wan2_2_VAE.latentStdValues()}) {
            for (float expected : values) if (Float.floatToIntBits(buffer.getFloat()) != Float.floatToIntBits(expected))
                throw new IOException("Statistics are not the official Wan2.2 values.");
        }
    }

    public static Manifest verify(Path directory, boolean hashLatents) throws Exception {
        Manifest m = JSON.fromJson(new String(Files.readAllBytes(directory.resolve("latent_manifest.json")),
                StandardCharsets.UTF_8), Manifest.class);
        if (m == null || m.version != 1 || !FORMAT.equals(m.format) || !"Wan2.2-48ch".equals(m.vae)
                || m.frames != FRAMES || m.fps != FPS || m.height != SIZE || m.width != SIZE
                || !Arrays.equals(m.shape, new int[] {48, 9, 16, 16}) || !m.raw_latents
                || !m.all_values_finite || m.videos <= 0 || m.bytes != RECORD_BYTES * m.videos)
            throw new IOException("Not a complete raw Wan2.2 33-frame latent dataset.");
        Path latents = directory.resolve("minisora_latent.bin");
        if (Files.size(latents) != m.bytes) throw new IOException("Truncated/trailing latent records.");
        Path metadata = directory.resolve("metadata_simple.jsonl"), stats = directory.resolve("minisora_mean_std.bin");
        if (!MiniSoraEmaCheckpoint.sha256(metadata).equals(m.metadata_sha256)
                || !MiniSoraEmaCheckpoint.sha256(stats).equals(m.stats_sha256))
            throw new IOException("Wan metadata/statistics hash mismatch.");
        long count;
        try (java.util.stream.Stream<String> lines = Files.lines(metadata, StandardCharsets.UTF_8)) {
            count = lines.filter(line -> !line.trim().isEmpty()).count();
        }
        if (count != m.videos) throw new IOException("Metadata/latent count mismatch.");
        validateStats(stats);
        if (m.origin != null && (m.provenance_sha256 == null || !MiniSoraEmaCheckpoint.sha256(
                directory.resolve("official_import_provenance.json")).equals(m.provenance_sha256)))
            throw new IOException("Official latent import provenance hash mismatch.");
        if (hashLatents && !MiniSoraEmaCheckpoint.sha256(latents).equals(m.sha256))
            throw new IOException("Wan latent hash mismatch.");
        return m;
    }

    /** Raw little-endian float writer; offset/count allow a padded final batch to be excluded. */
    public static void writeFloats(OutputStream output, float[] values, int offset, int count) throws IOException {
        if (offset < 0 || count < 0 || offset > values.length - count) throw new IllegalArgumentException("Float slice.");
        ByteBuffer buffer = ByteBuffer.allocate(65536).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = offset; i < offset + count; i++) {
            if (!Float.isFinite(values[i])) throw new IOException("Nonfinite raw latent at " + i);
            if (buffer.remaining() < 4) { output.write(buffer.array(), 0, buffer.position()); buffer.clear(); }
            buffer.putFloat(values[i]);
        }
        if (buffer.position() > 0) output.write(buffer.array(), 0, buffer.position());
    }

    public static String hex(byte[] bytes) {
        StringBuilder result = new StringBuilder();
        for (byte value : bytes) result.append(String.format("%02x", value & 255));
        return result.toString();
    }
}
