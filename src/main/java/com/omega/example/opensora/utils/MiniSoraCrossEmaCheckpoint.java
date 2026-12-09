package com.omega.example.opensora.utils;

import java.io.IOException;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.normalization.NormalizationLayer;
import com.omega.engine.nn.network.video.MiniSoraCross;
import com.omega.engine.updater.AdamW;
import jcuda.driver.JCudaDriver;

/** Atomic paired checkpoints with AdamW moments and a final commit manifest.
 * Resume restores data position and step-derived RNG streams; CUDA kernels may
 * still be nondeterministic. Cross .model files include an architecture/config
 * header and must be loaded with MiniSoraCross, not the original joint model. */
public final class MiniSoraCrossEmaCheckpoint {
    private static final Gson JSON = new GsonBuilder().setPrettyPrinting().create();
    private static final int MAGIC = 0x4d534332;
    public static final class State {
        public int version = 1;
        public int step, emaUpdates, trainTime;
        public String recipe;
        public String onlineSha256, emaSha256, adamSha256;
        public long modelBytes;
        public boolean optimizerStateSaved = true;
    }
    private MiniSoraCrossEmaCheckpoint() { }

    public static Path save(Path output, MiniSoraCross online, MiniSoraCrossEMA ema,
            int step, String recipe, int keep) throws Exception {
        if (step != ema.getUpdates() || step != online.train_time || keep < 2)
            throw new IllegalStateException("Checkpoint counters or retention invalid.");
        JCudaDriver.cuCtxSynchronize();
        String name = String.format("step_%06d", step);
        Path partial = output.resolve(name + ".partial"), dest = output.resolve(name);
        Files.createDirectory(partial);
        State state = new State();
        state.step = step; state.emaUpdates = ema.getUpdates(); state.trainTime = online.train_time;
        state.recipe = recipe; state.modelBytes = MiniSoraCross.CHECKPOINT_HEADER_BYTES + ema.parameterCount() * 4;
        saveWeights(online, partial.resolve("online.model"), state.modelBytes);
        saveWeights(ema.model, partial.resolve("ema.model"), state.modelBytes);
        saveAdam(online, partial.resolve("adam.bin"));
        state.onlineSha256 = sha256(partial.resolve("online.model"));
        state.emaSha256 = sha256(partial.resolve("ema.model"));
        state.adamSha256 = sha256(partial.resolve("adam.bin"));
        writeSync(partial.resolve("state.json"), JSON.toJson(state));
        Files.move(partial, dest, StandardCopyOption.ATOMIC_MOVE);
        Path latest = output.resolve("latest.json.partial");
        writeSync(latest, "{\"checkpoint\":\"" + name + "\",\"step\":" + step + "}\n");
        Files.move(latest, output.resolve("latest.json"), StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING);
        prune(output, keep);
        return dest;
    }

    public static State verify(Path checkpoint, String recipe) throws Exception {
        State state = JSON.fromJson(new String(Files.readAllBytes(checkpoint.resolve("state.json")),
                StandardCharsets.UTF_8), State.class);
        if (state.version != 1 || state.step <= 0 || state.step != state.emaUpdates
                || state.step != state.trainTime || !state.optimizerStateSaved || !recipe.equals(state.recipe))
            throw new IOException("Checkpoint recipe/counters incompatible with requested run.");
        verifyFile(checkpoint.resolve("online.model"), state.modelBytes, state.onlineSha256);
        verifyFile(checkpoint.resolve("ema.model"), state.modelBytes, state.emaSha256);
        verifyFile(checkpoint.resolve("adam.bin"), -1, state.adamSha256);
        return state;
    }

    /** SFT initializes from EMA weights with fresh optimizer state. */
    public static State verifyEmaForInitialization(Path file) throws Exception {
        Path stateFile = file.resolveSibling("state.json");
        State state = JSON.fromJson(new String(Files.readAllBytes(stateFile),
                StandardCharsets.UTF_8), State.class);
        if (state == null || state.version != 1 || state.step <= 0 || state.step != state.emaUpdates
                || state.recipe == null || state.modelBytes <= MiniSoraCross.CHECKPOINT_HEADER_BYTES
                || state.emaSha256 == null) {
            throw new IOException("Invalid pretrained EMA checkpoint state: " + stateFile);
        }
        verifyFile(file, state.modelBytes, state.emaSha256);
        return state;
    }

    private static void verifyFile(Path file, long length, String sha) throws Exception {
        if ((length >= 0 && Files.size(file) != length) || !sha256(file).equals(sha))
            throw new IOException("Checkpoint size/hash mismatch: " + file);
    }

    public static void loadWeights(MiniSoraCross model, Path file) throws IOException {
        try (RandomAccessFile input = new RandomAccessFile(file.toFile(), "r")) {
            model.loadModel(input);
            if (input.getFilePointer() != input.length()) throw new IOException("Checkpoint has trailing bytes: " + file);
        }
    }

    private static void saveWeights(MiniSoraCross model, Path file, long bytes) throws IOException {
        try (RandomAccessFile out = new RandomAccessFile(file.toFile(), "rw")) {
            model.saveModel(out);
            if (out.getFilePointer() != bytes || out.length() != bytes)
                throw new IOException("Parameter coverage/serialization size differs: " + file);
            out.getFD().sync();
        }
    }

    private static List<Layer> adamLayers(MiniSoraCross model) {
        List<Layer> result = new ArrayList<Layer>();
        for (Layer layer : model.paramLayers) {
            if (layer.freeze) continue;
            if (layer instanceof NormalizationLayer && !((NormalizationLayer) layer).hasParams) continue;
            if (!(layer.updater instanceof AdamW)) throw new IllegalStateException("Unsupported optimizer: " + layer);
            result.add(layer);
        }
        return result;
    }

    private static void saveAdam(MiniSoraCross model, Path file) throws IOException {
        List<Layer> layers = adamLayers(model);
        try (RandomAccessFile out = new RandomAccessFile(file.toFile(), "rw")) {
            out.writeInt(MAGIC); out.writeInt(model.train_time); out.writeInt(layers.size());
            for (Layer layer : layers) {
                out.writeUTF(layer.getClass().getName());
                ((AdamW) layer.updater).saveState(out);
            }
            out.getFD().sync();
        }
    }

    public static void restoreOptimizer(MiniSoraCross model, Path checkpoint, State state) throws IOException {
        List<Layer> layers = adamLayers(model);
        try (RandomAccessFile in = new RandomAccessFile(checkpoint.resolve("adam.bin").toFile(), "r")) {
            if (in.readInt() != MAGIC || in.readInt() != state.trainTime || in.readInt() != layers.size())
                throw new IOException("AdamW checkpoint header mismatch.");
            for (Layer layer : layers) {
                if (!in.readUTF().equals(layer.getClass().getName())) throw new IOException("AdamW layer mismatch.");
                ((AdamW) layer.updater).loadState(layer, in);
            }
            if (in.getFilePointer() != in.length()) throw new IOException("Trailing AdamW checkpoint bytes.");
        }
        model.train_time = state.trainTime;
    }

    public static String sha256(Path file) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream input = Files.newInputStream(file)) {
            byte[] buffer = new byte[1024 * 1024]; int n;
            while ((n = input.read(buffer)) != -1) digest.update(buffer, 0, n);
        }
        StringBuilder hex = new StringBuilder();
        for (byte b : digest.digest()) hex.append(String.format("%02x", b & 255));
        return hex.toString();
    }

    public static void writeSync(Path path, String text) throws IOException {
        try (RandomAccessFile out = new RandomAccessFile(path.toFile(), "rw")) {
            out.setLength(0); out.write(text.getBytes(StandardCharsets.UTF_8)); out.getFD().sync();
        }
    }

    /** Deletes only complete checkpoint directories produced by this new run. */
    private static void prune(Path output, int keep) throws IOException {
        List<Path> checkpoints;
        try (Stream<Path> entries = Files.list(output)) {
            checkpoints = entries.filter(p -> p.getFileName().toString().matches("step_[0-9]{6,}"))
                    .filter(p -> Files.isRegularFile(p.resolve("state.json")))
                    .sorted(Comparator.comparing(p -> p.getFileName().toString())).collect(Collectors.toList());
        }
        Path root = output.toRealPath();
        for (int i = 0; i < checkpoints.size() - keep; i++) {
            Path directory = checkpoints.get(i).toRealPath();
            if (!directory.getParent().equals(root) || Files.isSymbolicLink(checkpoints.get(i)))
                throw new IOException("Invalid checkpoint retention path.");
            // No recursive deletion: only this format's four known files.
            for (String name : new String[] {"online.model", "ema.model", "adam.bin", "state.json"})
                Files.delete(directory.resolve(name));
            Files.delete(directory);
        }
    }
}
