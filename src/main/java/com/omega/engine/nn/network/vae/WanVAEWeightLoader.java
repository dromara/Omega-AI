package com.omega.engine.nn.network.vae;

import java.io.FileReader;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

import com.google.gson.Gson;
import com.omega.engine.tensor.Tensor;

import jcuda.Pointer;
import jcuda.runtime.JCuda;
import jcuda.runtime.cudaMemcpyKind;

/** Loads the flat FP32 format produced by tools/wan22_export_vae.py. */
public final class WanVAEWeightLoader {

    private static final int COPY_CHUNK_FLOATS = 4 * 1024 * 1024;

    private WanVAEWeightLoader() { }

    public static void load(Wan2_2_VAE vae, String manifestPath, String binaryPath)
            throws IOException {
        Manifest manifest;
        try (FileReader reader = new FileReader(manifestPath)) {
            manifest = new Gson().fromJson(reader, Manifest.class);
        }
        if (manifest == null || manifest.version != 1 || manifest.weights == null) {
            throw new IOException("Unsupported or invalid Wan VAE manifest.");
        }
        if (!"float32".equals(manifest.dtype)) {
            throw new IOException("Only float32 Wan VAE exports are supported.");
        }
        Map<String, Tensor> state = vae.stateDict();
        Set<String> loaded = new HashSet<>();
        Path path = Paths.get(binaryPath);
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            for (WeightEntry entry : manifest.weights) {
                Tensor target = state.get(entry.name);
                if (target == null) continue;
                long elements = 1L;
                for (int dim : entry.shape) elements *= dim;
                if (elements != target.dataLength || entry.length != elements) {
                    throw new IOException("Weight shape mismatch for " + entry.name
                            + ": manifest elements=" + elements + ", target="
                            + target.dataLength);
                }
                long bytes = elements * Float.BYTES;
                MappedByteBuffer mapped = channel.map(FileChannel.MapMode.READ_ONLY,
                        entry.offset, bytes);
                ByteBuffer littleEndian = mapped.order(ByteOrder.LITTLE_ENDIAN);
                copyToDevice(littleEndian.asFloatBuffer(), target);
                target.data = null;
                loaded.add(entry.name);
            }
        }
        Set<String> missing = new HashSet<>(state.keySet());
        missing.removeAll(loaded);
        if (!missing.isEmpty()) {
            throw new IOException("Wan VAE checkpoint is missing " + missing.size()
                    + " required tensors. First missing key: " + missing.iterator().next());
        }
    }

    private static void copyToDevice(FloatBuffer source, Tensor target) {
        int chunkSize = Math.min(COPY_CHUNK_FLOATS, target.dataLength);
        float[] staging = new float[chunkSize];
        int copied = 0;
        while (copied < target.dataLength) {
            int count = Math.min(chunkSize, target.dataLength - copied);
            source.get(staging, 0, count);
            JCuda.cudaMemcpy(target.getGpuData().withByteOffset((long)copied * Float.BYTES),
                    Pointer.to(staging), (long)count * Float.BYTES,
                    cudaMemcpyKind.cudaMemcpyHostToDevice);
            copied += count;
        }
    }

    private static class Manifest {
        int version;
        String dtype;
        WeightEntry[] weights;
    }

    private static class WeightEntry {
        String name;
        int[] shape;
        long offset;
        long length;
    }
}
