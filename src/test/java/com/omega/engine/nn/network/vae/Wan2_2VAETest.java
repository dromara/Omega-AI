package com.omega.engine.nn.network.vae;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Random;

import javax.imageio.ImageIO;

import com.omega.engine.gpu.CUDAManager;
import com.omega.engine.nn.layer.wanvae.kernel.WanVAEKernel;
import com.omega.engine.tensor.Tensor;

/** Standalone CUDA and checkpoint tests for the inference-only Wan2.2 VAE. */
public class Wan2_2VAETest {

    private static final float EPSILON = 1.0e-6f;
    private static final int FRAMES = 33;
    private static final int LATENT_FRAMES = 9;
    private static final int HEIGHT = 256;
    private static final int WIDTH = 256;
    private static final int LATENT_HEIGHT = HEIGHT / 16;
    private static final int LATENT_WIDTH = WIDTH / 16;

    public static void main(String[] args) throws Exception {
        testCudaPrimitives();

        if (args.length == 0 || "kernels".equalsIgnoreCase(args[0])) {
            System.out.println("Wan2.2 VAE CUDA primitive tests passed.");
            printUsage();
            return;
        }
        if (args.length < 3) {
            printUsage();
            throw new IllegalArgumentException("Manifest and binary weight paths are required.");
        }

        String mode = args[0];
        String manifest = args[1];
        String weights = args[2];
        Path outputDirectory = Paths.get(args.length > 3
                ? args[3] : "target/wan22-vae-test");
        if ("decode".equalsIgnoreCase(mode)) {
            testDecoder(manifest, weights, outputDirectory);
        } else if ("roundtrip".equalsIgnoreCase(mode)) {
            testRoundTrip(manifest, weights, outputDirectory);
        } else {
            printUsage();
            throw new IllegalArgumentException("Unknown test mode: " + mode);
        }
    }

    private static void testCudaPrimitives() {
        WanVAEKernel kernel = new WanVAEKernel(new CUDAManager(0));
        testPatchify(kernel);
        testFrameLayout(kernel);
        testTemporalResampling(kernel);
        testShortcutResampling(kernel);
        testLatentAffine(kernel);
    }

    private static void testPatchify(WanVAEKernel kernel) {
        int channels = 3;
        int frames = 3;
        int height = 4;
        int width = 6;
        float[] values = sequence(channels * frames * height * width, 0.25f);
        Tensor input = new Tensor(1, channels * frames, height, width, values, true);
        Tensor patchified = new Tensor(1, channels * 4 * frames, height / 2,
                width / 2, true);
        Tensor restored = new Tensor(1, channels * frames, height, width, true);

        kernel.patchify2x2(input, patchified, channels, frames, height, width);
        kernel.unpatchify2x2(patchified, restored, channels, frames, height / 2,
                width / 2);
        restored.syncHost();
        assertArrayClose("patchify round trip", restored.data, values, EPSILON);
    }

    private static void testFrameLayout(WanVAEKernel kernel) {
        int batch = 2;
        int channels = 3;
        int frames = 3;
        int height = 2;
        int width = 2;
        float[] values = sequence(batch * channels * frames * height * width, 1.0f);
        Tensor packed = new Tensor(batch, channels * frames, height, width, values, true);
        Tensor frameMajor = new Tensor(batch * frames, channels, height, width, true);
        Tensor restored = new Tensor(batch, channels * frames, height, width, true);

        kernel.ncthwToBtchw(packed, frameMajor, channels, frames, height, width);
        kernel.btchwToNcthw(frameMajor, restored, batch, channels, frames, height, width);
        restored.syncHost();
        assertArrayClose("NCTHW layout round trip", restored.data, values, EPSILON);
    }

    private static void testTemporalResampling(WanVAEKernel kernel) {
        Tensor input = new Tensor(1, 3, 1, 1,
                new float[] {10.0f, 20.0f, 30.0f}, true);
        Tensor zeroFirst = new Tensor(1, 3, 1, 1, true);
        kernel.zeroFirstFrame(input, zeroFirst, 1, 3, 1, 1);
        zeroFirst.syncHost();
        assertArrayClose("zero first frame", zeroFirst.data,
                new float[] {0.0f, 20.0f, 30.0f}, EPSILON);

        Tensor upConv = new Tensor(1, 6, 1, 1,
                new float[] {999.0f, 100.0f, 110.0f, 999.0f, 200.0f, 210.0f},
                true);
        Tensor upsampled = new Tensor(1, 5, 1, 1, true);
        kernel.timeUpsampleSpecial(input, upConv, upsampled, 1, 3, 1, 1);
        upsampled.syncHost();
        assertArrayClose("time upsample", upsampled.data,
                new float[] {10.0f, 100.0f, 200.0f, 110.0f, 210.0f}, EPSILON);

        Tensor downInput = new Tensor(1, 5, 1, 1,
                new float[] {10.0f, 20.0f, 30.0f, 40.0f, 50.0f}, true);
        Tensor downConv = new Tensor(1, 2, 1, 1,
                new float[] {100.0f, 200.0f}, true);
        Tensor downsampled = new Tensor(1, 3, 1, 1, true);
        kernel.timeDownsampleSpecial(downInput, downConv, downsampled, 1, 5, 1, 1);
        downsampled.syncHost();
        assertArrayClose("time downsample", downsampled.data,
                new float[] {10.0f, 100.0f, 200.0f}, EPSILON);
    }

    private static void testShortcutResampling(WanVAEKernel kernel) {
        Tensor downInput = new Tensor(1, 3, 1, 1,
                new float[] {1.0f, 2.0f, 3.0f}, true);
        Tensor downOutput = new Tensor(1, 2, 1, 1, true);
        kernel.avgDown3d(downInput, downOutput, 1, 1, 3, 1, 1, 2, 1);
        downOutput.syncHost();
        assertArrayClose("average shortcut", downOutput.data,
                new float[] {0.5f, 2.5f}, EPSILON);

        Tensor upInput = new Tensor(1, 2, 1, 1,
                new float[] {5.0f, 7.0f}, true);
        Tensor upOutput = new Tensor(1, 3, 1, 1, true);
        kernel.dupUp3d(upInput, upOutput, 1, 1, 2, 1, 1, 2, 1);
        upOutput.syncHost();
        assertArrayClose("duplicate shortcut", upOutput.data,
                new float[] {5.0f, 7.0f, 7.0f}, EPSILON);
    }

    private static void testLatentAffine(WanVAEKernel kernel) {
        int channels = 2;
        int frames = 2;
        Tensor input = new Tensor(1, channels * frames, 1, 1,
                new float[] {1.0f, 3.0f, 12.0f, 16.0f}, true);
        Tensor mean = new Tensor(1, 1, 1, channels,
                new float[] {1.0f, 10.0f}, true);
        Tensor std = new Tensor(1, 1, 1, channels,
                new float[] {2.0f, 4.0f}, true);
        Tensor normalized = new Tensor(1, channels * frames, 1, 1, true);
        Tensor restored = new Tensor(1, channels * frames, 1, 1, true);

        kernel.normalize(input, mean, std, normalized, channels, frames, 1, 1);
        kernel.denormalize(normalized, mean, std, restored, channels, frames, 1, 1);
        normalized.syncHost();
        restored.syncHost();
        assertArrayClose("latent normalization", normalized.data,
                new float[] {0.0f, 1.0f, 0.5f, 1.5f}, EPSILON);
        assertArrayClose("latent affine round trip", restored.data, input.data, EPSILON);
    }

    private static void testDecoder(String manifest, String weights, Path outputDirectory)
            throws IOException {
        Wan2_2_VAE vae = Wan2_2_VAE.decoderOnly(FRAMES, HEIGHT, WIDTH);
        assertEquals("decoder state tensor count", vae.stateDict().size(), 110);
        WanVAEWeightLoader.load(vae, manifest, weights);

        float[] latentData = gaussian(LATENT_FRAMES * 48 * LATENT_HEIGHT * LATENT_WIDTH,
                20261030L);
        Tensor latentFrames = new Tensor(LATENT_FRAMES, 48, LATENT_HEIGHT,
                LATENT_WIDTH, latentData, true);
        long start = System.nanoTime();
        Tensor videoFrames = vae.decodeFrames(latentFrames);
        videoFrames.syncHost();
        double milliseconds = (System.nanoTime() - start) / 1.0e6;

        assertShape("decoded video", videoFrames, FRAMES, 3, HEIGHT, WIDTH);
        Stats stats = assertFiniteAndRange("decoded video", videoFrames.data,
                -1.00001f, 1.00001f);
        if (stats.standardDeviation < 1.0e-4) {
            throw new AssertionError("Decoded video is effectively constant: std="
                    + stats.standardDeviation);
        }
        saveSelectedFrames(videoFrames, outputDirectory, "decode");
        System.out.printf("Decoder test passed: %.2f ms, mean=%.6f, std=%.6f%n",
                milliseconds, stats.mean, stats.standardDeviation);
    }

    private static void testRoundTrip(String manifest, String weights,
            Path outputDirectory) throws IOException {
        Wan2_2_VAE vae = new Wan2_2_VAE(FRAMES, HEIGHT, WIDTH);
        assertEquals("full state tensor count", vae.stateDict().size(), 196);
        WanVAEWeightLoader.load(vae, manifest, weights);

        float[] sourceData = createVideoPattern(FRAMES, HEIGHT, WIDTH);
        Tensor source = new Tensor(FRAMES, 3, HEIGHT, WIDTH, sourceData, true);
        long start = System.nanoTime();
        Tensor latent = vae.encodeFrames(source);
        assertShape("encoded latent", latent, LATENT_FRAMES, 48, LATENT_HEIGHT,
                LATENT_WIDTH);
        latent.syncHost();
        assertFiniteAndRange("encoded latent", latent.data,
                -Float.MAX_VALUE, Float.MAX_VALUE);

        Tensor reconstruction = vae.decodeFrames(latent);
        reconstruction.syncHost();
        double milliseconds = (System.nanoTime() - start) / 1.0e6;
        assertShape("reconstructed video", reconstruction, FRAMES, 3, HEIGHT, WIDTH);
        Stats stats = assertFiniteAndRange("reconstructed video", reconstruction.data,
                -1.00001f, 1.00001f);
        double mse = meanSquaredError(sourceData, reconstruction.data);
        saveSelectedFrames(source, outputDirectory, "source");
        saveSelectedFrames(reconstruction, outputDirectory, "reconstruction");
        System.out.printf("Round-trip test passed: %.2f ms, mse=%.6f, mean=%.6f, "
                + "std=%.6f%n", milliseconds, mse, stats.mean,
                stats.standardDeviation);
    }

    private static void saveSelectedFrames(Tensor frames, Path directory, String prefix)
            throws IOException {
        Files.createDirectories(directory);
        int[] indices = new int[] {0, frames.number / 2, frames.number - 1};
        for (int index : indices) {
            BufferedImage image = new BufferedImage(frames.width, frames.height,
                    BufferedImage.TYPE_INT_RGB);
            int plane = frames.height * frames.width;
            int frameOffset = index * frames.channel * plane;
            for (int y = 0; y < frames.height; y++) {
                for (int x = 0; x < frames.width; x++) {
                    int pixel = y * frames.width + x;
                    int red = toByte(frames.data[frameOffset + pixel]);
                    int green = toByte(frames.data[frameOffset + plane + pixel]);
                    int blue = toByte(frames.data[frameOffset + 2 * plane + pixel]);
                    image.setRGB(x, y, (red << 16) | (green << 8) | blue);
                }
            }
            Path path = directory.resolve(String.format("%s_%02d.png", prefix, index));
            ImageIO.write(image, "png", path.toFile());
        }
    }

    private static int toByte(float value) {
        int result = Math.round((value + 1.0f) * 127.5f);
        return Math.max(0, Math.min(255, result));
    }

    private static float[] createVideoPattern(int frames, int height, int width) {
        float[] data = new float[frames * 3 * height * width];
        int plane = height * width;
        for (int t = 0; t < frames; t++) {
            int base = t * 3 * plane;
            float phase = t / (float)Math.max(1, frames - 1);
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    int p = y * width + x;
                    data[base + p] = 2.0f * x / Math.max(1, width - 1) - 1.0f;
                    data[base + plane + p] = 2.0f * y / Math.max(1, height - 1) - 1.0f;
                    data[base + 2 * plane + p] = 2.0f * phase - 1.0f;
                }
            }
        }
        return data;
    }

    private static float[] gaussian(int length, long seed) {
        Random random = new Random(seed);
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)random.nextGaussian();
        return values;
    }

    private static float[] sequence(int length, float scale) {
        float[] values = new float[length];
        for (int i = 0; i < length; i++) values[i] = i * scale;
        return values;
    }

    private static Stats assertFiniteAndRange(String name, float[] values, float min,
            float max) {
        double sum = 0.0;
        double squareSum = 0.0;
        for (int i = 0; i < values.length; i++) {
            float value = values[i];
            if (!Float.isFinite(value)) {
                throw new AssertionError(name + " contains a non-finite value at " + i
                        + ": " + value);
            }
            if (value < min || value > max) {
                throw new AssertionError(name + " is outside [" + min + "," + max
                        + "] at " + i + ": " + value);
            }
            sum += value;
            squareSum += value * value;
        }
        double mean = sum / values.length;
        double variance = Math.max(0.0, squareSum / values.length - mean * mean);
        return new Stats(mean, Math.sqrt(variance));
    }

    private static double meanSquaredError(float[] expected, float[] actual) {
        if (expected.length != actual.length) {
            throw new AssertionError("MSE length mismatch: " + expected.length + " vs "
                    + actual.length);
        }
        double sum = 0.0;
        for (int i = 0; i < expected.length; i++) {
            double difference = expected[i] - actual[i];
            sum += difference * difference;
        }
        return sum / expected.length;
    }

    private static void assertShape(String name, Tensor tensor, int number, int channel,
            int height, int width) {
        if (tensor.number != number || tensor.channel != channel || tensor.height != height
                || tensor.width != width) {
            throw new AssertionError(name + " expected [" + number + "," + channel + ","
                    + height + "," + width + "], got " + tensor.shape());
        }
    }

    private static void assertArrayClose(String name, float[] actual, float[] expected,
            float epsilon) {
        if (actual.length != expected.length) {
            throw new AssertionError(name + " length mismatch: " + actual.length + " vs "
                    + expected.length);
        }
        for (int i = 0; i < actual.length; i++) {
            if (Math.abs(actual[i] - expected[i]) > epsilon) {
                throw new AssertionError(name + " differs at " + i + ": expected "
                        + expected[i] + ", got " + actual[i]);
            }
        }
    }

    private static void assertEquals(String name, int actual, int expected) {
        if (actual != expected) {
            throw new AssertionError(name + " expected " + expected + ", got " + actual);
        }
    }

    private static void printUsage() {
        System.out.println("Usage:");
        System.out.println("  Wan2_2VAETest kernels");
        System.out.println("  Wan2_2VAETest decode <manifest.json> <weights.bin> [output-dir]");
        System.out.println("  Wan2_2VAETest roundtrip <manifest.json> <weights.bin> [output-dir]");
    }

    private static class Stats {
        final double mean;
        final double standardDeviation;

        Stats(double mean, double standardDeviation) {
            this.mean = mean;
            this.standardDeviation = standardDeviation;
        }
    }
}
