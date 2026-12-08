package com.omega.example.opensora.utils;

import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import com.omega.engine.tensor.Tensor;

/** CPU/FFmpeg regression: a prepared 24fps clip must retain all source frames. */
public class MiniSoraVideoReaderTest {

    public static void main(String[] args) throws Exception {
        Path clip = Files.createTempFile("minisora-frames-", ".mp4");
        int frames = 48;
        int size = 256;
        VideoWriter writer = new VideoWriter(clip.toString(), 24, size, size);
        try {
            writer.open();
            for (int frame = 0; frame < frames; frame++) {
                BufferedImage image = new BufferedImage(
                        size, size, BufferedImage.TYPE_INT_RGB);
                int value = 24 + frame * 4;
                int rgb = (value << 16) | (value << 8) | value;
                for (int y = 0; y < size; y++) {
                    for (int x = 0; x < size; x++) {
                        image.setRGB(x, y, rgb);
                    }
                }
                writer.writeFrame(image);
            }
            writer.close();

            // Reproduce the old encoding path to document its temporal loss.
            VideoReader legacy = new VideoReader(clip.toString(), 10);
            try {
                legacy.open();
                List<BufferedImage> sampled = legacy.readAllFramesByFPS(frames);
                if (sampled.size() != 16) {
                    throw new AssertionError("Expected legacy 16 frames, got "
                            + sampled.size());
                }
            } finally {
                legacy.close();
            }

            // Check actual tensor packing, normalization and both batch slots.
            Tensor input = new Tensor(2, 3 * frames, size, size);
            java.util.Arrays.fill(input.data, -9.0f);
            VideoReaderExample.loadSourceVideo2Tensor(
                    clip.toString(), frames, size, size, input, 1);
            int spatial = size * size;
            int offset = 3 * frames * spatial;
            for (int frame = 0; frame < frames; frame++) {
                float expected = (24 + frame * 4) / 127.5f - 1.0f;
                for (int channel = 0; channel < 3; channel++) {
                    float actual = input.data[offset
                            + (channel * frames + frame) * spatial];
                    if (Math.abs(actual - expected) > 0.04f) {
                        throw new AssertionError("Frame " + frame
                                + ", channel " + channel + ": " + actual
                                + ", expected " + expected);
                    }
                }
            }
            for (int i = 0; i < offset; i++) {
                if (input.data[i] != -9.0f) {
                    throw new AssertionError("Other batch slot was overwritten.");
                }
            }

            boolean rejected = false;
            try {
                VideoReaderExample.loadSourceVideo2Tensor(
                        clip.toString(), frames + 1, size, size,
                        new Tensor(1, 3 * (frames + 1), size, size), 0);
            } catch (IllegalStateException expected) {
                rejected = expected.getCause() instanceof java.io.IOException;
            }
            if (!rejected) {
                throw new AssertionError("Short clips must not be silently padded.");
            }
            System.out.println("PASS: legacy=16, source=48; all frames, RGB, "
                    + "normalization, batch offsets and short-clip rejection.");
        } finally {
            writer.close();
            writer.release();
            Files.deleteIfExists(clip);
        }
    }
}
