package com.omega.example.opensora.dataset;

import java.io.IOException;
import java.nio.file.Paths;
import java.util.Random;

import com.omega.example.opensora.utils.MiniSoraSftSampling;
import com.omega.example.transformer.utils.SentencePieceTokenizer;
import com.omega.example.transformer.utils.bpe.BinDataType;

/** Official English short prompts, scene-balanced draws and pre-T5 CFG dropout. */
public final class MiniSoraSftDataset extends MiniSoraDataset {
    private final MiniSoraSftSampling sampling;
    private final Random captionRandom;
    private final int batchSize;
    private final int eos;
    private final float captionDrop;

    public MiniSoraSftDataset(String directory, SentencePieceTokenizer tokenizer,
            int batchSize, int channels, int height, int width, int context,
            float captionDrop, long seed) throws IOException {
        super(directory + "/minisora_latent.bin", directory + "/metadata_simple.jsonl",
                "en", tokenizer, batchSize, channels, height, width, context, BinDataType.float32);
        if (!Float.isFinite(captionDrop) || captionDrop < 0 || captionDrop > 1
                || tokenizer.eos < 0 || tokenizer.eos == tokenizer.pad()) {
            throw new IllegalArgumentException("Invalid CFG dropout or EOS token.");
        }
        this.batchSize = batchSize;
        this.captionDrop = captionDrop;
        this.eos = tokenizer.eos;
        sampling = new MiniSoraSftSampling(MiniSoraSftSampling.readWeights(
                Paths.get(directory, "scene_sampling_weights.f32.bin"), number), seed);
        captionRandom = new Random(seed + 1);
    }

    @Override public int[][] shuffle() { return sampling.nextEpoch(batchSize); }

    @Override protected int[] encodeCaption(int metadataIndex) {
        // SentencePieceTokenizer.encodeInt("", context) currently contains only PAD.
        // A true T5 empty prompt has EOS at position zero and PAD elsewhere.
        if (captionRandom.nextFloat() < captionDrop) return new int[] {eos};
        return super.encodeCaption(metadataIndex);
    }
}
