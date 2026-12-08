package com.omega.example.opensora.dataset;

import com.omega.example.opensora.utils.MiniSoraPretrainSampling;
import com.omega.example.transformer.utils.SentencePieceTokenizer;
import com.omega.example.transformer.utils.bpe.BinDataType;

/** Uniform full video batches, drop_last, true empty-EOS CFG captions before T5.
 * The epoch stream is stateless so asynchronous next-batch work is safe on resume. */
public final class MiniSoraPretrainDataset extends MiniSoraDataset {
    private final int batch, eos;
    private final long seed;
    private final float captionDrop;
    private volatile int epoch;

    public MiniSoraPretrainDataset(String directory, SentencePieceTokenizer tokenizer,
            int batch, int channels, int height, int width, int context, float captionDrop, long seed) {
        super(directory + "/minisora_latent.bin", directory + "/metadata_simple.jsonl", "en",
                tokenizer, batch, channels, height, width, context, BinDataType.float32);
        if (batch <= 0 || batch > number || !Float.isFinite(captionDrop)
                || captionDrop < 0 || captionDrop > 1 || tokenizer.eos == tokenizer.pad() || tokenizer.eos < 0)
            throw new IllegalArgumentException("Invalid pretrain dataset config.");
        this.batch = batch; this.eos = tokenizer.eos;
        this.seed = seed; this.captionDrop = captionDrop;
    }

    public int[][] epoch(int value) {
        epoch = value;
        return MiniSoraPretrainSampling.batches(number, batch, seed, value);
    }

    @Override protected int[] encodeCaption(int index) {
        if (MiniSoraPretrainSampling.dropCaption(seed, epoch, index, captionDrop)) return new int[] {eos};
        return super.encodeCaption(index);
    }
}
