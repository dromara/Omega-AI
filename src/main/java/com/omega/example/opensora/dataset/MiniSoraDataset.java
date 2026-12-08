package com.omega.example.opensora.dataset;

import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

import com.omega.engine.tensor.Tensor;
import com.omega.example.dit.dataset.LatendDataset;
import com.omega.example.transformer.utils.LagJsonReader;
import com.omega.example.transformer.utils.bpe.BinDataType;
import com.omega.example.transformer.utils.tokenizers.Tokenizer;

/**
 * MiniSora dataset backed by pre-encoded LTX latents and JSON text metadata.
 * T5 token ids and masks are prepared per batch; T5 embeddings are deliberately
 * not stored in a binary file.
 */
public class MiniSoraDataset {

    private static final float MASKED_ATTENTION_VALUE = -3.4028e+38f;

    private final LatendDataset latentDataset;
    private final List<Map<String, Object>> metadata;
    private final Tokenizer tokenizer;
    private final String labelKey;
    private CompletableFuture<Boolean> textFuture;

    public final int channel;
    public final int height;
    public final int width;
    public final int maxContext;
    public final int number;
    public final int count_it;

    public MiniSoraDataset(String latentPath, String metadataPath,
            String labelKey, Tokenizer tokenizer, int batchSize, int channel,
            int height, int width, int maxContext, BinDataType dataType) {
        this.latentDataset = new LatendDataset(
                latentPath, null, batchSize, channel, height, width,
                maxContext, 1, dataType);
        this.metadata = LagJsonReader.readRowJsonFile2Obj(metadataPath);
        this.tokenizer = tokenizer;
        this.labelKey = labelKey;
        this.channel = channel;
        this.height = height;
        this.width = width;
        this.maxContext = maxContext;
        this.number = latentDataset.number;
        this.count_it = latentDataset.count_it;

        if (metadata == null || metadata.size() != number) {
            throw new IllegalArgumentException(
                    "MiniSora metadata count must equal latent count. metadata="
                    + (metadata == null ? 0 : metadata.size())
                    + ", latents=" + number);
        }
    }

    public int[][] shuffle() {
        return latentDataset.shuffle();
    }

    public void loadData(int[] index, int[] next, Tensor latent,
            Tensor label, Tensor mask, Tensor attentionMask, int iteration) {
        latentDataset.loadData(index, next, latent, iteration);
        loadText(index, next, label, mask, attentionMask, iteration);
    }

    /**
     * Use the same current/next prefetch scheme as LatendDataset. The current
     * host buffers are copied to the GPU before the worker starts overwriting
     * them with token ids and masks for the next batch.
     */
    private void loadText(int[] index, int[] next, Tensor label, Tensor mask,
            Tensor attentionMask, int iteration) {
        try {
            if (iteration == 0) {
                if (textFuture != null) {
                    textFuture.get();
                }
                textFuture = null;
            }

            if (textFuture != null) {
                if (textFuture.get()) {
                    uploadText(label, mask, attentionMask);
                    textFuture = loadTextAsync(next, label, mask,
                            attentionMask);
                }
            } else {
                textFuture = loadTextAsync(index, label, mask,
                        attentionMask);
                if (textFuture.get()) {
                    uploadText(label, mask, attentionMask);
                    textFuture = loadTextAsync(next, label, mask,
                            attentionMask);
                }
            }
        } catch (Exception exception) {
            throw new IllegalStateException(
                    "Failed to prefetch MiniSora text batch.", exception);
        }
    }

    private CompletableFuture<Boolean> loadTextAsync(int[] index,
            Tensor label, Tensor mask, Tensor attentionMask) {
        return CompletableFuture.supplyAsync(() -> {
            loadTextToHost(index, label, mask, attentionMask);
            return true;
        });
    }

    private void loadTextToHost(int[] index, Tensor label, Tensor mask,
            Tensor attentionMask) {
        int pad = tokenizer.pad();
        for (int batch = 0; batch < index.length; batch++) {
            int[] ids = encodeCaption(index[batch]);
            for (int token = 0; token < maxContext; token++) {
                int offset = batch * maxContext + token;
                int id = token < ids.length ? ids[token] : pad;
                label.data[offset] = id;
                if (id == pad) {
                    mask.data[offset] = MASKED_ATTENTION_VALUE;
                    attentionMask.data[offset] = 0.0f;
                } else {
                    mask.data[offset] = 0.0f;
                    attentionMask.data[offset] = 1.0f;
                }
            }
        }
    }

    /** Allows a separate SFT dataset to drop captions before frozen T5 encoding. */
    protected int[] encodeCaption(int metadataIndex) {
        Object value = metadata.get(metadataIndex).get(labelKey);
        if (value == null) {
            throw new IllegalArgumentException("Missing text field '" + labelKey
                    + "' at metadata index " + metadataIndex);
        }
        return tokenizer.encodeInt(value.toString(), maxContext);
    }

    private void uploadText(Tensor label, Tensor mask,
            Tensor attentionMask) {
        label.hostToDevice();
        mask.hostToDevice();
        attentionMask.hostToDevice();
    }
}
