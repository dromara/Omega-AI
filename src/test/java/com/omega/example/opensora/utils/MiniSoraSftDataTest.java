package com.omega.example.opensora.utils;

import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.tensor.Tensor;
import com.omega.example.opensora.dataset.MiniSoraSftDataset;
import com.omega.example.transformer.utils.SentencePieceTokenizer;

/** GPU upload / asynchronous prefetch alignment check across an epoch boundary. */
public class MiniSoraSftDataTest {
    public static void main(String[] args) throws Exception {
        String directory = "/root/gpufree-data/minidance_sft_256_f49_24fps";
        SentencePieceTokenizer tokenizer = new SentencePieceTokenizer(
                "/root/gpufree-data/models/t5/spiece.model");
        try {
            MiniSoraSftDataset data = new MiniSoraSftDataset(directory, tokenizer,
                    3, 896, 8, 8, 128, 1.0f, 0);
            Tensor latent = new Tensor(3, 896, 8, 8, true);
            Tensor label = new Tensor(3 * 128, 1, 1, 1, true);
            Tensor mask = new Tensor(3, 1, 1, 128, true);
            Tensor attentionMask = new Tensor(3, 1, 1, 128, true);
            int[][] indices = {{0, 11495, 5000}, {13, 66, 100}, {17, 300, 400}};
            float[] hostLatent = new float[latent.dataLength];
            float[] hostLabel = new float[label.dataLength];
            float[] hostMask = new float[mask.dataLength];
            float[] hostAttention = new float[attentionMask.dataLength];
            byte[] raw = new byte[16 * 4];
            try (RandomAccessFile source = new RandomAccessFile(directory + "/minisora_latent.bin", "r")) {
                for (int iteration = 0; iteration < 3; iteration++) {
                    data.loadData(indices[iteration], indices[(iteration + 1) % 3],
                            latent, label, mask, attentionMask, iteration == 2 ? 0 : iteration);
                    // Use separate host arrays; the prefetch worker owns tensor.data.
                    latent.syncHost(hostLatent);
                    label.syncHost(hostLabel);
                    mask.syncHost(hostMask);
                    attentionMask.syncHost(hostAttention);
                    for (int b = 0; b < 3; b++) {
                        source.seek((long) indices[iteration][b] * 896 * 8 * 8 * 4);
                        source.readFully(raw);
                        ByteBuffer floats = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
                        for (int i = 0; i < 16; i++) {
                            if (hostLatent[b * 896 * 8 * 8 + i] != floats.getFloat()) {
                                throw new AssertionError("Latent prefetch index mismatch");
                            }
                        }
                        for (int t = 0; t < 128; t++) {
                            int p = b * 128 + t;
                            if (hostLabel[p] != (t == 0 ? tokenizer.eos : tokenizer.pad())
                                    || hostAttention[p] != (t == 0 ? 1 : 0)
                                    || (t == 0 ? hostMask[p] != 0 : hostMask[p] > -1e30f)) {
                                throw new AssertionError("Empty-prompt EOS/mask mismatch");
                            }
                        }
                    }
                }
            }
            System.out.println("MINISORA_SFT_DATA_PASS: latent indices, epoch reset, EOS and T5 masks");
        } finally { CUDAMemoryManager.freeAll(); }
    }
}
