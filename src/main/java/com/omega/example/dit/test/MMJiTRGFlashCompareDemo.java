package com.omega.example.dit.test;

import java.io.File;
import java.io.RandomAccessFile;

import com.omega.common.utils.RandomUtils;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.dit.mmjit.rg.MMJiTFlashBlock;
import com.omega.engine.nn.layer.gpu.CudnnFlashAttentionKernel;
import com.omega.engine.nn.layer.gpu.RoPEKernel;
import com.omega.engine.nn.network.BPNetwork;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

/** End-to-end old-attention versus cuDNN-SDPA regression for an RG encoder block. */
public class MMJiTRGFlashCompareDemo {

    public static void main(String[] args) throws Exception {
        if (!CudnnFlashAttentionKernel.isLoaded()) {
            throw new IllegalStateException("cuDNN SDPA JNI library is unavailable: "
                    + CudnnFlashAttentionKernel.getLoadError());
        }

        int batch = Integer.getInteger("omega.rg.compare.batch", 1);
        int imageTokens = Integer.getInteger("omega.rg.compare.imageTokens", 1024);
        int textTokens = Integer.getInteger("omega.rg.compare.textTokens", 256);
        int hidden = Integer.getInteger("omega.rg.compare.hidden", 768);
        int heads = Integer.getInteger("omega.rg.compare.heads", 12);
        int headDim = hidden / heads;

        BPNetwork referenceNetwork = new BPNetwork(LossType.MSE, UpdaterType.none);
        referenceNetwork.CUDNN = true;
        referenceNetwork.CUDNN_SDPA = false;
        referenceNetwork.RUN_MODEL = RunModel.TRAIN;
        BPNetwork flashNetwork = new BPNetwork(LossType.MSE, UpdaterType.none);
        flashNetwork.CUDNN = true;
        flashNetwork.CUDNN_SDPA = true;
        flashNetwork.RUN_MODEL = RunModel.TRAIN;

        MMJiTFlashBlock reference = new MMJiTFlashBlock(hidden, heads,
                imageTokens, textTokens, true, true, false, referenceNetwork);
        MMJiTFlashBlock flash = new MMJiTFlashBlock(hidden, heads,
                imageTokens, textTokens, true, true, false, flashNetwork);
        copyWeights(reference, flash);

        float[] imageData = RandomUtils.gaussianRandom(batch * imageTokens * hidden, 0.02f);
        float[] textData = RandomUtils.gaussianRandom(batch * textTokens * hidden, 0.02f);
        Tensor imageRef = new Tensor(batch * imageTokens, 1, 1, hidden, imageData.clone(), true);
        Tensor imageFa = new Tensor(batch * imageTokens, 1, 1, hidden, imageData.clone(), true);
        Tensor textRef = new Tensor(batch * textTokens, 1, 1, hidden, textData.clone(), true);
        Tensor textFa = new Tensor(batch * textTokens, 1, 1, hidden, textData.clone(), true);

        Tensor[] rope1d = RoPEKernel.create1DRope(textTokens, headDim, 0, 10000);
        int grid = (int)Math.sqrt(imageTokens);
        Tensor[] rope2d = RoPEKernel.create2DRope(heads, imageTokens, headDim, grid, 10000);

        reference.forward(imageRef, textRef, rope1d[0], rope1d[1], rope2d[0], rope2d[1]);
        flash.forward(imageFa, textFa, rope1d[0], rope1d[1], rope2d[0], rope2d[1]);
        report("forward.image", reference.getOutput().syncHost(), flash.getOutput().syncHost());
        report("forward.text", reference.context_block.getOutput().syncHost(),
                flash.context_block.getOutput().syncHost());

        float[] imageDeltaData = RandomUtils.gaussianRandom(batch * imageTokens * hidden, 0.01f);
        float[] textDeltaData = RandomUtils.gaussianRandom(batch * textTokens * hidden, 0.01f);
        Tensor imageDeltaRef = new Tensor(batch * imageTokens, 1, 1, hidden,
                imageDeltaData.clone(), true);
        Tensor imageDeltaFa = new Tensor(batch * imageTokens, 1, 1, hidden,
                imageDeltaData.clone(), true);
        Tensor textDeltaRef = new Tensor(batch * textTokens, 1, 1, hidden,
                textDeltaData.clone(), true);
        Tensor textDeltaFa = new Tensor(batch * textTokens, 1, 1, hidden,
                textDeltaData.clone(), true);

        reference.back(imageDeltaRef, textDeltaRef,
                rope1d[0], rope1d[1], rope2d[0], rope2d[1]);
        flash.back(imageDeltaFa, textDeltaFa,
                rope1d[0], rope1d[1], rope2d[0], rope2d[1]);
        report("backward.image", reference.diff.syncHost(), flash.diff.syncHost());
        report("backward.text", reference.context_block.diff.syncHost(),
                flash.context_block.diff.syncHost());

        CUDAMemoryManager.free();
    }

    private static void copyWeights(MMJiTFlashBlock source,
            MMJiTFlashBlock target) throws Exception {
        File file = File.createTempFile("mmjit-rg-fa-compare", ".model");
        try (RandomAccessFile io = new RandomAccessFile(file, "rw")) {
            source.saveModel(io);
            io.seek(0);
            target.loadModel(io);
        } finally {
            file.delete();
        }
    }

    private static void report(String name, float[] expected, float[] actual) {
        double absSum = 0.0;
        double diff2 = 0.0;
        double ref2 = 0.0;
        float maxAbs = 0.0f;
        for (int i = 0; i < expected.length; i++) {
            float d = Math.abs(expected[i] - actual[i]);
            maxAbs = Math.max(maxAbs, d);
            absSum += d;
            diff2 += (double)d * d;
            ref2 += (double)expected[i] * expected[i];
        }
        double relativeL2 = Math.sqrt(diff2 / Math.max(ref2, 1e-30));
        System.out.printf("%s max_abs=%.8g mean_abs=%.8g relative_l2=%.8g%n",
                name, maxAbs, absSum / expected.length, relativeL2);
    }
}
