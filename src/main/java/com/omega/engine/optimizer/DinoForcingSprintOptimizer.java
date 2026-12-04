package com.omega.engine.optimizer;

import java.io.File;
import java.io.RandomAccessFile;

import com.omega.common.utils.MatrixOperation;
import com.omega.engine.gpu.CUDAModules;
import com.omega.engine.gpu.GPUOP;
import com.omega.engine.nn.layer.gpu.RoPEKernel;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.dit.Dinov2;
import com.omega.engine.nn.network.dit.OmegaDiT_DINO_FORCING_SPRINT;
import com.omega.engine.optimizer.lr.LearnRateUpdate;
import com.omega.engine.tensor.Tensor;
import com.omega.example.dit.dataset.LatendDataset;
import com.omega.example.dit.models.ICPlan;
import com.omega.example.sd.utils.SDImageLoader;

import jcuda.driver.JCudaDriver;

/**
 * Standalone optimizer for the Fusion-topology DINO Forcing model.
 * Existing OmegaDiT optimizer paths remain unchanged.
 */
public class DinoForcingSprintOptimizer extends MBSGDOptimizer {

    public DinoForcingSprintOptimizer(OmegaDiT_DINO_FORCING_SPRINT network,
            int trainTime, float error, int batchSize,
            LearnRateUpdate learnRateUpdate, boolean warmUp) throws Exception {
        super(network, trainTime, error, batchSize, learnRateUpdate, warmUp);
    }

    public void train(Dinov2 dino, SDImageLoader imageLoader,
            LatendDataset latentLoader, ICPlan icplan, String weightPath,
            int weightCount) {
        OmegaDiT_DINO_FORCING_SPRINT dit =
                (OmegaDiT_DINO_FORCING_SPRINT) this.network;
        try {
            CUDAModules.initContext();
        
            this.dataSize = latentLoader.number;
            Tensor latent = new Tensor(batchSize, dit.inChannel, dit.height,
                    dit.width, true);
            Tensor condInput = new Tensor(batchSize * latentLoader.clipMaxTime,
                    1, 1, latentLoader.clipEmbd, true);
            Tensor image = new Tensor(batchSize, 3, imageLoader.img_h,
                    imageLoader.img_w, true);
            Tensor xt = new Tensor(batchSize, dit.inChannel, dit.height,
                    dit.width, true);
            Tensor ut = new Tensor(batchSize, dit.inChannel, dit.height,
                    dit.width, true);
            Tensor cfmUt = new Tensor(batchSize, dit.inChannel, dit.height,
                    dit.width, true);
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, dit.inChannel, dit.height,
                    dit.width, true);

            int dinoTokens = dit.time;
            int dinoDim = dit.getZDim();
            Tensor zeroDinoCondition = new Tensor(batchSize * dinoTokens,
                    1, 1, dinoDim, true);
            Tensor mixedDinoCondition = new Tensor(batchSize * dinoTokens,
                    1, 1, dinoDim, true);
            Tensor teacherConditionMask = new Tensor(batchSize, 1, 1, 1, true);
            zeroDinoCondition.clearGPU();

            Tensor[] cs = RoPEKernel.getCosAndSin2D(dit.time,
                    dit.hiddenSize, dit.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            for (int epoch = 0; epoch < this.trainTime; epoch++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = epoch + 1;
                int[][] indexes = imageLoader.shuffle();
                dit.RUN_MODEL = RunModel.TRAIN;

                float trainLoss = 0.0f;
                float loss100 = 0.0f;
                float dinoLoss100 = 0.0f;
                float cfmLoss100 = 0.0f;

                for (int it = 0; it < indexes.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }

                    icplan.t_new(t, -0.8f, 0.8f);
                    GPUOP.getInstance().cudaRandn(noise);

                    int[] next = indexes[0];
                    if (it < indexes.length - 1) {
                        next = indexes[it + 1];
                    }
                    latentLoader.loadData(indexes[it], next, latent,
                            condInput, it);
                    imageLoader.loadData(indexes[it], next, image, it);

                    icplan.compute_xt(t, noise, latent, xt);
                    icplan.compute_ut(t, noise, latent, ut);

                    Tensor dinoTarget = dino.forward_features(image);
                    Tensor predictedCondition = dit.forwardDinoForcingLookahead(
                            xt, t, condInput, zeroDinoCondition, cos, sin);

                    GPUOP.getInstance().cudaRandom(teacherConditionMask);
                    dit.dfMain.mixTeacherCondition(predictedCondition,
                            dinoTarget, teacherConditionMask,
                            mixedDinoCondition, 0.05f);

                    Tensor output = dit.forwardDinoForcing(xt, t, condInput,
                            mixedDinoCondition, cos, sin);
                    this.loss = dit.loss(output, ut);
                    this.lossDiff = dit.lossDiff(output, ut);

                    dit.tensorOP.roll(ut, cfmUt, 1, 0);
                    Tensor cfmLoss = dino.cfm_loss(output, cfmUt);
                    Tensor cfmDelta = dino.cfm_loss_back(output, cfmUt);
                    dit.tensorOP.mul(cfmDelta, -0.05f, cfmDelta);
                    dit.tensorOP.add(lossDiff, cfmDelta, lossDiff);

                    Tensor dinoLoss = dino.projection_z_loss(
                            dit.dfMain.getZ(), dinoTarget);
                    Tensor dinoDiff = dino.projection_loss_back(
                            dit.dfMain.getZ());
                    dit.tensorOP.mul(dinoDiff, 0.5f, dinoDiff);
                    dit.dfMain.setZGrad(dinoDiff);

                    dit.back(lossDiff, cos, sin);
                    dit.update();
                    JCudaDriver.cuCtxSynchronize();

                    if (learnRateUpdate != LearnRateUpdate.CONSTANT) {
                        updateLRDynamic(epoch * latentLoader.count_it + it,
                                this.trainTime * latentLoader.count_it);
                    }

                    float mseLoss = MatrixOperation.sum(this.loss.syncHost())
                            / this.batchSize;
                    float dinoLossMean = MatrixOperation.sum(
                            dinoLoss.syncHost()) / dinoLoss.dataLength * 0.5f;
                    float cfmLossMean = MatrixOperation.sum(cfmLoss.syncHost())
                            / this.batchSize * -0.05f;
                    this.currentError = mseLoss;
                    trainLoss += mseLoss;
                    loss100 += mseLoss;
                    dinoLoss100 += dinoLossMean;
                    cfmLoss100 += cfmLossMean;

                    if ((it + 1) % 100 == 0) {
                        System.out.println("training[" + this.trainIndex + "]{" 
                                + (it + 1) + "/" + indexes.length + "} (lr:"
                                + dit.learnRate + ") train_loss:"
                                + loss100 / 100 + " dino_forcing_loss:"
                                + dinoLoss100 / 100 + " cfm_loss:"
                                + cfmLoss100 / 100 + " [costTime:"
                                + (System.nanoTime() - start) / 1e6 + "ms.]");
                        loss100 = 0.0f;
                        dinoLoss100 = 0.0f;
                        cfmLoss100 = 0.0f;
                    }

                    if ((it + 1) % 10000 == 0) {
                        saveModel(dit, weightPath
                                + "/flux_sprint_dino_forcing_fusion_"
                                + epoch + "_" + (it + 1) + ".model");
                    }
                    this.batchIndex++;
                }

                if (epoch % weightCount == 0) {
                    saveModel(dit, weightPath
                            + "/flux_sprint_dino_forcing_fusion_"
                            + epoch + ".model");
                }
                System.out.println("training[" + this.trainIndex
                        + "] train loss:{" + trainLoss / indexes.length + "}");
            }
        } catch (Exception e) {
            throw new RuntimeException("Fusion DINO Forcing training failed.", e);
        }
    }

    private static void saveModel(OmegaDiT_DINO_FORCING_SPRINT dit,
            String path) throws Exception {
        File file = new File(path);
        File parent = file.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            throw new IllegalStateException(
                    "Unable to create model directory: " + parent);
        }
        try (RandomAccessFile output = new RandomAccessFile(file, "rw")) {
            output.setLength(0L);
            dit.saveModel(output);
        }
    }
}
