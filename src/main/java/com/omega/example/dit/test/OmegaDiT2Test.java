package com.omega.example.dit.test;

import static jcuda.runtime.JCuda.cudaDeviceSynchronize;

import java.util.Map;

import com.omega.common.utils.ImageUtils;
import com.omega.common.utils.MatrixOperation;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.gpu.GPUOP;
import com.omega.engine.loss.LossType;
import com.omega.engine.nn.layer.gpu.RoPEKernel;
import com.omega.engine.nn.network.ClipTextModel;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.T5Encoder;
import com.omega.engine.nn.network.dit.Dinov2;
import com.omega.engine.nn.network.dit.OmegaDiT;
import com.omega.engine.nn.network.dit.OmegaDiT2;
import com.omega.engine.nn.network.dit.OmegaDiT_DINO_FORCING;
import com.omega.engine.nn.network.dit.OmegaDiT_DINO_FORCING_SPRINT;
import com.omega.engine.nn.network.dit.OmegaDiT_T5;
import com.omega.engine.nn.network.dit.OmegaDiT_T5_VAE_REPA;
import com.omega.engine.nn.network.vae.Flux_VAE2;
import com.omega.engine.optimizer.DinoForcingSprintOptimizer;
import com.omega.engine.optimizer.MBSGDOptimizer;
import com.omega.engine.optimizer.lr.LearnRateUpdate;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;
import com.omega.example.common.ModeLoaderlUtils;
import com.omega.example.diffusion.utils.DiffusionImageDataLoader;
import com.omega.example.dit.dataset.LatendDataset;
import com.omega.example.dit.models.DinoForcingSprintSampler;
import com.omega.example.dit.models.ICPlan;
import com.omega.example.sd.utils.SDImageDataLoaderEN;
import com.omega.example.sd.utils.SDImageLoader;
import com.omega.example.transformer.utils.LagJsonReader;
import com.omega.example.transformer.utils.ModelUtils;
import com.omega.example.transformer.utils.SentencePieceTokenizer;
import com.omega.example.transformer.utils.bpe.BPETokenizerEN;
import com.omega.example.transformer.utils.bpe.BinDataType;

import jcuda.driver.JCudaDriver;
import jcuda.runtime.JCuda;

public class OmegaDiT2Test {
	
	public static void omega_sprint_b1_iddpm_train_flux2vae() throws Exception {
		String dataPath = "/root/gpufree-data/2m/flux2vae_latend_256.bin";
        String clipDataPath = "/root/gpufree-data/2m/flux_clip.bin";
		
        int batchSize = 30;
        int latendDim = 128;
        int height = 16;
        int width = 16;
        int textEmbedDim = 768;
        int maxContext = 77;
        
        LatendDataset dataLoader = new LatendDataset(dataPath, clipDataPath, batchSize, latendDim, height, width, maxContext, textEmbedDim, BinDataType.float32);
        
        String labelPath = "/root/gpufree-data/flux2_synthetic_224/metadata.json";
		String imgDirPath = "/root/gpufree-data/flux2_synthetic_224/images/";
		boolean horizontalFilp = false;
        int imgSize = 224;

        float[] mean = new float[]{0.485f, 0.456f, 0.406f};
        float[] std = new float[]{0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".png", imgSize, imgSize, batchSize, horizontalFilp, mean, std);
	
		int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int dinov_headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize, dinov_hiddenSize, dinov_headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
        
        String repa_model_path = "/root/gpufree-data/models/dionv2-14-b.model";
        ModelUtils.loadModel(dinov, repa_model_path);
		
		int ditHeadNum = 12;
        int latendSize = 16;
        int depth = 12;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT dit = new OmegaDiT(LossType.MSE, UpdaterType.adamw, latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContext, mlpRatio, dinov_hiddenSize, token_drop, path_drop_prob, y_prob);
        dit.CUDNN = true;
        dit.learnRate = 1e-5f;
        
        ICPlan icplan = new ICPlan(dit.tensorOP);

//        String model_path = "D:\\models\\dit_txt_flux\\flux_sprint_b1_16.model";
//        ModelUtils.loadModel(dit, model_path);
        
        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 60, 0.00001f, batchSize, LearnRateUpdate.NONE, false);
        
        optimizer.train_Flux_Sprint_ICPlan_X(dinov, dataLoader2, dataLoader, icplan, "D://models//dit_txt_flux//", 4);
        String save_model_path = "D://models//dit_txt_flux//fluxvae_sprint_b1.model";
        ModelUtils.saveModel(dit, save_model_path);
    }
	
	public static void omega_sprint_b1_iddpm_train_flux2vae_512() throws Exception {
		String dataPath = "/root/gpufree-data/2m/dalle_flux2vae_512_latend.bin";
        String clipDataPath = "/root/gpufree-data/2m/dalle_full_clip.bin";
		
        int batchSize = 10;
        int latendDim = 128;
        int height = 32;
        int width = 32;
        int textEmbedDim = 768;
        int maxContext = 77;
        
        LatendDataset dataLoader = new LatendDataset(dataPath, clipDataPath, batchSize, latendDim, height, width, maxContext, textEmbedDim, BinDataType.float32);
        
        String labelPath = "/root/gpufree-data/processed_images/label.txt";
		String imgDirPath = "/root/gpufree-data/images_448/";
		boolean horizontalFilp = false;
        int imgSize = 448;

        float[] mean = new float[]{0.485f, 0.456f, 0.406f};
        float[] std = new float[]{0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".jpg", imgSize, imgSize, batchSize, horizontalFilp, mean, std);
		
        int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize, dinov_hiddenSize, headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
        
        String repa_model_path = "/root/gpufree-data/omega/models/dionv2-14-b-512.model";
        ModelUtils.loadModel(dinov, repa_model_path);
		
		int ditHeadNum = 12;
        int latendSize = 32;
        int depth = 12;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT dit = new OmegaDiT(LossType.MSE, UpdaterType.adamw, latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContext, mlpRatio, dinov_hiddenSize, token_drop, path_drop_prob, y_prob);
        dit.CUDNN = true;
        dit.learnRate = 1e-4f;
        
        ICPlan icplan = new ICPlan(dit.tensorOP);

        String model_path = "/root/gpufree-data/omega/models/flux_sprint_b1_base.model";
        ModelUtils.loadModel(dit, model_path);
        
        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 10, 0.00001f, batchSize, LearnRateUpdate.NONE, false);
        
        optimizer.train_Flux_Sprint_ICPlan_X(dinov, dataLoader2, dataLoader, icplan, "/root/gpufree-data/models/omegaDiT2/", 1);
        String save_model_path = "/root/gpufree-data/models/omegaDiT2/fluxvae_sprint_b1.model";
        ModelUtils.saveModel(dit, save_model_path);
    }
	
	public static void omega_sprint_b1_iddpm_train_flux2vae_v() throws Exception {
		String dataPath = "/root/gpufree-data/2m/flux2vae_latend_256.bin";
        String clipDataPath = "/root/gpufree-data/2m/flux_clip.bin";
		
        int batchSize = 32;
        int latendDim = 128;
        int height = 16;
        int width = 16;
        int textEmbedDim = 768;
        int maxContext = 77;
        
        LatendDataset dataLoader = new LatendDataset(dataPath, clipDataPath, batchSize, latendDim, height, width, maxContext, textEmbedDim, BinDataType.float32);
        
        String labelPath = "/root/gpufree-data/2m/metadata.json";
		String imgDirPath = "/root/gpufree-data/flux2_synthetic_224/images/";
		boolean horizontalFilp = false;
        int imgSize = 224;

        float[] mean = new float[]{0.485f, 0.456f, 0.406f};
        float[] std = new float[]{0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".png", imgSize, imgSize, batchSize, horizontalFilp, mean, std);
	
		int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int dinov_headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize, dinov_hiddenSize, dinov_headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
        
        String repa_model_path = "/root/gpufree-data/models/dionv2-14-b.model";
        ModelUtils.loadModel(dinov, repa_model_path);
		
		int ditHeadNum = 12;
        int latendSize = 16;
        int depth = 22;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        boolean qkNorm = true;
        
        OmegaDiT dit = new OmegaDiT(LossType.MSE, UpdaterType.adamw, latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContext, mlpRatio, dinov_hiddenSize, token_drop, path_drop_prob, y_prob, qkNorm);
        dit.CUDNN = true;
        dit.CUDNN_SDPA = true;
        dit.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(dit.tensorOP);

//        String model_path = "D:\\models\\dit_txt_flux\\flux_sprint_b1_20.model";
//        ModelUtils.loadModel(dit, model_path);
        
        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 60, 0.00001f, batchSize, LearnRateUpdate.NONE, false);
        
        optimizer.train_Flux_Sprint_ICPlan_V(dinov, dataLoader2, dataLoader, icplan, "/root/gpufree-data/models/omegadit_260m_256_clip/", 4);
        String save_model_path = "/root/gpufree-data/models/omegadit_260m_256_clip/fluxvae_sprint_b1.model";
        ModelUtils.saveModel(dit, save_model_path);
    }

	public static void omega_sprint_b1_iddpm_train_flux2vae_v_512() throws Exception {
//		String dataPath = "D:\\dataset\\amine\\dalle_flux2vae_latend_512.bin";
		String dataPath = "/root/gpufree-data/2m/flux2vae_latend_512.bin";
        String clipDataPath = "/root/gpufree-data/2m/full_clip.bin";
		
        int batchSize = 5;
        int latendDim = 128;
        int height = 32;
        int width = 32;
        int textEmbedDim = 768;
        int maxContext = 77;
        
        LatendDataset dataLoader = new LatendDataset(dataPath, clipDataPath, batchSize, latendDim, height, width, maxContext, textEmbedDim, BinDataType.float32);
        
		String labelPath = "/root/gpufree-data/2m/metadata.json";
		String imgDirPath = "/root/gpufree-data/2m/448/";
		boolean horizontalFilp = false;
        int imgSize = 448;

        float[] mean = new float[]{0.485f, 0.456f, 0.406f};
        float[] std = new float[]{0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".png", imgSize, imgSize, batchSize, horizontalFilp, mean, std);
		
		int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int dinov_headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize, dinov_hiddenSize, dinov_headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
        
        String repa_model_path = "/root/gpufree-data/models/dionv2-14-b-512.model";
        ModelUtils.loadModel(dinov, repa_model_path);
		
		int ditHeadNum = 12;
        int latendSize = 32;
        int depth = 22;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        boolean qkNorm = true;
        
        OmegaDiT dit = new OmegaDiT(LossType.MSE, UpdaterType.adamw, latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContext, mlpRatio, dinov_hiddenSize, token_drop, path_drop_prob, y_prob, qkNorm);
        dit.CUDNN = true;    
        dit.CUDNN_SDPA = true;
        dit.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(dit.tensorOP);

//        String model_path = "D:\\models\\dit_txt_flux\\flux_sprint_b1_1.model";
//        ModelUtils.loadModel(dit, model_path);
        
        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 10, 0.00001f, batchSize, LearnRateUpdate.NONE, false);
        
        optimizer.train_Flux_Sprint_ICPlan_V(dinov, dataLoader2, dataLoader, icplan, "/root/gpufree-data/models/dit_clip_260/", 1);
        String save_model_path = "/root/gpufree-data/models/dit_clip_260/fluxvae_sprint_b1.model";
        ModelUtils.saveModel(dit, save_model_path);
    }
	
	public static void omega_sprint_b1_iddpm_train_flux2vae_v_256_dino_forcing() throws Exception {
		String dataPath = "/root/gpufree-data/2m/flux2vae_latend_256.bin";
        String clipDataPath = "/root/gpufree-data/2m/full_clip.bin";

        int batchSize = 24;
        int latendDim = 128;
        int height = 16;
        int width = 16;
        int textEmbedDim = 768;
        int maxContext = 77;

        LatendDataset dataLoader = new LatendDataset(dataPath, clipDataPath, batchSize, latendDim,
                height, width, maxContext, textEmbedDim, BinDataType.float32);

        String labelPath = "/root/gpufree-data/flux2_synthetic_224/metadata.json";
		String imgDirPath = "/root/gpufree-data/flux2_synthetic_224/images/";
		boolean horizontalFilp = false;
        int imgSize = 224;

        float[] mean = new float[]{0.485f, 0.456f, 0.406f};
        float[] std = new float[]{0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".png", imgSize, imgSize, batchSize, horizontalFilp, mean, std);
	
		int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int dinov_headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize, dinov_hiddenSize, dinov_headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
        
        String repa_model_path = "/root/gpufree-data/models/dionv2-14-b.model";
        ModelUtils.loadModel(dinov, repa_model_path);
        
        int ditHeadNum = 12;
        int latendSize = 16;
        int depth = 22;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        float y_prob = 0.1f;
        
        OmegaDiT_DINO_FORCING dit = new OmegaDiT_DINO_FORCING(LossType.MSE, UpdaterType.adamw,
                latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContext, mlpRatio,
                dinov_hiddenSize, y_prob, true);
        dit.CUDNN = true;
        dit.CUDNN_SDPA = true;
        dit.learnRate = 2e-4f;

        ICPlan icplan = new ICPlan(dit.tensorOP);
        String weightPath = "/root/gpufree-data/models/dit_clip_260_dino_forcing/";
        
        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 10, 0.00001f, batchSize, LearnRateUpdate.NONE, false);

        optimizer.train_Flux_Sprint_ICPlan_V_DINO_FORCING(dinov, dataLoader2, dataLoader, icplan, weightPath, 1);
        
        ModelUtils.saveModel(dit, weightPath + "fluxvae_sprint_b1_dino_forcing.model");
    }
	
	public static void omega_sprint_b1_iddpm_train_flux2vae_v_512_dino_forcing() throws Exception {
		String dataPath = "/root/gpufree-data/2m/flux2vae_latend_512.bin";
        String clipDataPath = "/root/gpufree-data/2m/full_clip.bin";

        int batchSize = 10;
        int latendDim = 128;
        int height = 32;
        int width = 32;
        int textEmbedDim = 768;
        int maxContext = 77;

        LatendDataset dataLoader = new LatendDataset(dataPath, clipDataPath, batchSize, latendDim,
                height, width, maxContext, textEmbedDim, BinDataType.float32);

		String labelPath = "/root/gpufree-data/2m/metadata.json";
		String imgDirPath = "/root/gpufree-data/2m/448/";
        int imgSize = 448;
        float[] mean = new float[] {0.485f, 0.456f, 0.406f};
        float[] std = new float[] {0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".png", imgSize, imgSize,
                batchSize, false, mean, std);

		int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int dinov_headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize,
				dinov_hiddenSize, dinov_headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
        ModelUtils.loadModel(dinov, "/root/gpufree-data/models/dionv2-14-b-512.model");
        
        int ditHeadNum = 12;
        int latendSize = 32;
        int depth = 22;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        float y_prob = 0.1f;
        
        OmegaDiT_DINO_FORCING dit = new OmegaDiT_DINO_FORCING(LossType.MSE, UpdaterType.adamw,
                latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContext, mlpRatio,
                dinov_hiddenSize, y_prob, true);
        dit.CUDNN = true;
        dit.CUDNN_SDPA = true;
        dit.learnRate = 2e-4f;

        ICPlan icplan = new ICPlan(dit.tensorOP);
        String weightPath = "/root/gpufree-data/models/dit_clip_260_dino_forcing/";
        
        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 10, 0.00001f, batchSize, LearnRateUpdate.NONE, false);

        optimizer.train_Flux_Sprint_ICPlan_V_DINO_FORCING(dinov, dataLoader2, dataLoader, icplan, weightPath, 1);
        
        ModelUtils.saveModel(dit, weightPath + "fluxvae_sprint_b1_dino_forcing.model");
    }
	
	public static void omega_sprint_b1_iddpm_train_flux2vae_v_512_pd_dino_forcing() throws Exception {
		String dataPath = "/root/gpufree-data/2m/flux2vae_latend_512.bin";
        String clipDataPath = "/root/gpufree-data/2m/full_clip.bin";

        int batchSize = 10;
        int latendDim = 128;
        int height = 32;
        int width = 32;
        int textEmbedDim = 768;
        int maxContext = 77;

        LatendDataset dataLoader = new LatendDataset(dataPath, clipDataPath, batchSize, latendDim,
                height, width, maxContext, textEmbedDim, BinDataType.float32);

		String labelPath = "/root/gpufree-data/2m/metadata.json";
		String imgDirPath = "/root/gpufree-data/2m/448/";
        int imgSize = 448;
        float[] mean = new float[] {0.485f, 0.456f, 0.406f};
        float[] std = new float[] {0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".png", imgSize, imgSize,
                batchSize, false, mean, std);

		int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int dinov_headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize,
				dinov_hiddenSize, dinov_headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
        ModelUtils.loadModel(dinov, "/root/gpufree-data/models/dionv2-14-b-512.model");
        
        int ditHeadNum = 12;
        int latendSize = 32;
        int depth = 22;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        float y_prob = 0.1f;
        float path_drop_prob = 0.05f;

        OmegaDiT_DINO_FORCING_SPRINT dit = new OmegaDiT_DINO_FORCING_SPRINT(LossType.MSE, UpdaterType.adamw,
                latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContext, mlpRatio,
                dinov_hiddenSize, y_prob, path_drop_prob, true, 2048, 0.1f);
        dit.CUDNN = true;
        dit.CUDNN_SDPA = true;
        dit.learnRate = 2e-4f;

        ICPlan icplan = new ICPlan(dit.tensorOP);
        String weightPath = "/root/gpufree-data/models/dit_clip_260_dino_forcing/";
        
        DinoForcingSprintOptimizer optimizer = new DinoForcingSprintOptimizer(
                dit, 4, 0.00001f, batchSize, LearnRateUpdate.NONE, false);

        optimizer.train(dinov, dataLoader2, dataLoader, icplan, weightPath, 1);
        
        ModelUtils.saveModel(dit, weightPath + "fluxvae_sprint_b1_dino_forcing.model");
    }
	
	public static void omega_sprint_b1_t5_train_flux2vae_v_256() throws Exception {
        String dataPath = "/root/gpufree-data/2m/flux2vae_latend_256.bin";
        
        int batchSize = 16;
        int latendDim = 128;
        int height = 16;
        int width = 16;
        int t5EmbedDim = 1024;
        int maxContext = 256;
        
        LatendDataset dataLoader = new LatendDataset(dataPath, null, batchSize, latendDim, height, width, maxContext, t5EmbedDim, BinDataType.float32);

        /**
         * t5
         */
        String tokenizer_path = "/root/gpufree-data/models/t5/spiece.model";
		SentencePieceTokenizer tokenizer = new SentencePieceTokenizer(tokenizer_path);
		int voc_size = 32128;
		int num_layers = 24;
		int head_num = 16;
		int d_ff = 2816;
		T5Encoder t5 = new T5Encoder(LossType.MSE, UpdaterType.adamw, voc_size, num_layers, head_num, maxContext, t5EmbedDim, d_ff, false);
		t5.CUDNN = true;
		t5.RUN_MODEL = RunModel.EVAL;
		String t5_model_path = "/root/gpufree-data/models/t5/t5_encoder.model";
		com.omega.example.transformer.utils.ModelUtils.loadModel(t5, t5_model_path);
        
		String labelPath = "/root/gpufree-data/flux2_synthetic_224/metadata.json";
		String imgDirPath = "/root/gpufree-data/flux2_synthetic_224/images/";
		boolean horizontalFilp = false;
        int imgSize = 224;

        float[] mean = new float[]{0.485f, 0.456f, 0.406f};
        float[] std = new float[]{0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".png", null, "en", tokenizer, maxContext, imgSize, imgSize, batchSize, horizontalFilp, mean, std);
	
		int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int dinov_headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize, dinov_hiddenSize, dinov_headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
        
        String repa_model_path = "/root/gpufree-data/models/dionv2-14-b.model";
        ModelUtils.loadModel(dinov, repa_model_path);
		
		int ditHeadNum = 12;
        int latendSize = 16;
        int txt_depth = 2;
        int depth = 22;
        int num_f = 2;
        int num_h = 2;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT_T5 dit = new OmegaDiT_T5(LossType.MSE, UpdaterType.adamw, latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, txt_depth, depth, num_f, num_h, timeSteps, t5EmbedDim, maxContext, mlpRatio, dinov_hiddenSize, path_drop_prob, y_prob);
        dit.CUDNN = true;
        dit.CUDNN_SDPA = true;
        dit.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(dit.tensorOP);

//        String model_path = "D:\\models\\dit_txt_flux\\flux_sprint_b1_4.model";
//        ModelUtils.loadModel(dit, model_path);
        
        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 10, 0.00001f, batchSize, LearnRateUpdate.NONE, false);
        
        optimizer.train_Flux_Sprint_ICPlan_V_T5(t5, dinov, dataLoader2, dataLoader, icplan, "/root/gpufree-data/models/omegadit_260_256/", 1);
        String save_model_path = "/root/gpufree-data/models/omegadit_260_256/fluxvae_sprint_b1_t5.model";
        ModelUtils.saveModel(dit, save_model_path);
    }
	
	public static void omega_sprint_b1_t5_train_flux2vae_v() throws Exception {
        String dataPath = "/root/gpufree-data/2m/flux2vae_latend_512.bin";
        
        int batchSize = 8;
        int latendDim = 128;
        int height = 32;
        int width = 32;
        int t5EmbedDim = 1024;
        int maxContext = 256;
        
        LatendDataset dataLoader = new LatendDataset(dataPath, null, batchSize, latendDim, height, width, maxContext, t5EmbedDim, BinDataType.float32);

        /**
         * t5
         */
        String tokenizer_path = "/root/gpufree-data/models/t5/spiece.model";
		SentencePieceTokenizer tokenizer = new SentencePieceTokenizer(tokenizer_path);
		int voc_size = 32128;
		int num_layers = 24;
		int head_num = 16;
		int d_ff = 2816;
		T5Encoder t5 = new T5Encoder(LossType.MSE, UpdaterType.adamw, voc_size, num_layers, head_num, maxContext, t5EmbedDim, d_ff, false);
		t5.CUDNN = true;
		t5.RUN_MODEL = RunModel.EVAL;
		String t5_model_path = "/root/gpufree-data/models/t5/t5_encoder.model";
		com.omega.example.transformer.utils.ModelUtils.loadModel(t5, t5_model_path);
        
		String labelPath = "/root/gpufree-data/2m/metadata.json";
		String imgDirPath = "/root/gpufree-data/2m/448/";
		boolean horizontalFilp = false;
        int imgSize = 448;

        float[] mean = new float[]{0.485f, 0.456f, 0.406f};
        float[] std = new float[]{0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".png", null, "en", tokenizer, maxContext, imgSize, imgSize, batchSize, horizontalFilp, mean, std);
	
		int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int dinov_headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize, dinov_hiddenSize, dinov_headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
        
        String repa_model_path = "/root/gpufree-data/models/dionv2-14-b-512.model";
        ModelUtils.loadModel(dinov, repa_model_path);
		
		int ditHeadNum = 12;
        int latendSize = 32;
        int txt_depth = 2;
        int depth = 22;
        int num_f = 4;
        int num_h = 4;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT_T5 dit = new OmegaDiT_T5(LossType.MSE, UpdaterType.adamw, latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, txt_depth, depth, num_f, num_h, timeSteps, t5EmbedDim, maxContext, mlpRatio, dinov_hiddenSize, path_drop_prob, y_prob);
        dit.CUDNN = true;
        dit.CUDNN_SDPA = true;
        dit.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(dit.tensorOP);

//        String model_path = "D:\\models\\dit_txt_flux\\flux_sprint_b1_4.model";
//        ModelUtils.loadModel(dit, model_path);
        
        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 10, 0.00001f, batchSize, LearnRateUpdate.NONE, false);
        
        optimizer.train_Flux_Sprint_ICPlan_V_T5(t5, dinov, dataLoader2, dataLoader, icplan, "/omega3/models/", 1);
        String save_model_path = "/omega3/models/fluxvae_sprint_b1_t5.model";
        ModelUtils.saveModel(dit, save_model_path);
    }
	
	public static void omega_sprint_b1_t5_train_flux2vae_repa2_v() throws Exception {
        String dataPath = "/root/gpufree-data/2m/flux2vae_latend_512.bin";
        
        int batchSize = 8;
        int latendDim = 128;
        int height = 32;
        int width = 32;
        int t5EmbedDim = 1024;
        int maxContext = 256;
        
        LatendDataset dataLoader = new LatendDataset(dataPath, null, batchSize, latendDim, height, width, maxContext, t5EmbedDim, BinDataType.float32);

        /**
         * t5
         */
        String tokenizer_path = "/root/gpufree-data/models/t5/spiece.model";
		SentencePieceTokenizer tokenizer = new SentencePieceTokenizer(tokenizer_path);
		int voc_size = 32128;
		int num_layers = 24;
		int head_num = 16;
		int d_ff = 2816;
		T5Encoder t5 = new T5Encoder(LossType.MSE, UpdaterType.adamw, voc_size, num_layers, head_num, maxContext, t5EmbedDim, d_ff, false);
		t5.CUDNN = true;
		t5.RUN_MODEL = RunModel.EVAL;
		String t5_model_path = "/root/gpufree-data/models/t5/t5_encoder.model";
		com.omega.example.transformer.utils.ModelUtils.loadModel(t5, t5_model_path);
        
		String labelPath = "/root/gpufree-data/2m/metadata.json";
		String imgDirPath = "/root/gpufree-data/2m/448/";
		boolean horizontalFilp = false;
        int imgSize = 448;

        float[] mean = new float[]{0.485f, 0.456f, 0.406f};
        float[] std = new float[]{0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".png", null, "en", tokenizer, maxContext, imgSize, imgSize, batchSize, horizontalFilp, mean, std);
	
		int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int dinov_headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize, dinov_hiddenSize, dinov_headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
        
        String repa_model_path = "/root/gpufree-data/models/dionv2-14-b-512.model";
        ModelUtils.loadModel(dinov, repa_model_path);
		
		int ditHeadNum = 12;
        int latendSize = 32;
        int txt_depth = 2;
        int depth = 22;
        int num_f = 2;
        int num_h = 2;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT_T5_VAE_REPA dit = new OmegaDiT_T5_VAE_REPA(LossType.MSE, UpdaterType.adamw, latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, txt_depth, depth, num_f, num_h, timeSteps, t5EmbedDim, maxContext, mlpRatio, dinov_hiddenSize, latendDim, 2, path_drop_prob, y_prob);
        dit.CUDNN = true;
        dit.CUDNN_SDPA = true;
        dit.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(dit.tensorOP);

//        String model_path = "D:\\models\\dit_txt_flux\\flux_sprint_b1_4.model";
//        ModelUtils.loadModel(dit, model_path);
        
        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 4, 0.00001f, batchSize, LearnRateUpdate.NONE, false);
        
        optimizer.train_Flux_Sprint_ICPlan_V_T5_REPA2(t5, dinov, dataLoader2, dataLoader, icplan, "/omega4/models/", 1);
        String save_model_path = "/omega4/models/fluxvae_sprint_b1_t5.model";
        ModelUtils.saveModel(dit, save_model_path);
    }
	
	public static void omega_sprint_b1_clip_train_flux2vae_v() throws Exception {
		String dataPath = "D:\\dataset\\amine\\dalle_flux2vae_latend.bin";

        int batchSize = 24;
        int latendDim = 128;
        int height = 16;
        int width = 16;
        int textEmbedDim = 768;
        int maxContext = 77;
        
        LatendDataset dataLoader = new LatendDataset(dataPath, null, batchSize, latendDim, height, width, maxContext, textEmbedDim, BinDataType.float32);
        
        String vocabPath = "D:\\models\\bpe_tokenizer\\vocab.json";
        String mergesPath = "D:\\models\\bpe_tokenizer\\merges.txt";
        BPETokenizerEN bpe = new BPETokenizerEN(vocabPath, mergesPath, 49406, 49407);
		
        int maxPositionEmbeddingsSize = 77;
        int vocabSize = 49408;
        int headNum = 12;
        int n_layers = 12;
        int intermediateSize = 3072;
        ClipTextModel clip = new ClipTextModel(LossType.MSE, UpdaterType.adamw, headNum, maxContext, vocabSize, textEmbedDim, maxPositionEmbeddingsSize, intermediateSize, n_layers);
        clip.CUDNN = true;
        clip.time = maxContext;
        clip.RUN_MODEL = RunModel.EVAL;
        String clipWeight = "D:\\models\\CLIP-GmP-ViT-L-14\\CLIP-GmP-ViT-L-14.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileBigWeightIterator(clipWeight), clip, "", false);
        
        String labelPath = "D:\\dataset\\labels.json";
		String imgDirPath = "D:\\dataset\\images_224_224\\";
		boolean horizontalFilp = false;
        int imgSize = 224;

        float[] mean = new float[]{0.485f, 0.456f, 0.406f};
        float[] std = new float[]{0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".jpg", null, "en", bpe, maxContext, imgSize, imgSize, batchSize, horizontalFilp, mean, std);
		
		int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int dinov_headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize, dinov_hiddenSize, dinov_headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
		String repa_model_path = "D:\\models\\dionv2-14-b.model";
        ModelUtils.loadModel(dinov, repa_model_path);
		
		int ditHeadNum = 12;
        int latendSize = 16;
        int depth = 12;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT dit = new OmegaDiT(LossType.MSE, UpdaterType.adamw, latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContext, mlpRatio, dinov_hiddenSize, token_drop, path_drop_prob, y_prob);
        dit.CUDNN = true;
//        dit.CUDNN_SDPA = true;
        dit.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(dit.tensorOP);

        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 20, 0.00001f, batchSize, LearnRateUpdate.NONE, false);
        
        optimizer.train_Flux_Sprint_ICPlan_V(clip, dinov, dataLoader2, dataLoader, icplan, "D://models//dit_txt_flux_6m//", 1);
        String save_model_path = "D://models//dit_txt_flux_6m//fluxvae_sprint_b1.model";
        ModelUtils.saveModel(dit, save_model_path);
    }
	
	public static void omega_sprint_b1_clip_train_flux2vae_v_512() throws Exception {
		String dataPath = "/root/gpufree-data/2m/flux2vae_latend_512.bin";

        int batchSize = 8;
        int latendDim = 128;
        int height = 32;
        int width = 32;
        int textEmbedDim = 768;
        int maxContext = 77;
        
        LatendDataset dataLoader = new LatendDataset(dataPath, null, batchSize, latendDim, height, width, maxContext, textEmbedDim, BinDataType.float32);
        
        String vocabPath = "/root/gpufree-data/models/CLIP-GmP-ViT-L-14/vocab.json";
        String mergesPath = "/root/gpufree-data/models/CLIP-GmP-ViT-L-14/merges.txt";
        BPETokenizerEN bpe = new BPETokenizerEN(vocabPath, mergesPath, 49406, 49407);
		
        int maxPositionEmbeddingsSize = 77;
        int vocabSize = 49408;
        int headNum = 12;
        int n_layers = 12;
        int intermediateSize = 3072;
        ClipTextModel clip = new ClipTextModel(LossType.MSE, UpdaterType.adamw, headNum, maxContext, vocabSize, textEmbedDim, maxPositionEmbeddingsSize, intermediateSize, n_layers);
        clip.CUDNN = true;
        clip.time = maxContext;
        clip.RUN_MODEL = RunModel.EVAL;
        String clipWeight = "/root/gpufree-data/models/CLIP-GmP-ViT-L-14/CLIP-GmP-ViT-L-14.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileBigWeightIterator(clipWeight), clip, "", false);
        
        String labelPath = "/root/gpufree-data/2m/metadata_utf8.json";
		String imgDirPath = "/root/gpufree-data/2m/448/";
		boolean horizontalFilp = false;
        int imgSize = 448;

        float[] mean = new float[]{0.485f, 0.456f, 0.406f};
        float[] std = new float[]{0.229f, 0.224f, 0.225f};
        SDImageLoader dataLoader2 = new SDImageLoader(labelPath, imgDirPath, ".png", null, "en", bpe, maxContext, imgSize, imgSize, batchSize, horizontalFilp, mean, std);
		
		int dinov_patchSize = 14;
		int dinov_hiddenSize = 768;
		int dinov_headNum = 12;
		int dinov_depth = 12;
		int dinov_mlpRatio = 4;
		Dinov2 dinov = new Dinov2(LossType.MSE, UpdaterType.adamw, 3, imgSize, imgSize, dinov_patchSize, dinov_hiddenSize, dinov_headNum, dinov_depth, dinov_mlpRatio);
		dinov.CUDNN = true;
		dinov.RUN_MODEL = RunModel.EVAL;
        
        String repa_model_path = "/root/gpufree-data/models/dionv2-14-b-512.model";
        ModelUtils.loadModel(dinov, repa_model_path);
		
		int ditHeadNum = 12;
        int latendSize = 32;
        int depth = 22;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        boolean qkNorm = true;
        
        OmegaDiT dit = new OmegaDiT(LossType.MSE, UpdaterType.adamw, latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContext, mlpRatio, dinov_hiddenSize, token_drop, path_drop_prob, y_prob, qkNorm);
        dit.CUDNN = true;    
        dit.CUDNN_SDPA = true;
        dit.learnRate = 1e-4f;
        
        ICPlan icplan = new ICPlan(dit.tensorOP);

        String model_path = "/root/gpufree-data/omega/flux_sprint_b1_base.model";
        ModelUtils.loadModel(dit, model_path);
        
        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 4, 0.00001f, batchSize, LearnRateUpdate.NONE, false);
        
        optimizer.train_Flux_Sprint_ICPlan_V(clip, dinov, dataLoader2, dataLoader, icplan, "/root/gpufree-data/models/dit_512/", 1);
        String save_model_path = "/root/gpufree-data/models/dit_512/fluxvae_sprint_b1.model";
        ModelUtils.saveModel(dit, save_model_path);
    }
	
	public static void test_omega_t5_cfg_flux2vae_v() throws Exception {
		
        float[] mean = new float[]{0.5f, 0.5f, 0.5f};
        float[] std = new float[]{0.5f, 0.5f, 0.5f};
        
        int imgSize = 512;
        int t5MaxContextLen = 256;
        int batchSize = 2;
        
        /**
         * t5
         */
        String tokenizer_path = "D:\\models\\t5_L\\spiece.model";
		SentencePieceTokenizer tokenizer = new SentencePieceTokenizer(tokenizer_path);
		int voc_size = 32128;
		int num_layers = 24;
		int head_num = 16;
		int t5EmbedDim = 1024;
		int d_ff = 2816;
		T5Encoder t5 = new T5Encoder(LossType.MSE, UpdaterType.adamw, voc_size, num_layers, head_num, t5MaxContextLen, t5EmbedDim, d_ff, false);
		t5.CUDNN = true;
		t5.RUN_MODEL = RunModel.EVAL;
		String t5_model_path = "D:\\models\\t5_L\\t5_encoder.model";
		com.omega.example.transformer.utils.ModelUtils.loadModel(t5, t5_model_path);
		
		/**
		 * vae
		 */
        int latendDim = 32;
        int num_res_blocks = 2;
        int[] ch_mult = new int[]{1, 2, 4, 4};
        int ch = 128;
        Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw, latendDim, imgSize, ch_mult, ch, num_res_blocks);
        vae.CUDNN = true;
        vae.learnRate = 0.001f;
        vae.RUN_MODEL = RunModel.EVAL;
        String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);
        
        /**
         * dit
         */
        int vaeLatendDim = 128;
        int ditHeadNum = 12;
        int latendSize = 32;
        int txt_depth = 2;
        int depth = 22;
        int num_f = 2;
        int num_h = 2;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT_T5 network = new OmegaDiT_T5(LossType.MSE, UpdaterType.adamw, vaeLatendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, txt_depth, depth, num_f, num_h, timeSteps, t5EmbedDim, t5MaxContextLen, mlpRatio, hiddenSize, path_drop_prob, y_prob);
        network.CUDNN = true;
        network.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(network.tensorOP, 50, 0);

        String model_path = "D:\\models\\dit_t5\\flux_sprint_b1_t5_0_70000.model";
        ModelUtils.loadModel(network, model_path);

        Tensor t5Label = new Tensor(batchSize * t5MaxContextLen, 1, 1, 1, true);
    	Tensor mask = new Tensor(batchSize, 1, 1, t5MaxContextLen, true);
    	Tensor attnMask = new Tensor(batchSize, 1, 1, t5MaxContextLen, true);
    	Tensor nullAttnMask = new Tensor(batchSize, 1, 1, t5MaxContextLen, true);
    	
        Tensor t5Input = null;
        Tensor t5Input_ynull = null;
        Tensor t = new Tensor(batchSize, 1, 1, 1, true);

        Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor eps = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor noise2 = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        int theta = 10000;

        Tensor[] cs1d = RoPEKernel.create1DRope(network.maxContextLen, network.headDims, 0, theta);
        Tensor cos1d = cs1d[0];
        Tensor sin1d = cs1d[1];
        
        Tensor[] cs2d = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
        Tensor cos2d = cs2d[0];
        Tensor sin2d = cs2d[1];

        network.RUN_MODEL = RunModel.EVAL;
        String[] labels = new String[40];
        labels[0] = "A cat";
        labels[1] = "a vibrant anime mountain lands";
        labels[2] = "a highly detailed anime landscape,big tree on the water, epic sky,golden grass,detailed";
        labels[3] = "a girl wearning a white dress standing under the apple tree";
        labels[4] = "fruit cream cake";
        labels[5] = "bright red phlox flowers bloom in a garden";
        labels[6] = "the cambridge shoulder bag";
        labels[7] = "A yellow mushroom grows in the forest";
        labels[8] = "a dog";
        labels[9] = "A lovely corgi is taking a walk under the sea";
        labels[10] = "a cat wearing sunglasses";
        labels[11] = "A man with short hair wearing a dark blazer and a patterned scarf is standing in front of a blurred background.";
        labels[12] = "a woman running on a trail";
        labels[13] = "a futuristic city street at night";
        labels[14] = "Half human, half robot, repaired human";
        labels[15] = "Poster of a mechanical cat, techical Schematics viewed from front.";
        labels[16] = "A beautiful girl with golden hair, cool and sunny";
        labels[17] = "future rocket station, intricate details, high resolution, unreal engine, UHD";
        labels[18] = "a car runing on the sand.";
        labels[19] = "Color photo of a corgi made of transparent glass, standing on the riverside in Yosemite National Park.";
        labels[20] = "a highly detailed anime sexy beauty with big breasts.";
        labels[21] = "Full body shot, a French woman, Photography, French Streets background, backlighting, rim light, Fujifilm.";
        labels[22] = "A fox sleeping inside snow";
        labels[23] = "A beautiful girl with hair flowing like a cascading waterfail";
        labels[24] = "Game-Art - An island with different geographical properties and multiple small cities floating in space";
        labels[25] = "A cyberpunk panda is taking a walk on the street";
        labels[26] = "Happy dreamy owl monster sitting on a tree branch, colorful glittering particles, forest background, detailed feathers.";
        labels[27] = "One giant, sharp, metal square mirror in the center of the frame, four young people on the foreground, background sunny palm oil planation, tropical, realistic style, photography, nostalgic, green tone, mysterious, dreamy, bright color.";
        labels[28] = "A real beaver holding a white mug that has exactly three cute cartoon beavers on the side.";
        labels[29] = "Great Wall of China under a Van Gogh-inspired starry sky.";
        labels[30] = "A sunken ship with the large letters VAE visible on the hull.";
        labels[31] = "a photo of a stop sign above a fork";
        labels[32] = "a photo of a frisbee below a horse";
        labels[33] = "a vibrant plant with star-shaped orange flowers blooming amidst lush green leaves. The plant is potted in a terracotta container that sits on a wooden shelf. Around it, other houseplants contribute to a small indoor garden atmosphere.";
        labels[34] = "A luminous metropolis floats serenely beneath the translucent domes of colossal jellyfish, their bioluminescent bellies glowing with the warmth of an inverted urban skyline, drifting through the tranquil depths of an otherworldly ocean.";
        labels[35] = "A photorealistic shot of a spy wearing a red-and-black tactical mask and dark leather gear, riding a motorcycle at high speed through a rainy city street at night. The background is heavily blurred with motion streaks.";
        labels[36] = "A sushi map of the United States, featuring rolls with colorful toppings that correspond to different regions, sits on a polished wooden table adorned with cherry blossom petals, a small bonsai tree, and a traditional Japanese lantern casting warm, ambient light over the scene.";
        labels[37] = "Lindsey Wixson stands confidently in a golden wheat field, donning a wide-brimmed straw hat, bold red sunglasses, and a vibrant red fur-trimmed top, accessorized with a sparkling diamond necklace, embodying summer elegance.";
        labels[38] = "Futuristic women in sleek black suits with illuminated accents stand in a high-tech environment, one wearing a headset with a glowing circular interface, evoking the aesthetic of Tron: Legacy.";
        labels[39] = "Cute chibi character dressed in a vibrant red kimono adorned with golden floral patterns stands gracefully against a warm, circular backdrop, holding a long bamboo stick with a delicate orange flower, symbolizing the festive spirit of Shichi-Go-San.";

        long seed = 123;
        
        for(int i = 0;i<20;i++) {

            loadLabel_offset(tokenizer, t5Label, mask, attnMask, 0, t5MaxContextLen, labels[i * batchSize + 0]);
            loadLabel_offset(tokenizer, t5Label, mask, attnMask, 1, t5MaxContextLen, labels[i * batchSize + 1]);
//            loadLabel_offset(tokenizer, t5Label, mask, attnMask, 2, t5MaxContextLen, labels[i * batchSize + 2]);
//            loadLabel_offset(tokenizer, t5Label, mask, attnMask, 3, t5MaxContextLen, labels[i * batchSize + 3]);
            t5Label.hostToDevice();
            mask.hostToDevice();
            attnMask.hostToDevice();
            t5Input = t5.forward(t5Label, mask);
            
            if(t5Input_ynull == null) {
                t5Input_ynull = Tensor.createGPUTensor(t5Input_ynull, t5Input.number, t5Input.channel, t5Input.height, t5Input.width, true);
                Tensor y_null = network.main.t5Embd.getY_embedding();
                int part_input_size = y_null.dataLength;
                for(int b = 0;b<batchSize * t5MaxContextLen;b++) {
                	network.tensorOP.op.copy_gpu(y_null, t5Input_ynull, part_input_size, 0, 1, b * part_input_size, 1);
                }
                cudaDeviceSynchronize();
            }
            
            for(int it = 0;it<6;it++) {

            	System.out.println("start create test images.");

                GPUOP.getInstance().cudaRandn(noise, seed + i * 5 + it);
                noise.copyGPU(noise2);

                Tensor sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise, t, t5Input, t5Input_ynull, attnMask, nullAttnMask, cos1d, sin1d, cos2d, sin2d, latend, eps, 1.0f);
               
                Tensor result = vae.decode(sample);
                
                JCuda.cudaDeviceSynchronize();
                
                result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

                showImgs("D:\\test\\dit_fluxvae\\omega_t5_mask\\"+i+"_" + it, result, mean, std);

                System.out.println("finish create.");
                
                sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise2, t, t5Input, t5Input_ynull, attnMask, nullAttnMask, cos1d, sin1d, cos2d, sin2d, latend, eps, 2.0f);

                result = vae.decode(sample);
                
                JCuda.cudaDeviceSynchronize();
                
                result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
                
                showImgs("D:\\test\\dit_fluxvae\\omega_t5_mask\\" + i + "_" + it + "_T", result, mean, std);
                
                System.out.println("finish create.");
            }
            
        }
        
	}
	
	public static void test_omega_t5_cfg_flux2vae_repa2_v() throws Exception {
		
	    float[] mean = new float[]{0.5f, 0.5f, 0.5f};
	    float[] std = new float[]{0.5f, 0.5f, 0.5f};
	    
	    int imgSize = 512;
	    int t5MaxContextLen = 256;
	    int batchSize = 2;
	    
	    /**
	     * t5
	     */
	    String tokenizer_path = "D:\\models\\t5_L\\spiece.model";
		SentencePieceTokenizer tokenizer = new SentencePieceTokenizer(tokenizer_path);
		int voc_size = 32128;
		int num_layers = 24;
		int head_num = 16;
		int t5EmbedDim = 1024;
		int d_ff = 2816;
		T5Encoder t5 = new T5Encoder(LossType.MSE, UpdaterType.adamw, voc_size, num_layers, head_num, t5MaxContextLen, t5EmbedDim, d_ff, false);
		t5.CUDNN = true;
		t5.RUN_MODEL = RunModel.EVAL;
		String t5_model_path = "D:\\models\\t5_L\\t5_encoder.model";
		com.omega.example.transformer.utils.ModelUtils.loadModel(t5, t5_model_path);
		
		/**
		 * vae
		 */
	    int latendDim = 32;
	    int num_res_blocks = 2;
	    int[] ch_mult = new int[]{1, 2, 4, 4};
	    int ch = 128;
	    Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw, latendDim, imgSize, ch_mult, ch, num_res_blocks);
	    vae.CUDNN = true;
	    vae.learnRate = 0.001f;
	    vae.RUN_MODEL = RunModel.EVAL;
	    String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
	    ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);
	    
	    /**
	     * dit
	     */
	    int vaeLatendDim = 128;
	    int ditHeadNum = 12;
	    int latendSize = 32;
	    int txt_depth = 2;
	    int depth = 22;
	    int num_f = 2;
	    int num_h = 2;
	    int timeSteps = 1000;
	    int mlpRatio = 4;
	    int patchSize = 1;
	    int hiddenSize = 768;
	    
	    float y_prob = 0.1f;
	    float path_drop_prob = 0.05f;
	    
	    OmegaDiT_T5_VAE_REPA network = new OmegaDiT_T5_VAE_REPA(LossType.MSE, UpdaterType.adamw, vaeLatendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, txt_depth, depth, num_f, num_h, timeSteps, t5EmbedDim, t5MaxContextLen, mlpRatio, hiddenSize, vaeLatendDim, 2, path_drop_prob, y_prob);
	    network.CUDNN = true;
	    network.learnRate = 2e-4f;
	    
	    ICPlan icplan = new ICPlan(network.tensorOP, 50, 0);
	
	    String model_path = "D:\\models\\dit_t5\\flux_sprint_b1_t5_0_70000.model";
	    ModelUtils.loadModel(network, model_path);
	
	    Tensor t5Label = new Tensor(batchSize * t5MaxContextLen, 1, 1, 1, true);
		Tensor mask = new Tensor(batchSize, 1, 1, t5MaxContextLen, true);
		Tensor attnMask = new Tensor(batchSize, 1, 1, t5MaxContextLen, true);
    	Tensor nullAttnMask = new Tensor(batchSize, 1, 1, t5MaxContextLen, true);
	
	    Tensor t5Input = null;
	    Tensor t5Input_ynull = null;
	    Tensor t = new Tensor(batchSize, 1, 1, 1, true);
	
	    Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
	    Tensor latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
	    Tensor eps = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
	    
	    Tensor noise2 = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
	    
	    int theta = 10000;
	
	    Tensor[] cs1d = RoPEKernel.create1DRope(network.maxContextLen, network.headDims, 0, theta);
	    Tensor cos1d = cs1d[0];
	    Tensor sin1d = cs1d[1];
	    
	    Tensor[] cs2d = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
	    Tensor cos2d = cs2d[0];
	    Tensor sin2d = cs2d[1];
	
	    network.RUN_MODEL = RunModel.EVAL;
	    String[] labels = new String[40];
	    labels[0] = "A cat";
	    labels[1] = "a vibrant anime mountain lands";
	    labels[2] = "a highly detailed anime landscape,big tree on the water, epic sky,golden grass,detailed";
	    labels[3] = "a girl wearning a white dress standing under the apple tree";
	    labels[4] = "fruit cream cake";
	    labels[5] = "bright red phlox flowers bloom in a garden";
	    labels[6] = "the cambridge shoulder bag";
	    labels[7] = "A yellow mushroom grows in the forest";
	    labels[8] = "a dog";
	    labels[9] = "A lovely corgi is taking a walk under the sea";
	    labels[10] = "a cat wearing sunglasses";
	    labels[11] = "A man with short hair wearing a dark blazer and a patterned scarf is standing in front of a blurred background.";
	    labels[12] = "a woman running on a trail";
	    labels[13] = "a futuristic city street at night";
	    labels[14] = "Half human, half robot, repaired human";
	    labels[15] = "Poster of a mechanical cat, techical Schematics viewed from front.";
	    labels[16] = "A beautiful girl with golden hair, cool and sunny";
	    labels[17] = "future rocket station, intricate details, high resolution, unreal engine, UHD";
	    labels[18] = "a car runing on the sand.";
	    labels[19] = "Color photo of a corgi made of transparent glass, standing on the riverside in Yosemite National Park.";
	    labels[20] = "a highly detailed anime sexy beauty with big breasts.";
	    labels[21] = "Full body shot, a French woman, Photography, French Streets background, backlighting, rim light, Fujifilm.";
	    labels[22] = "A fox sleeping inside snow";
	    labels[23] = "A beautiful girl with hair flowing like a cascading waterfail";
	    labels[24] = "Game-Art - An island with different geographical properties and multiple small cities floating in space";
	    labels[25] = "A cyberpunk panda is taking a walk on the street";
	    labels[26] = "Happy dreamy owl monster sitting on a tree branch, colorful glittering particles, forest background, detailed feathers.";
	    labels[27] = "One giant, sharp, metal square mirror in the center of the frame, four young people on the foreground, background sunny palm oil planation, tropical, realistic style, photography, nostalgic, green tone, mysterious, dreamy, bright color.";
	    labels[28] = "A real beaver holding a white mug that has exactly three cute cartoon beavers on the side.";
	    labels[29] = "Great Wall of China under a Van Gogh-inspired starry sky.";
	    labels[30] = "A sunken ship with the large letters VAE visible on the hull.";
	    labels[31] = "a photo of a stop sign above a fork";
	    labels[32] = "a photo of a frisbee below a horse";
	    labels[33] = "a vibrant plant with star-shaped orange flowers blooming amidst lush green leaves. The plant is potted in a terracotta container that sits on a wooden shelf. Around it, other houseplants contribute to a small indoor garden atmosphere.";
	    labels[34] = "A luminous metropolis floats serenely beneath the translucent domes of colossal jellyfish, their bioluminescent bellies glowing with the warmth of an inverted urban skyline, drifting through the tranquil depths of an otherworldly ocean.";
	    labels[35] = "A photorealistic shot of a spy wearing a red-and-black tactical mask and dark leather gear, riding a motorcycle at high speed through a rainy city street at night. The background is heavily blurred with motion streaks.";
	    labels[36] = "A sushi map of the United States, featuring rolls with colorful toppings that correspond to different regions, sits on a polished wooden table adorned with cherry blossom petals, a small bonsai tree, and a traditional Japanese lantern casting warm, ambient light over the scene.";
	    labels[37] = "Lindsey Wixson stands confidently in a golden wheat field, donning a wide-brimmed straw hat, bold red sunglasses, and a vibrant red fur-trimmed top, accessorized with a sparkling diamond necklace, embodying summer elegance.";
	    labels[38] = "Futuristic women in sleek black suits with illuminated accents stand in a high-tech environment, one wearing a headset with a glowing circular interface, evoking the aesthetic of Tron: Legacy.";
	    labels[39] = "Cute chibi character dressed in a vibrant red kimono adorned with golden floral patterns stands gracefully against a warm, circular backdrop, holding a long bamboo stick with a delicate orange flower, symbolizing the festive spirit of Shichi-Go-San.";
	
	    long seed = 123;
	    
	    for(int i = 0;i<20;i++) {
	
	        loadLabel_offset(tokenizer, t5Label, mask, attnMask, 0, t5MaxContextLen, labels[i * batchSize + 0]);
	        loadLabel_offset(tokenizer, t5Label, mask, attnMask, 1, t5MaxContextLen, labels[i * batchSize + 1]);
	//        loadLabel_offset(tokenizer, t5Label, mask, attnMask, 2, t5MaxContextLen, labels[i * batchSize + 2]);
	//        loadLabel_offset(tokenizer, t5Label, mask, attnMask, 3, t5MaxContextLen, labels[i * batchSize + 3]);
	        t5Label.hostToDevice();
	        mask.hostToDevice();
	        attnMask.hostToDevice();
	        t5Input = t5.forward(t5Label, mask);
	        
	        if(t5Input_ynull == null) {
	            t5Input_ynull = Tensor.createGPUTensor(t5Input_ynull, t5Input.number, t5Input.channel, t5Input.height, t5Input.width, true);
	            Tensor y_null = network.main.t5Embd.getY_embedding();
	            int part_input_size = y_null.dataLength;
	            for(int b = 0;b<batchSize * t5MaxContextLen;b++) {
	            	network.tensorOP.op.copy_gpu(y_null, t5Input_ynull, part_input_size, 0, 1, b * part_input_size, 1);
	            }
	            cudaDeviceSynchronize();
	        }
	        
	        for(int it = 0;it<6;it++) {
	
	        	System.out.println("start create test images.");
	
	            GPUOP.getInstance().cudaRandn(noise, seed + i * 5 + it);
	            noise.copyGPU(noise2);
	
	            Tensor sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise, t, t5Input, t5Input_ynull, attnMask, nullAttnMask, cos1d, sin1d, cos2d, sin2d, latend, eps, 1.0f);
	           
	            Tensor result = vae.decode(sample);
	            
	            JCuda.cudaDeviceSynchronize();
	            
	            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
	
	            showImgs("D:\\test\\dit_fluxvae\\omega_t5_mask\\"+i+"_" + it, result, mean, std);
	
	            System.out.println("finish create.");
	            
	            sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise2, t, t5Input, t5Input_ynull, attnMask, nullAttnMask, cos1d, sin1d, cos2d, sin2d, latend, eps, 2.0f);
	
	            result = vae.decode(sample);
	            
	            JCuda.cudaDeviceSynchronize();
	            
	            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
	            
	            showImgs("D:\\test\\dit_fluxvae\\omega_t5_mask\\" + i + "_" + it + "_T", result, mean, std);
	            
	            System.out.println("finish create.");
	        }
	        
	    }
	    
	}

	public static void test_omega_sprint_path_drop_cfg_flux2vae() throws Exception {
		String labelPath = "D:\\dataset\\amine\\data.json";
        String imgDirPath = "D:\\dataset\\amine\\256\\";
        boolean horizontalFilp = true;
        int imgSize = 256;
        int maxContextLen = 77;
        int batchSize = 10;
        float[] mean = new float[]{0.5f, 0.5f, 0.5f};
        float[] std = new float[]{0.5f, 0.5f, 0.5f};
        String vocabPath = "D:\\models\\bpe_tokenizer\\vocab.json";
        String mergesPath = "D:\\models\\bpe_tokenizer\\merges.txt";
        BPETokenizerEN bpe = new BPETokenizerEN(vocabPath, mergesPath, 49406, 49407);
        SDImageDataLoaderEN dataLoader = new SDImageDataLoaderEN(bpe, labelPath, imgDirPath, imgSize, imgSize, maxContextLen, batchSize, horizontalFilp, mean, std);
        int maxPositionEmbeddingsSize = 77;
        int vocabSize = 49408;
        int headNum = 12;
        int n_layers = 12;
        int textEmbedDim = 768;
        int intermediateSize = 3072;
        ClipTextModel clip = new ClipTextModel(LossType.MSE, UpdaterType.adamw, headNum, maxContextLen, vocabSize, textEmbedDim, maxPositionEmbeddingsSize, intermediateSize, n_layers);
        clip.CUDNN = true;
        clip.time = maxContextLen;
        clip.RUN_MODEL = RunModel.EVAL;
        String clipWeight = "D:\\models\\CLIP-GmP-ViT-L-14\\CLIP-GmP-ViT-L-14.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileBigWeightIterator(clipWeight), clip, "", false);

        int latendDim = 32;
        int num_res_blocks = 2;
        int[] ch_mult = new int[]{1, 2, 4, 4};
        int ch = 128;
        Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw, latendDim, imgSize, ch_mult, ch, num_res_blocks);
        vae.CUDNN = true;
        vae.learnRate = 0.001f;
        vae.RUN_MODEL = RunModel.EVAL;
        String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);
        
        int vaeLatendDim = 128;
        int ditHeadNum = 12;
        int latendSize = 16;
        int depth = 12;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT network = new OmegaDiT(LossType.MSE, UpdaterType.adamw, vaeLatendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContextLen, mlpRatio, 768, token_drop, path_drop_prob, y_prob);
        network.CUDNN = true;
        network.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(network.tensorOP, 50, 0);
        
//        String model_path = "D:\\models\\dit_txt_flux\\flux_sprint_b1_16.model";
        String model_path = "D:\\models\\dit_txt_flux\\server_models\\flux_sprint_b1_1.model";
        ModelUtils.loadModel(network, model_path);
        
        Tensor label = new Tensor(batchSize * dataLoader.maxContextLen, 1, 1, 1, true);
       
        Tensor condInput = null;
        Tensor condInput_ynull = null;
        Tensor t = new Tensor(batchSize, 1, 1, 1, true);
        
        Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor eps = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor noise2 = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
        Tensor cos = cs[0];
        Tensor sin = cs[1];

        network.RUN_MODEL = RunModel.EVAL;
        String[] labels = new String[batchSize];
        labels[0] = "A cat";
        labels[1] = "a vibrant anime mountain lands";
        labels[2] = "a highly detailed anime landscape,big tree on the water, epic sky,golden grass,detailed";
        labels[3] = "a highly detailed anime sexy beauty with big breasts.";
        labels[4] = "Full body shot, a French woman, Photography, French Streets background, backlighting, rim light, Fujifilm.";
        labels[5] = "bright red phlox flowers bloom in a garden";
        labels[6] = "the cambridge shoulder bag";
        labels[7] = "A yellow mushroom grows in the forest";
        labels[8] = "a dog";
        labels[9] = "A lovely corgi is taking a walk under the sea";
        dataLoader.loadLabel_offset(label, 0, labels[0]);
        dataLoader.loadLabel_offset(label, 1, labels[1]);
        dataLoader.loadLabel_offset(label, 2, labels[2]);
        dataLoader.loadLabel_offset(label, 3, labels[3]);
        dataLoader.loadLabel_offset(label, 4, labels[4]);
        dataLoader.loadLabel_offset(label, 5, labels[5]);
        dataLoader.loadLabel_offset(label, 6, labels[6]);
        dataLoader.loadLabel_offset(label, 7, labels[7]);
        dataLoader.loadLabel_offset(label, 8, labels[8]);
        dataLoader.loadLabel_offset(label, 9, labels[9]);
        condInput = clip.get_full_clip_prompt_embeds(label);
        
        if(condInput_ynull == null) {
        	condInput_ynull = Tensor.createGPUTensor(condInput_ynull, condInput.number, condInput.channel, condInput.height, condInput.width, true);
            Tensor y_null = network.main.labelEmbd.getY_embedding();
            int part_input_size = y_null.dataLength;
            for(int b = 0;b<batchSize;b++) {
            	network.tensorOP.op.copy_gpu(y_null, condInput_ynull, part_input_size, 0, 1, b * part_input_size, 1);
            }
        }
        
        for(int i = 0;i<10;i++) {
        	
        	if(i > 4) {
        		labels[0] = "A cat holding a sign that says hello world";
                labels[1] = "A fox sleeping inside a large tansparent lightbule";
                labels[2] = "A beautiful girl with hair flowing like a cascading waterfail";
                labels[3] = "Shattered blue-and-white porcelain girl's face. fine texture. surreal";
                labels[4] = "Game-Art - An island with different geographical properties and multiple small cities floating in space";
                labels[5] = "A man with short hair wearing a dark blazer and a patterned scarf is standing in front of a blurred background.";
                labels[6] = "A beautiful girl with golden hair, cool and sunny";
                labels[7] = "A Japanese girl walking along a path, surrounded by blooming oriental cherries, pink petals slowly falling down to the ground.";
                labels[8] = "A cyberpunk panda is taking a walk on the street";
                labels[9] = "Happy dreamy owl monster sitting on a tree branch, colorful glittering particles, forest background, detailed feathers.";
                dataLoader.loadLabel_offset(label, 0, labels[0]);
                dataLoader.loadLabel_offset(label, 1, labels[1]);
                dataLoader.loadLabel_offset(label, 2, labels[2]);
                dataLoader.loadLabel_offset(label, 3, labels[3]);
                dataLoader.loadLabel_offset(label, 4, labels[4]);
                dataLoader.loadLabel_offset(label, 5, labels[5]);
                dataLoader.loadLabel_offset(label, 6, labels[6]);
                dataLoader.loadLabel_offset(label, 7, labels[7]);
                dataLoader.loadLabel_offset(label, 8, labels[8]);
                dataLoader.loadLabel_offset(label, 9, labels[9]);
                condInput = clip.get_full_clip_prompt_embeds(label);
        	}
        	
        	System.out.println("start create test images.");

            GPUOP.getInstance().cudaRandn(noise);
            noise.copyGPU(noise2);
            
            Tensor sample = icplan.forward_with_path_drop_cfg_heun_step(network, noise, t, condInput, condInput_ynull, cos, sin, latend, eps, 1.0f);

            Tensor result = vae.decode(sample);
            
            JCuda.cudaDeviceSynchronize();
            
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            OmegaDiTTest.showImgs("D:\\test\\dit_fluxvae\\omega_path_drop_sprint\\" + i, result, mean, std);
            
            System.out.println("finish create.");
            
            sample = icplan.forward_with_path_drop_cfg_heun_step(network, noise2, t, condInput, condInput_ynull, cos, sin, latend, eps, 2.5f);

            result = vae.decode(sample);
            
            JCuda.cudaDeviceSynchronize();
            
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            OmegaDiTTest.showImgs("D:\\test\\dit_fluxvae\\omega_path_drop_sprint\\" + i + "_T", result, mean, std);
            
            System.out.println("finish create.");
        }
        
	}
	
	public static void test_omega_sprint_path_drop_cfg_flux2vae_v() throws Exception {
		String labelPath = "D:\\dataset\\amine\\data.json";
        String imgDirPath = "D:\\dataset\\amine\\256\\";
        boolean horizontalFilp = true;
        int imgSize = 256;
        int maxContextLen = 77;
        int batchSize = 10;
        float[] mean = new float[]{0.5f, 0.5f, 0.5f};
        float[] std = new float[]{0.5f, 0.5f, 0.5f};
        String vocabPath = "D:\\models\\bpe_tokenizer\\vocab.json";
        String mergesPath = "D:\\models\\bpe_tokenizer\\merges.txt";
        BPETokenizerEN bpe = new BPETokenizerEN(vocabPath, mergesPath, 49406, 49407);
        SDImageDataLoaderEN dataLoader = new SDImageDataLoaderEN(bpe, labelPath, imgDirPath, imgSize, imgSize, maxContextLen, batchSize, horizontalFilp, mean, std);
        int maxPositionEmbeddingsSize = 77;
        int vocabSize = 49408;
        int headNum = 12;
        int n_layers = 12;
        int textEmbedDim = 768;
        int intermediateSize = 3072;
        ClipTextModel clip = new ClipTextModel(LossType.MSE, UpdaterType.adamw, headNum, maxContextLen, vocabSize, textEmbedDim, maxPositionEmbeddingsSize, intermediateSize, n_layers);
        clip.CUDNN = true;
        clip.time = maxContextLen;
        clip.RUN_MODEL = RunModel.EVAL;
        String clipWeight = "D:\\models\\CLIP-GmP-ViT-L-14\\CLIP-GmP-ViT-L-14.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileBigWeightIterator(clipWeight), clip, "", false);

        int latendDim = 32;
        int num_res_blocks = 2;
        int[] ch_mult = new int[]{1, 2, 4, 4};
        int ch = 128;
        Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw, latendDim, imgSize, ch_mult, ch, num_res_blocks);
        vae.CUDNN = true;
        vae.learnRate = 0.001f;
        vae.RUN_MODEL = RunModel.EVAL;
        String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);
        
        int vaeLatendDim = 128;
        int ditHeadNum = 12;
        int latendSize = 16;
        int depth = 12;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT network = new OmegaDiT(LossType.MSE, UpdaterType.adamw, vaeLatendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContextLen, mlpRatio, 768, token_drop, path_drop_prob, y_prob);
        network.CUDNN = true;
        network.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(network.tensorOP, 50, 0);
        
        String model_path = "D:\\models\\dit_6m\\256\\flux_sprint_b1_0.model";
//        String model_path = "D:\\models\\dit_txt_flux\\256\\flux_sprint_b1_base.model";
        ModelUtils.loadModel(network, model_path);
        
        Tensor label = new Tensor(batchSize * dataLoader.maxContextLen, 1, 1, 1, true);
       
        Tensor condInput = null;
        Tensor condInput_ynull = null;
        Tensor t = new Tensor(batchSize, 1, 1, 1, true);
        
        Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor eps = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor noise2 = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
        Tensor cos = cs[0];
        Tensor sin = cs[1];

        network.RUN_MODEL = RunModel.EVAL;
        String[] labels = new String[batchSize];
        labels[0] = "A cat";
        labels[1] = "a vibrant anime mountain lands";
        labels[2] = "a highly detailed anime landscape,big tree on the water, epic sky,golden grass,detailed";
        labels[3] = "a highly detailed anime sexy beauty with big breasts. anime illustration";
        labels[4] = "A blackboard sign that says OPEN LATE above stacked books.";
        labels[5] = "bright red phlox flowers bloom in a garden";
        labels[6] = "the cambridge shoulder bag";
        labels[7] = "A small friendly robot in a bright research lab holding a white sign that says exactly Omega in bold black letters. No other readable text.";
        labels[8] = "a dog";
        labels[9] = "A sunken ship with the large letters VAE visible on the hull.";
        dataLoader.loadLabel_offset(label, 0, labels[0]);
        dataLoader.loadLabel_offset(label, 1, labels[1]);
        dataLoader.loadLabel_offset(label, 2, labels[2]);
        dataLoader.loadLabel_offset(label, 3, labels[3]);
        dataLoader.loadLabel_offset(label, 4, labels[4]);
        dataLoader.loadLabel_offset(label, 5, labels[5]);
        dataLoader.loadLabel_offset(label, 6, labels[6]);
        dataLoader.loadLabel_offset(label, 7, labels[7]);
        dataLoader.loadLabel_offset(label, 8, labels[8]);
        dataLoader.loadLabel_offset(label, 9, labels[9]);
        condInput = clip.get_full_clip_prompt_embeds(label);

        if(condInput_ynull == null) {
        	condInput_ynull = Tensor.createGPUTensor(condInput_ynull, condInput.number, condInput.channel, condInput.height, condInput.width, true);
            Tensor y_null = network.main.labelEmbd.getY_embedding();
            int part_input_size = y_null.dataLength;
            for(int b = 0;b<batchSize;b++) {
            	network.tensorOP.op.copy_gpu(y_null, condInput_ynull, part_input_size, 0, 1, b * part_input_size, 1);
            }
        }
        
        for(int i = 0;i<10;i++) {
        	
        	if(i > 4) {
        		labels[0] = "A cat holding a sign that says hello world";
                labels[1] = "A fox sleeping inside a large tansparent lightbule";
                labels[2] = "A beautiful girl with hair flowing like a cascading waterfail";
                labels[3] = "Shattered blue-and-white porcelain girl's face. fine texture. surreal";
                labels[4] = "Game-Art - An island with different geographical properties and multiple small cities floating in space";
                labels[5] = "Poster of a mechanical cat, techical Schematics viewed from front.";
                labels[6] = "A beautiful girl with golden hair, cool and sunny";
                labels[7] = "realistic photo A Japanese girl walking along a path, surrounded by blooming oriental cherries, pink petals slowly falling down to the ground.";
                labels[8] = "A cyberpunk panda is taking a walk on the street";
                labels[9] = "Happy dreamy owl monster sitting on a tree branch, colorful glittering particles, forest background, detailed feathers.";
                dataLoader.loadLabel_offset(label, 0, labels[0]);
                dataLoader.loadLabel_offset(label, 1, labels[1]);
                dataLoader.loadLabel_offset(label, 2, labels[2]);
                dataLoader.loadLabel_offset(label, 3, labels[3]);
                dataLoader.loadLabel_offset(label, 4, labels[4]);
                dataLoader.loadLabel_offset(label, 5, labels[5]);
                dataLoader.loadLabel_offset(label, 6, labels[6]);
                dataLoader.loadLabel_offset(label, 7, labels[7]);
                dataLoader.loadLabel_offset(label, 8, labels[8]);
                dataLoader.loadLabel_offset(label, 9, labels[9]);
                condInput = clip.get_full_clip_prompt_embeds(label);
        	}
        	
        	System.out.println("start create test images.");

            GPUOP.getInstance().cudaRandn(noise, 123+i);
            noise.copyGPU(noise2);
            
            Tensor sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise, t, condInput, condInput_ynull, cos, sin, latend, eps, 1.0f);

            Tensor result = vae.decode(sample);
            
            JCuda.cudaDeviceSynchronize();
            
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            OmegaDiTTest.showImgs("D:\\test\\dit_fluxvae\\omega_path_drop_sprint_6m\\" + i, result, mean, std);
            
            System.out.println("finish create.");
            
            sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise2, t, condInput, condInput_ynull, cos, sin, latend, eps, 3.0f);

            result = vae.decode(sample);
            
            JCuda.cudaDeviceSynchronize();
            
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            OmegaDiTTest.showImgs("D:\\test\\dit_fluxvae\\omega_path_drop_sprint_6m\\" + i + "_T", result, mean, std);
            
            System.out.println("finish create.");
        }
        
	}
	
	public static void test_omega_sprint_path_drop_cfg_flux2vae_v_512() throws Exception {
		int imgSize = 512;
        int maxContextLen = 77;
        int batchSize = 4;
        float[] mean = new float[]{0.5f, 0.5f, 0.5f};
        float[] std = new float[]{0.5f, 0.5f, 0.5f};
        String vocabPath = "D:\\models\\bpe_tokenizer\\vocab.json";
        String mergesPath = "D:\\models\\bpe_tokenizer\\merges.txt";
        BPETokenizerEN bpe = new BPETokenizerEN(vocabPath, mergesPath, 49406, 49407);

        int maxPositionEmbeddingsSize = 77;
        int vocabSize = 49408;
        int headNum = 12;
        int n_layers = 12;
        int textEmbedDim = 768;
        int intermediateSize = 3072;
        ClipTextModel clip = new ClipTextModel(LossType.MSE, UpdaterType.adamw, headNum, maxContextLen, vocabSize, textEmbedDim, maxPositionEmbeddingsSize, intermediateSize, n_layers);
        clip.CUDNN = true;
        clip.time = maxContextLen;
        clip.RUN_MODEL = RunModel.EVAL;
        String clipWeight = "D:\\models\\CLIP-GmP-ViT-L-14\\CLIP-GmP-ViT-L-14.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileBigWeightIterator(clipWeight), clip, "", false);

        int latendDim = 32;
        int num_res_blocks = 2;
        int[] ch_mult = new int[]{1, 2, 4, 4};
        int ch = 128;
        Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw, latendDim, imgSize, ch_mult, ch, num_res_blocks);
        vae.CUDNN = true;
        vae.learnRate = 0.001f;
        vae.RUN_MODEL = RunModel.EVAL;
        String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);
        
        int vaeLatendDim = 128;
        int ditHeadNum = 12;
        int latendSize = 32;
        int depth = 12;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT network = new OmegaDiT(LossType.MSE, UpdaterType.adamw, vaeLatendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContextLen, mlpRatio, 768, token_drop, path_drop_prob, y_prob);
        network.CUDNN = true;
        network.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(network.tensorOP, 50, 0);
        
        String model_path = "D:\\models\\dit_txt_flux\\256\\fluxvae_sprint_b1.model";
//        String model_path = "D:\\models\\dit_txt_flux\\server_v_models\\flux_sprint_b1_1_0.model";
        ModelUtils.loadModel(network, model_path);
        
        Tensor label = new Tensor(batchSize * maxContextLen, 1, 1, 1, true);
       
        Tensor condInput = null;
        Tensor condInput_ynull = null;
        Tensor t = new Tensor(batchSize, 1, 1, 1, true);
        
        Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor eps = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor noise2 = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
        Tensor cos = cs[0];
        Tensor sin = cs[1];

        network.RUN_MODEL = RunModel.EVAL;
        String[] labels = new String[28];
        labels[0] = "A cat";
        labels[1] = "a vibrant anime mountain lands";
        labels[2] = "a highly detailed anime landscape, big tree on the water, epic sky, golden grass, detailed";
        labels[3] = "a girl wearning a white dress standing under the apple tree";
        labels[4] = "fruit cream cake";
        labels[5] = "bright red phlox flowers bloom in a garden";
        labels[6] = "the cambridge shoulder bag";
        labels[7] = "A yellow mushroom grows in the forest";
        labels[8] = "a dog";
        labels[9] = "A lovely corgi is taking a walk under the sea";
        labels[10] = "a cat wearing sunglasses";
        labels[11] = "A man with short hair wearing a dark blazer and a patterned scarf is standing in front of a blurred background.";
        labels[12] = "a small boat on a lake at sunset";
        labels[13] = "a futuristic city street at night";
        labels[14] = "Half human, half robot, repaired human";
        labels[15] = "Poster of a mechanical cat, techical Schematics viewed from front.";
        labels[16] = "A beautiful girl with golden hair, cool and sunny";
        labels[17] = "future rocket station, intricate details, high resolution, unreal engine, UHD";
        labels[18] = "a car runing on the sand.";
        labels[19] = "Color photo of a corgi made of transparent glass, standing on the riverside in Yosemite National Park.";
        labels[20] = "a highly detailed anime sexy beauty with big breasts.";
        labels[21] = "Full body shot, a French woman, Photography, French Streets background, backlighting, rim light, Fujifilm.";
        labels[22] = "A fox sleeping inside snow";
        labels[23] = "A beautiful girl with hair flowing like a cascading waterfail";
        labels[24] = "Game-Art - An island with different geographical properties and multiple small cities floating in space";
        labels[25] = "A cyberpunk panda is taking a walk on the street";
        labels[26] = "Happy dreamy owl monster sitting on a tree branch, colorful glittering particles, forest background, detailed feathers.";
        labels[27] = "One giant, sharp, metal square mirror in the center of the frame, four young people on the foreground, background sunny palm oil planation, tropical, realistic style, photography, nostalgic, green tone, mysterious, dreamy, bright color.";
        
        long seed = 123;
        
        for(int i = 0;i<7;i++) {
			loadLabel_offset(bpe, label, 0, maxContextLen, labels[i * batchSize + 0]);
			loadLabel_offset(bpe, label, 1, maxContextLen, labels[i * batchSize + 1]);
			loadLabel_offset(bpe, label, 2, maxContextLen, labels[i * batchSize + 2]);
			loadLabel_offset(bpe, label, 3, maxContextLen, labels[i * batchSize + 3]);
            condInput = clip.get_full_clip_prompt_embeds(label);

            if(condInput_ynull == null) {
            	condInput_ynull = Tensor.createGPUTensor(condInput_ynull, condInput.number, condInput.channel, condInput.height, condInput.width, true);
                Tensor y_null = network.main.labelEmbd.getY_embedding();
                int part_input_size = y_null.dataLength;
                for(int b = 0;b<batchSize;b++) {
                	network.tensorOP.op.copy_gpu(y_null, condInput_ynull, part_input_size, 0, 1, b * part_input_size, 1);
                }
            }
            
        	for(int it = 0;it<5;it++) {
            	
            	System.out.println("start create test images.");

                GPUOP.getInstance().cudaRandn(noise, seed + i * 5 + it);
                noise.copyGPU(noise2);
                
                Tensor sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise, t, condInput, condInput_ynull, cos, sin, latend, eps, 1.0f);

                Tensor result = vae.decode(sample);
                
                JCuda.cudaDeviceSynchronize();
                
                result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

                showImgs("D:\\test\\dit_fluxvae\\flux_path_drop_sprint_512_3\\"+i+"_" + it, result, mean, std);
                
                System.out.println("finish create.");
                
                sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise2, t, condInput, condInput_ynull, cos, sin, latend, eps, 2.2f);

                result = vae.decode(sample);
                
                JCuda.cudaDeviceSynchronize();
                
                result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

                showImgs("D:\\test\\dit_fluxvae\\flux_path_drop_sprint_512_3\\"+i+"_" + it + "_T", result, mean, std);
                
                System.out.println("finish create.");
            }
        	
        }
        
	}
	
	public static void test_omega_sprint_path_drop_cfg_flux2vae_v_512_df() throws Exception {
		int imgSize = 512;
        int maxContextLen = 77;
        int batchSize = 4;
        float[] mean = new float[]{0.5f, 0.5f, 0.5f};
        float[] std = new float[]{0.5f, 0.5f, 0.5f};
        String vocabPath = "D:\\models\\bpe_tokenizer\\vocab.json";
        String mergesPath = "D:\\models\\bpe_tokenizer\\merges.txt";
        BPETokenizerEN bpe = new BPETokenizerEN(vocabPath, mergesPath, 49406, 49407);

        int maxPositionEmbeddingsSize = 77;
        int vocabSize = 49408;
        int headNum = 12;
        int n_layers = 12;
        int textEmbedDim = 768;
        int intermediateSize = 3072;
        ClipTextModel clip = new ClipTextModel(LossType.MSE, UpdaterType.adamw, headNum, maxContextLen, vocabSize, textEmbedDim, maxPositionEmbeddingsSize, intermediateSize, n_layers);
        clip.CUDNN = true;
        clip.time = maxContextLen;
        clip.RUN_MODEL = RunModel.EVAL;
        String clipWeight = "D:\\models\\CLIP-GmP-ViT-L-14\\CLIP-GmP-ViT-L-14.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileBigWeightIterator(clipWeight), clip, "", false);

        int latendDim = 32;
        int num_res_blocks = 2;
        int[] ch_mult = new int[]{1, 2, 4, 4};
        int ch = 128;
        Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw, latendDim, imgSize, ch_mult, ch, num_res_blocks);
        vae.CUDNN = true;
        vae.learnRate = 0.001f;
        vae.RUN_MODEL = RunModel.EVAL;
        String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);
        
        int vaeLatendDim = 128;
        int ditHeadNum = 12;
        int latendSize = 32;
        int depth = 22;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        float y_prob = 0.1f;
        
        OmegaDiT_DINO_FORCING network = new OmegaDiT_DINO_FORCING(LossType.MSE, UpdaterType.adamw,
        		vaeLatendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContextLen, mlpRatio,
                768, y_prob, true);
        network.CUDNN = true;
        network.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(network.tensorOP, 50, 0);
        
        String model_path = "D:\\models\\dit_txt_flux\\256\\fluxvae_sprint_b1.model";
//        String model_path = "D:\\models\\dit_txt_flux\\server_v_models\\flux_sprint_b1_1_0.model";
        ModelUtils.loadModel(network, model_path);
        
        Tensor label = new Tensor(batchSize * maxContextLen, 1, 1, 1, true);
       
        Tensor condInput = null;
        Tensor condInput_ynull = null;
        Tensor t = new Tensor(batchSize, 1, 1, 1, true);
        
        Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor eps = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor noise2 = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        int dinoTokens = network.time;
        Tensor condDinoCondition = new Tensor(batchSize * dinoTokens, 1, 1, 768, true);
        Tensor nullDinoCondition = new Tensor(batchSize * dinoTokens, 1, 1, 768, true);
        
        Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
        Tensor cos = cs[0];
        Tensor sin = cs[1];

        network.RUN_MODEL = RunModel.EVAL;
        String[] labels = new String[28];
        labels[0] = "A cat";
        labels[1] = "a vibrant anime mountain lands";
        labels[2] = "a highly detailed anime landscape, big tree on the water, epic sky, golden grass, detailed";
        labels[3] = "a girl wearning a white dress standing under the apple tree";
        labels[4] = "fruit cream cake";
        labels[5] = "bright red phlox flowers bloom in a garden";
        labels[6] = "the cambridge shoulder bag";
        labels[7] = "A yellow mushroom grows in the forest";
        labels[8] = "a dog";
        labels[9] = "A lovely corgi is taking a walk under the sea";
        labels[10] = "a cat wearing sunglasses";
        labels[11] = "A man with short hair wearing a dark blazer and a patterned scarf is standing in front of a blurred background.";
        labels[12] = "a small boat on a lake at sunset";
        labels[13] = "a futuristic city street at night";
        labels[14] = "Half human, half robot, repaired human";
        labels[15] = "Poster of a mechanical cat, techical Schematics viewed from front.";
        labels[16] = "A beautiful girl with golden hair, cool and sunny";
        labels[17] = "future rocket station, intricate details, high resolution, unreal engine, UHD";
        labels[18] = "a car runing on the sand.";
        labels[19] = "Color photo of a corgi made of transparent glass, standing on the riverside in Yosemite National Park.";
        labels[20] = "a highly detailed anime sexy beauty with big breasts.";
        labels[21] = "Full body shot, a French woman, Photography, French Streets background, backlighting, rim light, Fujifilm.";
        labels[22] = "A fox sleeping inside snow";
        labels[23] = "A beautiful girl with hair flowing like a cascading waterfail";
        labels[24] = "Game-Art - An island with different geographical properties and multiple small cities floating in space";
        labels[25] = "A cyberpunk panda is taking a walk on the street";
        labels[26] = "Happy dreamy owl monster sitting on a tree branch, colorful glittering particles, forest background, detailed feathers.";
        labels[27] = "One giant, sharp, metal square mirror in the center of the frame, four young people on the foreground, background sunny palm oil planation, tropical, realistic style, photography, nostalgic, green tone, mysterious, dreamy, bright color.";
        
        long seed = 123;
        
        for(int i = 0;i<7;i++) {
			loadLabel_offset(bpe, label, 0, maxContextLen, labels[i * batchSize + 0]);
			loadLabel_offset(bpe, label, 1, maxContextLen, labels[i * batchSize + 1]);
			loadLabel_offset(bpe, label, 2, maxContextLen, labels[i * batchSize + 2]);
			loadLabel_offset(bpe, label, 3, maxContextLen, labels[i * batchSize + 3]);
            condInput = clip.get_full_clip_prompt_embeds(label);

            if(condInput_ynull == null) {
            	condInput_ynull = Tensor.createGPUTensor(condInput_ynull, condInput.number, condInput.channel, condInput.height, condInput.width, true);
                Tensor y_null = network.dfMain.labelEmbd.getY_embedding();
                int part_input_size = y_null.dataLength;
                for(int b = 0;b<batchSize;b++) {
                	network.tensorOP.op.copy_gpu(y_null, condInput_ynull, part_input_size, 0, 1, b * part_input_size, 1);
                }
            }
            
        	for(int it = 0;it<5;it++) {
            	
            	System.out.println("start create test images.");

                GPUOP.getInstance().cudaRandn(noise, seed + i * 5 + it);
                noise.copyGPU(noise2);
                
                Tensor sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise, t, condInput, condInput_ynull, condDinoCondition, nullDinoCondition, cos, sin, latend, eps, 1.0f);

                Tensor result = vae.decode(sample);
                
                JCuda.cudaDeviceSynchronize();
                
                result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

                showImgs("D:\\test\\dit_fluxvae\\flux_path_drop_sprint_512_5\\"+i+"_" + it, result, mean, std);
                
                System.out.println("finish create.");
                
                sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise2, t, condInput, condInput_ynull, condDinoCondition, nullDinoCondition, cos, sin, latend, eps, 2.2f);

                result = vae.decode(sample);
                
                JCuda.cudaDeviceSynchronize();
                
                result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

                showImgs("D:\\test\\dit_fluxvae\\flux_path_drop_sprint_512_5\\"+i+"_" + it + "_T", result, mean, std);
                
                System.out.println("finish create.");
            }
        	
        }
        
	}

	public static void test_omega_sprint_path_drop_cfg_flux2vae_v_512_df_sprint() throws Exception {
		int imgSize = 512;
        int maxContextLen = 77;
        int batchSize = 4;
        float[] mean = new float[]{0.5f, 0.5f, 0.5f};
        float[] std = new float[]{0.5f, 0.5f, 0.5f};
        String vocabPath = "D:\\models\\bpe_tokenizer\\vocab.json";
        String mergesPath = "D:\\models\\bpe_tokenizer\\merges.txt";
        BPETokenizerEN bpe = new BPETokenizerEN(vocabPath, mergesPath, 49406, 49407);

        int maxPositionEmbeddingsSize = 77;
        int vocabSize = 49408;
        int headNum = 12;
        int nLayers = 12;
        int textEmbedDim = 768;
        int intermediateSize = 3072;
        ClipTextModel clip = new ClipTextModel(LossType.MSE, UpdaterType.adamw,
                headNum, maxContextLen, vocabSize, textEmbedDim,
                maxPositionEmbeddingsSize, intermediateSize, nLayers);
        clip.CUDNN = true;
        clip.time = maxContextLen;
        clip.RUN_MODEL = RunModel.EVAL;
        String clipWeight = "D:\\models\\CLIP-GmP-ViT-L-14\\CLIP-GmP-ViT-L-14.json";
        ModeLoaderlUtils.loadWeight(
                LagJsonReader.readJsonFileBigWeightIterator(clipWeight),
                clip, "", false);

        int latentDim = 32;
        int numResBlocks = 2;
        int[] chMult = new int[]{1, 2, 4, 4};
        int ch = 128;
        Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw,
                latentDim, imgSize, chMult, ch, numResBlocks);
        vae.CUDNN = true;
        vae.RUN_MODEL = RunModel.EVAL;
        String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
        ModeLoaderlUtils.loadWeight(
                LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);

        int vaeLatentDim = 128;
        int ditHeadNum = 12;
        int latentSize = 32;
        int depth = 22;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        int dinoDim = 768;
        float yDropProb = 0.1f;
        float pathDropProb = 0.05f;
        boolean qkNorm = true;

        OmegaDiT_DINO_FORCING_SPRINT network =
                new OmegaDiT_DINO_FORCING_SPRINT(
                        LossType.MSE, UpdaterType.adamw,
                        vaeLatentDim, latentSize, latentSize, patchSize,
                        hiddenSize, ditHeadNum, depth, timeSteps,
                        textEmbedDim, maxContextLen, mlpRatio, dinoDim,
                        yDropProb, pathDropProb, qkNorm, 2048, 0.1f);
        network.CUDNN = true;
        network.CUDNN_SDPA = true;
        network.RUN_MODEL = RunModel.EVAL;

        String modelPath = "D:\\models\\dit_txt_flux\\dino_forcing_fusion\\fluxvae_sprint_b1_dino_forcing.model";
        ModelUtils.loadModel(network, modelPath);

        int samplePoints = 50;
        DinoForcingSprintSampler sampler =
                new DinoForcingSprintSampler(samplePoints);

        Tensor label = new Tensor(batchSize * maxContextLen, 1, 1, 1, true);
        Tensor nullContext = null;
        Tensor t = new Tensor(batchSize, 1, 1, 1, true);
        Tensor noise = new Tensor(batchSize, network.inChannel,
                network.height, network.width, true);
        Tensor noiseCfg = new Tensor(batchSize, network.inChannel,
                network.height, network.width, true);
        Tensor eps = new Tensor(batchSize, network.inChannel,
                network.height, network.width, true);
        Tensor eps2 = new Tensor(batchSize, network.inChannel,
                network.height, network.width, true);

        int dinoTokens = network.time;
        Tensor condDinoCondition = new Tensor(batchSize * dinoTokens,
                1, 1, network.getZDim(), true);
        Tensor nullDinoCondition = new Tensor(batchSize * dinoTokens,
                1, 1, network.getZDim(), true);

        Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time,
                network.hiddenSize, network.headNum);
        Tensor cos = cs[0];
        Tensor sin = cs[1];

        String[] labels = new String[]{
                "A cat",
                "a vibrant anime mountain lands",
                "a highly detailed anime landscape, big tree on the water, epic sky, golden grass, detailed",
                "a girl wearning a white dress standing under the apple tree",
                "fruit cream cake",
                "bright red phlox flowers bloom in a garden",
                "the cambridge shoulder bag",
                "A yellow mushroom grows in the forest",
                "a dog",
                "A lovely corgi is taking a walk under the sea",
                "a cat wearing sunglasses",
                "A man with short hair wearing a dark blazer and a patterned scarf is standing in front of a blurred background.",
                "a small boat on a lake at sunset",
                "a futuristic city street at night",
                "Half human, half robot, repaired human",
                "Poster of a mechanical cat, techical Schematics viewed from front.",
                "A beautiful girl with golden hair, cool and sunny",
                "future rocket station, intricate details, high resolution, unreal engine, UHD",
                "a car runing on the sand.",
                "Color photo of a corgi made of transparent glass, standing on the riverside in Yosemite National Park.",
                "a highly detailed anime sexy beauty with big breasts.",
                "Full body shot, a French woman, Photography, French Streets background, backlighting, rim light, Fujifilm.",
                "A fox sleeping inside snow",
                "A beautiful girl with hair flowing like a cascading waterfail",
                "Game-Art - An island with different geographical properties and multiple small cities floating in space",
                "A cyberpunk panda is taking a walk on the street",
                "Happy dreamy owl monster sitting on a tree branch, colorful glittering particles, forest background, detailed feathers.",
                "One giant, sharp, metal square mirror in the center of the frame, four young people on the foreground, background sunny palm oil planation, tropical, realistic style, photography, nostalgic, green tone, mysterious, dreamy, bright color."
        };

        long seed = 123L;
        String outputPath = "D:\\test\\dit_fluxvae\\flux_path_drop_dino_forcing_sprint_512\\";

        for (int i = 0; i < labels.length / batchSize; i++) {
            for (int b = 0; b < batchSize; b++) {
                loadLabel_offset(bpe, label, b, maxContextLen,
                        labels[i * batchSize + b]);
            }
            Tensor context = clip.get_full_clip_prompt_embeds(label);

            if (nullContext == null) {
                nullContext = Tensor.createGPUTensor(nullContext,
                        context.number, context.channel, context.height,
                        context.width, true);
                Tensor yNull = network.dfMain.labelEmbd.getY_embedding();
                int contextSize = yNull.dataLength;
                for (int b = 0; b < batchSize; b++) {
                    network.tensorOP.op.copy_gpu(yNull, nullContext,
                            contextSize, 0, 1, b * contextSize, 1);
                }
            }

            for (int it = 0; it < 5; it++) {
                System.out.println("start create DINO Forcing Sprint images.");
                GPUOP.getInstance().cudaRandn(noise, seed + i * 5L + it);
                noise.copyGPU(noiseCfg);

                Tensor sample = sampler.sampleHeun(network, noise, t,
                        context, nullContext, condDinoCondition,
                        nullDinoCondition, cos, sin, eps, eps2, 1.0f);
                Tensor result = vae.decode(sample);
                JCuda.cudaDeviceSynchronize();
                result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
                showImgs(outputPath + i + "_" + it, result, mean, std);

                sample = sampler.sampleHeun(network, noiseCfg, t,
                        context, nullContext, condDinoCondition,
                        nullDinoCondition, cos, sin, eps, eps2, 2.0f);
                result = vae.decode(sample);
                JCuda.cudaDeviceSynchronize();
                result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
                showImgs(outputPath + i + "_" + it + "_T",
                        result, mean, std);
                System.out.println("finish create DINO Forcing Sprint images.");
            }
        }
	}
	
	public static void test_omega_l_pd_cfg_flux2vae_v() throws Exception {
		String labelPath = "D:\\dataset\\amine\\data.json";
        String imgDirPath = "D:\\dataset\\amine\\256\\";
        boolean horizontalFilp = true;
        int imgSize = 256;
        int maxContextLen = 77;
        int batchSize = 10;
        float[] mean = new float[]{0.5f, 0.5f, 0.5f};
        float[] std = new float[]{0.5f, 0.5f, 0.5f};
        String vocabPath = "D:\\models\\bpe_tokenizer\\vocab.json";
        String mergesPath = "D:\\models\\bpe_tokenizer\\merges.txt";
        BPETokenizerEN bpe = new BPETokenizerEN(vocabPath, mergesPath, 49406, 49407);
        SDImageDataLoaderEN dataLoader = new SDImageDataLoaderEN(bpe, labelPath, imgDirPath, imgSize, imgSize, maxContextLen, batchSize, horizontalFilp, mean, std);
        int maxPositionEmbeddingsSize = 77;
        int vocabSize = 49408;
        int headNum = 12;
        int n_layers = 12;
        int textEmbedDim = 768;
        int intermediateSize = 3072;
        ClipTextModel clip = new ClipTextModel(LossType.MSE, UpdaterType.adamw, headNum, maxContextLen, vocabSize, textEmbedDim, maxPositionEmbeddingsSize, intermediateSize, n_layers);
        clip.CUDNN = true;
        clip.time = maxContextLen;
        clip.RUN_MODEL = RunModel.EVAL;
        String clipWeight = "D:\\models\\CLIP-GmP-ViT-L-14\\CLIP-GmP-ViT-L-14.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileBigWeightIterator(clipWeight), clip, "", false);

        int latendDim = 32;
        int num_res_blocks = 2;
        int[] ch_mult = new int[]{1, 2, 4, 4};
        int ch = 128;
        Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw, latendDim, imgSize, ch_mult, ch, num_res_blocks);
        vae.CUDNN = true;
        vae.learnRate = 0.001f;
        vae.RUN_MODEL = RunModel.EVAL;
        String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);
        
        int vaeLatendDim = 128;
        int ditHeadNum = 12;
        int latendSize = 16;
        int depth = 20;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT network = new OmegaDiT(LossType.MSE, UpdaterType.adamw, vaeLatendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, 4, 4, timeSteps, textEmbedDim, maxContextLen, mlpRatio, 768, token_drop, path_drop_prob, y_prob, true);
        network.CUDNN = true;
        network.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(network.tensorOP, 50, 0);
        
        String model_path = "D:\\models\\dit_6m\\256\\flux_sprint_b1_1.model";
//        String model_path = "D:\\models\\dit_txt_flux\\256\\flux_sprint_b1_base.model";
        ModelUtils.loadModel(network, model_path);
        
        Tensor label = new Tensor(batchSize * dataLoader.maxContextLen, 1, 1, 1, true);
       
        Tensor condInput = null;
        Tensor condInput_ynull = null;
        Tensor t = new Tensor(batchSize, 1, 1, 1, true);
        
        Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor eps = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor noise2 = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
        Tensor cos = cs[0];
        Tensor sin = cs[1];

        network.RUN_MODEL = RunModel.EVAL;
        String[] labels = new String[batchSize];
        labels[0] = "A cat";
        labels[1] = "a vibrant anime mountain lands";
        labels[2] = "a highly detailed anime landscape,big tree on the water, epic sky,golden grass,detailed";
        labels[3] = "a highly detailed anime sexy beauty with big breasts. anime illustration";
        labels[4] = "A blackboard sign that says OPEN LATE above stacked books.";
        labels[5] = "bright red phlox flowers bloom in a garden";
        labels[6] = "the cambridge shoulder bag";
        labels[7] = "A small friendly robot in a bright research lab holding a white sign that says exactly Omega in bold black letters. No other readable text.";
        labels[8] = "a dog";
        labels[9] = "A sunken ship with the large letters VAE visible on the hull.";
        dataLoader.loadLabel_offset(label, 0, labels[0]);
        dataLoader.loadLabel_offset(label, 1, labels[1]);
        dataLoader.loadLabel_offset(label, 2, labels[2]);
        dataLoader.loadLabel_offset(label, 3, labels[3]);
        dataLoader.loadLabel_offset(label, 4, labels[4]);
        dataLoader.loadLabel_offset(label, 5, labels[5]);
        dataLoader.loadLabel_offset(label, 6, labels[6]);
        dataLoader.loadLabel_offset(label, 7, labels[7]);
        dataLoader.loadLabel_offset(label, 8, labels[8]);
        dataLoader.loadLabel_offset(label, 9, labels[9]);
        condInput = clip.get_full_clip_prompt_embeds(label);

        if(condInput_ynull == null) {
        	condInput_ynull = Tensor.createGPUTensor(condInput_ynull, condInput.number, condInput.channel, condInput.height, condInput.width, true);
            Tensor y_null = network.main.labelEmbd.getY_embedding();
            int part_input_size = y_null.dataLength;
            for(int b = 0;b<batchSize;b++) {
            	network.tensorOP.op.copy_gpu(y_null, condInput_ynull, part_input_size, 0, 1, b * part_input_size, 1);
            }
        }
        
        for(int i = 0;i<10;i++) {
        	
        	if(i > 4) {
        		labels[0] = "A cat holding a sign that says hello world";
                labels[1] = "A fox sleeping inside a large tansparent lightbule";
                labels[2] = "A beautiful girl with hair flowing like a cascading waterfail";
                labels[3] = "Shattered blue-and-white porcelain girl's face. fine texture. surreal";
                labels[4] = "Game-Art - An island with different geographical properties and multiple small cities floating in space";
                labels[5] = "Poster of a mechanical cat, techical Schematics viewed from front.";
                labels[6] = "A beautiful girl with golden hair, cool and sunny";
                labels[7] = "realistic photo A Japanese girl walking along a path, surrounded by blooming oriental cherries, pink petals slowly falling down to the ground.";
                labels[8] = "A cyberpunk panda is taking a walk on the street";
                labels[9] = "Happy dreamy owl monster sitting on a tree branch, colorful glittering particles, forest background, detailed feathers.";
                dataLoader.loadLabel_offset(label, 0, labels[0]);
                dataLoader.loadLabel_offset(label, 1, labels[1]);
                dataLoader.loadLabel_offset(label, 2, labels[2]);
                dataLoader.loadLabel_offset(label, 3, labels[3]);
                dataLoader.loadLabel_offset(label, 4, labels[4]);
                dataLoader.loadLabel_offset(label, 5, labels[5]);
                dataLoader.loadLabel_offset(label, 6, labels[6]);
                dataLoader.loadLabel_offset(label, 7, labels[7]);
                dataLoader.loadLabel_offset(label, 8, labels[8]);
                dataLoader.loadLabel_offset(label, 9, labels[9]);
                condInput = clip.get_full_clip_prompt_embeds(label);
        	}
        	
        	System.out.println("start create test images.");

            GPUOP.getInstance().cudaRandn(noise, 123+i);
            noise.copyGPU(noise2);
            
            Tensor sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise, t, condInput, condInput_ynull, cos, sin, latend, eps, 1.0f);

            Tensor result = vae.decode(sample);
            
            JCuda.cudaDeviceSynchronize();
            
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            OmegaDiTTest.showImgs("D:\\test\\dit_fluxvae\\omega_path_drop_sprint_6m\\" + i, result, mean, std);
            
            System.out.println("finish create.");
            
            sample = icplan.forward_with_path_drop_cfg_heun_step_v(network, noise2, t, condInput, condInput_ynull, cos, sin, latend, eps, 3.0f);

            result = vae.decode(sample);
            
            JCuda.cudaDeviceSynchronize();
            
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            OmegaDiTTest.showImgs("D:\\test\\dit_fluxvae\\omega_path_drop_sprint_6m\\" + i + "_T", result, mean, std);
            
            System.out.println("finish create.");
        }
        
	}
	
	public static void test_omega_sprint_path_drop_cfg_flux2vae_512() throws Exception {
		String labelPath = "D:\\dataset\\amine\\data.json";
        String imgDirPath = "D:\\dataset\\amine\\256\\";
        boolean horizontalFilp = true;
        int imgSize = 512;
        int maxContextLen = 77;
        int batchSize = 4;
        float[] mean = new float[]{0.5f, 0.5f, 0.5f};
        float[] std = new float[]{0.5f, 0.5f, 0.5f};
        String vocabPath = "D:\\models\\bpe_tokenizer\\vocab.json";
        String mergesPath = "D:\\models\\bpe_tokenizer\\merges.txt";
        BPETokenizerEN bpe = new BPETokenizerEN(vocabPath, mergesPath, 49406, 49407);
        SDImageDataLoaderEN dataLoader = new SDImageDataLoaderEN(bpe, labelPath, imgDirPath, imgSize, imgSize, maxContextLen, batchSize, horizontalFilp, mean, std);
        int maxPositionEmbeddingsSize = 77;
        int vocabSize = 49408;
        int headNum = 12;
        int n_layers = 12;
        int textEmbedDim = 768;
        int intermediateSize = 3072;
        ClipTextModel clip = new ClipTextModel(LossType.MSE, UpdaterType.adamw, headNum, maxContextLen, vocabSize, textEmbedDim, maxPositionEmbeddingsSize, intermediateSize, n_layers);
        clip.CUDNN = true;
        clip.time = maxContextLen;
        clip.RUN_MODEL = RunModel.EVAL;
        String clipWeight = "D:\\models\\CLIP-GmP-ViT-L-14\\CLIP-GmP-ViT-L-14.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileBigWeightIterator(clipWeight), clip, "", false);

        int latendDim = 32;
        int num_res_blocks = 2;
        int[] ch_mult = new int[]{1, 2, 4, 4};
        int ch = 128;
        Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw, latendDim, imgSize, ch_mult, ch, num_res_blocks);
        vae.CUDNN = true;
        vae.learnRate = 0.001f;
        vae.RUN_MODEL = RunModel.EVAL;
        String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);
        
        int vaeLatendDim = 128;
        int ditHeadNum = 12;
        int latendSize = 32;
        int depth = 12;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT network = new OmegaDiT(LossType.MSE, UpdaterType.adamw, vaeLatendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContextLen, mlpRatio, 768, token_drop, path_drop_prob, y_prob);
        network.CUDNN = true;
        network.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(network.tensorOP, 50, 0);
        
//        String model_path = "D:\\models\\dit_txt_flux\\flux_sprint_b1_16.model";
        String model_path = "D:\\models\\dit_txt_flux\\server_models\\flux_sprint_b1_512_1_40000.model";
        ModelUtils.loadModel(network, model_path);
        
        Tensor label = new Tensor(batchSize * dataLoader.maxContextLen, 1, 1, 1, true);
       
        Tensor condInput = null;
        Tensor condInput_ynull = null;
        Tensor t = new Tensor(batchSize, 1, 1, 1, true);
        
        Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor eps = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor noise2 = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
        Tensor cos = cs[0];
        Tensor sin = cs[1];

        network.RUN_MODEL = RunModel.EVAL;
        String[] labels = new String[28];
        labels[0] = "A cat";
        labels[1] = "a vibrant anime mountain lands";
        labels[2] = "a highly detailed anime landscape,big tree on the water, epic sky,golden grass,detailed";
        labels[3] = "a girl wearning a white dress standing under the apple tree";
        labels[4] = "fruit cream cake";
        labels[5] = "bright red phlox flowers bloom in a garden";
        labels[6] = "the cambridge shoulder bag";
        labels[7] = "A yellow mushroom grows in the forest";
        labels[8] = "a dog";
        labels[9] = "A lovely corgi is taking a walk under the sea";
        labels[10] = "A cat holding a sign that says hello world";
        labels[11] = "A man with short hair wearing a dark blazer and a patterned scarf is standing in front of a blurred background.";
        labels[12] = "A Ukiyoe-style painting, an astronaut riding a unicorn, In the background there is an ancient Japanese architecture.";
        labels[13] = "porcelain girl's face. fine texture. surreal";
        labels[14] = "Half human, half robot, repaired human";
        labels[15] = "Poster of a mechanical cat, techical Schematics viewed from front.";
        labels[16] = "A beautiful girl with golden hair, cool and sunny";
        labels[17] = "future rocket station, intricate details, high resolution, unreal engine, UHD";
        labels[18] = "a car runing on the sand.";
        labels[19] = "Color photo of a corgi made of transparent glass, standing on the riverside in Yosemite National Park.";
        labels[20] = "a highly detailed anime sexy beauty with big breasts.";
        labels[21] = "Full body shot, a French woman, Photography, French Streets background, backlighting, rim light, Fujifilm.";
        labels[22] = "A fox sleeping inside snow";
        labels[23] = "A beautiful girl with hair flowing like a cascading waterfail";
        labels[24] = "Game-Art - An island with different geographical properties and multiple small cities floating in space";
        labels[25] = "A cyberpunk panda is taking a walk on the street";
        labels[26] = "Happy dreamy owl monster sitting on a tree branch, colorful glittering particles, forest background, detailed feathers.";
        labels[27] = "One giant, sharp, metal square mirror in the center of the frame, four young people on the foreground, background sunny palm oil planation, tropical, realistic style, photography, nostalgic, green tone, mysterious, dreamy, bright color.";
        
        for(int i = 0;i<7;i++) {
			loadLabel_offset(bpe, label, 0, maxContextLen, labels[i * batchSize + 0]);
			loadLabel_offset(bpe, label, 1, maxContextLen, labels[i * batchSize + 1]);
			loadLabel_offset(bpe, label, 2, maxContextLen, labels[i * batchSize + 2]);
			loadLabel_offset(bpe, label, 3, maxContextLen, labels[i * batchSize + 3]);
            condInput = clip.get_full_clip_prompt_embeds(label);

            if(condInput_ynull == null) {
            	condInput_ynull = Tensor.createGPUTensor(condInput_ynull, condInput.number, condInput.channel, condInput.height, condInput.width, true);
                Tensor y_null = network.main.labelEmbd.getY_embedding();
                int part_input_size = y_null.dataLength;
                for(int b = 0;b<batchSize;b++) {
                	network.tensorOP.op.copy_gpu(y_null, condInput_ynull, part_input_size, 0, 1, b * part_input_size, 1);
                }
            }

        	for(int it = 0;it<5;it++) {
            	
            	System.out.println("start create test images.");

                GPUOP.getInstance().cudaRandn(noise);
                noise.copyGPU(noise2);
                
                Tensor sample = icplan.forward_with_path_drop_cfg_heun_step(network, noise, t, condInput, condInput_ynull, cos, sin, latend, eps, 1.0f);

                Tensor result = vae.decode(sample);
                
                JCuda.cudaDeviceSynchronize();
                
                result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

                showImgs("D:\\test\\dit_fluxvae\\flux_path_drop_sprint_x_512\\"+i+"_" + it, result, mean, std);
                
                System.out.println("finish create.");
                
                sample = icplan.forward_with_path_drop_cfg_heun_step(network, noise2, t, condInput, condInput_ynull, cos, sin, latend, eps, 2.0f);

                result = vae.decode(sample);
                
                JCuda.cudaDeviceSynchronize();
                
                result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

                showImgs("D:\\test\\dit_fluxvae\\flux_path_drop_sprint_x_512\\"+i+"_" + it + "_T", result, mean, std);
                
                System.out.println("finish create.");
            }
        	
        }
        
	}
	
	public static void test_omega_sprint_path_drop_cfg_flux2vae_v_512_fid() throws Exception {
		int imgSize = 512;
        int maxContextLen = 77;
        int batchSize = 4;
        float[] mean = new float[]{0.5f, 0.5f, 0.5f};
        float[] std = new float[]{0.5f, 0.5f, 0.5f};
        String vocabPath = "D:\\models\\bpe_tokenizer\\vocab.json";
        String mergesPath = "D:\\models\\bpe_tokenizer\\merges.txt";
        BPETokenizerEN bpe = new BPETokenizerEN(vocabPath, mergesPath, 49406, 49407);

        int maxPositionEmbeddingsSize = 77;
        int vocabSize = 49408;
        int headNum = 12;
        int n_layers = 12;
        int textEmbedDim = 768;
        int intermediateSize = 3072;
        ClipTextModel clip = new ClipTextModel(LossType.MSE, UpdaterType.adamw, headNum, maxContextLen, vocabSize, textEmbedDim, maxPositionEmbeddingsSize, intermediateSize, n_layers);
        clip.CUDNN = true;
        clip.time = maxContextLen;
        clip.RUN_MODEL = RunModel.EVAL;
        String clipWeight = "D:\\models\\CLIP-GmP-ViT-L-14\\CLIP-GmP-ViT-L-14.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileBigWeightIterator(clipWeight), clip, "", false);

        int latendDim = 32;
        int num_res_blocks = 2;
        int[] ch_mult = new int[]{1, 2, 4, 4};
        int ch = 128;
        Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw, latendDim, imgSize, ch_mult, ch, num_res_blocks);
        vae.CUDNN = true;
        vae.learnRate = 0.001f;
        vae.RUN_MODEL = RunModel.EVAL;
        String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);
        
        int vaeLatendDim = 128;
        int ditHeadNum = 12;
        int latendSize = 32;
        int depth = 12;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT network = new OmegaDiT(LossType.MSE, UpdaterType.adamw, vaeLatendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContextLen, mlpRatio, 768, token_drop, path_drop_prob, y_prob);
        network.CUDNN = true;
        network.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(network.tensorOP, 50, 0);

        String model_path = "D:\\models\\dit_txt_flux\\server_v_models\\flux_sprint_b1_2_0.model";
        ModelUtils.loadModel(network, model_path);
        
        Tensor label = new Tensor(batchSize * maxContextLen, 1, 1, 1, true);
       
        Tensor condInput = null;
        Tensor condInput_ynull = null;
        Tensor t = new Tensor(batchSize, 1, 1, 1, true);
        
        Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor eps = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
        Tensor cos = cs[0];
        Tensor sin = cs[1];

        network.RUN_MODEL = RunModel.EVAL;
        
        String captionsPath = "D:\\dataset\\fid\\coco-30-val-2014-captions.json";
        Map<String, Object> labelMaps = LagJsonReader.readJsonFileSmallWeight(captionsPath);

//        for(int i = 0;i<labelMaps.size()/batchSize;i++) {
        for(int i = 0;i<750;i++) {
        	for(int bi = 0;bi<batchSize;bi++) {
//        		System.err.println(labelMaps.get((i*batchSize + bi)+"").toString());
            	loadLabel_offset_host(bpe, label, bi, maxContextLen, labelMaps.get((i*batchSize + bi)+"").toString());
        	}
            label.hostToDevice();
            condInput = clip.get_full_clip_prompt_embeds(label);

            if(condInput_ynull == null) {
            	condInput_ynull = Tensor.createGPUTensor(condInput_ynull, condInput.number, condInput.channel, condInput.height, condInput.width, true);
                Tensor y_null = network.main.labelEmbd.getY_embedding();
                int part_input_size = y_null.dataLength;
                for(int b = 0;b<batchSize;b++) {
                	network.tensorOP.op.copy_gpu(y_null, condInput_ynull, part_input_size, 0, 1, b * part_input_size, 1);
                }
            }

        	System.out.println("start create test images.");

            GPUOP.getInstance().cudaRandn(noise);

            Tensor sample = icplan.forward_with_path_drop_cfg(network, noise, t, condInput, condInput_ynull, cos, sin, latend, eps, 2.0f);

            Tensor result = vae.decode(sample);
            
            JCuda.cudaDeviceSynchronize();
            
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            showImgs("D:\\test\\dit_fluxvae\\flux_path_drop_sprint_512_fid\\", result, mean, std, i*batchSize);
            
            System.out.println(i * batchSize + " finish create.");
        	
        }
        
	}
	
	public static void showImgs(String outputPath, Tensor input, float[] mean, float[] std) {
        ImageUtils utils = new ImageUtils();
        for (int b = 0; b < input.number; b++) {
            float[] once = input.getByNumber(b);
            utils.createRGBImage(outputPath + "_" + b + ".png", "png", ImageUtils.color2rgb2(once, input.channel, input.height, input.width, true, mean, std), input.height, input.width, null, null);
        }
	}
	
	public static void showImgs(String outputPath, Tensor input, float[] mean, float[] std, int index) {
        ImageUtils utils = new ImageUtils();
        for (int b = 0; b < input.number; b++) {
            float[] once = input.getByNumber(b);
            utils.createRGBImage(outputPath + (index + b) + ".png", "png", ImageUtils.color2rgb2(once, input.channel, input.height, input.width, true, mean, std), input.height, input.width, null, null);
        }
	}
	
	public static void loadLabel_offset(BPETokenizerEN tokenizer, Tensor label, int index, int maxContextLen, String labelStr) {
    	int[] ids = tokenizer.encodeInt(labelStr, maxContextLen);
        for (int j = 0; j < maxContextLen; j++) {
            if (j < ids.length) {
                label.data[index * maxContextLen + j] = ids[j];
            } else {
                label.data[index * maxContextLen + j] = 0;
            }
        }
        label.hostToDevice();
    }
	
	public static void loadLabel_offset_host(BPETokenizerEN tokenizer, Tensor label, int index, int maxContextLen, String labelStr) {
    	int[] ids = tokenizer.encodeInt(labelStr, maxContextLen);
        for (int j = 0; j < maxContextLen; j++) {
            if (j < ids.length) {
                label.data[index * maxContextLen + j] = ids[j];
            } else {
                label.data[index * maxContextLen + j] = 0;
            }
        }
    }
	
	public static void loadLabel_offset(SentencePieceTokenizer tokenizer, Tensor label, Tensor mask, Tensor attnMask, int index, int maxContextLen, String labelStr) {
        int[] ids = tokenizer.encodeInt(labelStr, maxContextLen);
        for (int j = 0; j < maxContextLen; j++) {
        	int val = ids[j];
        	label.data[index * maxContextLen + j] = val;
        	if(val != tokenizer.pad()) {
        		mask.data[index * maxContextLen + j] = 0;
        		attnMask.data[index * maxContextLen + j] = 1;
        	}else {
        		mask.data[index * maxContextLen + j] = -3.4028e+38f;
        		attnMask.data[index * maxContextLen + j] = 0;
        	}
        }
        attnMask.hostToDevice();
        mask.hostToDevice();
        label.hostToDevice();
    }
	
	public static void loadLabel_offset(BPETokenizerEN clipTokenizer, SentencePieceTokenizer tokenizer, Tensor clipLabel, Tensor eosIds, Tensor label, Tensor mask, Tensor attnMask, int index, int clipMaxContextLen, int t5MaxContextLen, String labelStr) {
        int[] clipIds = clipTokenizer.encodeInt(labelStr, clipMaxContextLen);
        int eosId = -1;
        for (int j = 0; j < clipIds.length; j++) {
        	int val = clipIds[j];
        	clipLabel.data[index * clipMaxContextLen + j] = val;
            if (val == clipTokenizer.eos()) {
                eosId = j;
                break;
            }
        }
        if (eosId < 0) {
            eosId = 76;
        }
        eosIds.data[index] = eosId;
		int[] ids = tokenizer.encodeInt(labelStr, t5MaxContextLen);
        for (int j = 0; j < t5MaxContextLen; j++) {
        	int val = ids[j];
        	label.data[index * t5MaxContextLen + j] = val;
        	if(val != tokenizer.pad()) {
        		mask.data[index * t5MaxContextLen + j] = 0;
        		attnMask.data[index * t5MaxContextLen + j] = 1;
        	}else {
        		mask.data[index * t5MaxContextLen + j] = -3.4028e+38f;
        		attnMask.data[index * t5MaxContextLen + j] = 0;
        	}
        }
    }
	
	public static void omega_b1_iddpm_train_flux2vae() throws Exception {
		String dataPath = "D:\\dataset\\amine\\dalle_flux2vae_latend.bin";
        String clipDataPath = "D:\\dataset\\amine\\dalle_full_clip.bin";
		
        int batchSize = 32;
        int latendDim = 128;
        int height = 16;
        int width = 16;
        int textEmbedDim = 768;
        int maxContext = 77;
        
        LatendDataset dataLoader = new LatendDataset(dataPath, clipDataPath, batchSize, latendDim, height, width, maxContext, textEmbedDim, BinDataType.float32);

		int ditHeadNum = 12;
        int latendSize = 16;
        int depth = 12;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT2 dit = new OmegaDiT2(LossType.MSE, UpdaterType.adamw, latendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContext, mlpRatio, token_drop, path_drop_prob, y_prob);
        dit.CUDNN = true;
        dit.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(dit.tensorOP);

//        String model_path = "D:\\models\\dit_txt_flux\\fluxvae_sprint_b1.model";
//        ModelUtils.loadModel(dit, model_path);
        
        MBSGDOptimizer optimizer = new MBSGDOptimizer(dit, 40, 0.00001f, batchSize, LearnRateUpdate.NONE, false);
        
        optimizer.train_Flux_Sprint_ICPlan_X(dataLoader, icplan, "D://models//dit_txt_flux//", 1);
        String save_model_path = "D://models//dit_txt_flux//fluxvae_sprint_b1.model";
        ModelUtils.saveModel(dit, save_model_path);
    }
	
	public static void test_omega_cfg_flux2vae() throws Exception {
		
		String labelPath = "D:\\dataset\\amine\\data.json";
        String imgDirPath = "D:\\dataset\\amine\\256\\";
        boolean horizontalFilp = true;
        int imgSize = 256;
        int maxContextLen = 77;
        int batchSize = 10;
        float[] mean = new float[]{0.5f, 0.5f, 0.5f};
        float[] std = new float[]{0.5f, 0.5f, 0.5f};
        String vocabPath = "D:\\models\\bpe_tokenizer\\vocab.json";
        String mergesPath = "D:\\models\\bpe_tokenizer\\merges.txt";
        BPETokenizerEN bpe = new BPETokenizerEN(vocabPath, mergesPath, 49406, 49407);
        SDImageDataLoaderEN dataLoader = new SDImageDataLoaderEN(bpe, labelPath, imgDirPath, imgSize, imgSize, maxContextLen, batchSize, horizontalFilp, mean, std);
        
        int maxPositionEmbeddingsSize = 77;
        int vocabSize = 49408;
        int headNum = 12;
        int n_layers = 12;
        int textEmbedDim = 768;
        int intermediateSize = 3072;
        ClipTextModel clip = new ClipTextModel(LossType.MSE, UpdaterType.adamw, headNum, maxContextLen, vocabSize, textEmbedDim, maxPositionEmbeddingsSize, intermediateSize, n_layers);
        clip.CUDNN = true;
        clip.time = maxContextLen;
        clip.RUN_MODEL = RunModel.EVAL;
        String clipWeight = "D:\\models\\CLIP-GmP-ViT-L-14\\CLIP-GmP-ViT-L-14.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileBigWeightIterator(clipWeight), clip, "", false);

        int latendDim = 32;
        int num_res_blocks = 2;
        int[] ch_mult = new int[]{1, 2, 4, 4};
        int ch = 128;
        Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw, latendDim, imgSize, ch_mult, ch, num_res_blocks);
        vae.CUDNN = true;
        vae.learnRate = 0.001f;
        vae.RUN_MODEL = RunModel.EVAL;
        String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);
        
        int vaeLatendDim = 128;
        int ditHeadNum = 12;
        int latendSize = 16;
        int depth = 12;
        int timeSteps = 1000;
        int mlpRatio = 4;
        int patchSize = 1;
        int hiddenSize = 768;
        
        float y_prob = 0.1f;
        float token_drop = 0.0f;
        float path_drop_prob = 0.05f;
        
        OmegaDiT2 network = new OmegaDiT2(LossType.MSE, UpdaterType.adamw, vaeLatendDim, latendSize, latendSize, patchSize, hiddenSize, ditHeadNum, depth, timeSteps, textEmbedDim, maxContextLen, mlpRatio, token_drop, path_drop_prob, y_prob);
        network.CUDNN = true;
        network.learnRate = 2e-4f;
        
        ICPlan icplan = new ICPlan(network.tensorOP, 50, 0);
        
        String model_path = "D:\\models\\dit_txt_flux\\flux_sprint_b1_0.model";
        ModelUtils.loadModel(network, model_path);
        
        Tensor label = new Tensor(batchSize * dataLoader.maxContextLen, 1, 1, 1, true);
       
        Tensor condInput = null;
        Tensor condInput_ynull = null;
        Tensor t = new Tensor(batchSize, 1, 1, 1, true);
        
        Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        Tensor eps = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor noise2 = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
        
        Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
        Tensor cos = cs[0];
        Tensor sin = cs[1];

        network.RUN_MODEL = RunModel.EVAL;
        String[] labels = new String[batchSize];
        labels[0] = "A cat";
        labels[1] = "a vibrant anime mountain lands";
        labels[2] = "a highly detailed anime landscape,big tree on the water, epic sky,golden grass,detailed";
        labels[3] = "a highly detailed anime sexy beauty with big breasts.";
        labels[4] = "Full body shot, a French woman, Photography, French Streets background, backlighting, rim light, Fujifilm.";
        labels[5] = "bright red phlox flowers bloom in a garden";
        labels[6] = "the cambridge shoulder bag";
        labels[7] = "A yellow mushroom grows in the forest";
        labels[8] = "a dog";
        labels[9] = "A lovely corgi is taking a walk under the sea";
        dataLoader.loadLabel_offset(label, 0, labels[0]);
        dataLoader.loadLabel_offset(label, 1, labels[1]);
        dataLoader.loadLabel_offset(label, 2, labels[2]);
        dataLoader.loadLabel_offset(label, 3, labels[3]);
        dataLoader.loadLabel_offset(label, 4, labels[4]);
        dataLoader.loadLabel_offset(label, 5, labels[5]);
        dataLoader.loadLabel_offset(label, 6, labels[6]);
        dataLoader.loadLabel_offset(label, 7, labels[7]);
        dataLoader.loadLabel_offset(label, 8, labels[8]);
        dataLoader.loadLabel_offset(label, 9, labels[9]);
        condInput = clip.get_full_clip_prompt_embeds(label);
        
        if(condInput_ynull == null) {
        	condInput_ynull = Tensor.createGPUTensor(condInput_ynull, condInput.number, condInput.channel, condInput.height, condInput.width, true);
            Tensor y_null = network.main.labelEmbd.getY_embedding();
            int part_input_size = y_null.dataLength;
            for(int b = 0;b<batchSize;b++) {
            	network.tensorOP.op.copy_gpu(y_null, condInput_ynull, part_input_size, 0, 1, b * part_input_size, 1);
            }
        }
        
        for(int i = 0;i<10;i++) {
        	
        	if(i > 4) {
        		labels[0] = "A cat holding a sign that says hello world";
                labels[1] = "A fox sleeping inside a large tansparent lightbule";
                labels[2] = "A beautiful girl with hair flowing like a cascading waterfail";
                labels[3] = "Shattered blue-and-white porcelain girl's face. fine texture. surreal";
                labels[4] = "Game-Art - An island with different geographical properties and multiple small cities floating in space";
                labels[5] = "Poster of a mechanical cat, techical Schematics viewed from front.";
                labels[6] = "A beautiful girl with golden hair, cool and sunny";
                labels[7] = "A Japanese girl walking along a path, surrounded by blooming oriental cherries, pink petals slowly falling down to the ground.";
                labels[8] = "A cyberpunk panda is taking a walk on the street";
                labels[9] = "Happy dreamy owl monster sitting on a tree branch, colorful glittering particles, forest background, detailed feathers.";
                dataLoader.loadLabel_offset(label, 0, labels[0]);
                dataLoader.loadLabel_offset(label, 1, labels[1]);
                dataLoader.loadLabel_offset(label, 2, labels[2]);
                dataLoader.loadLabel_offset(label, 3, labels[3]);
                dataLoader.loadLabel_offset(label, 4, labels[4]);
                dataLoader.loadLabel_offset(label, 5, labels[5]);
                dataLoader.loadLabel_offset(label, 6, labels[6]);
                dataLoader.loadLabel_offset(label, 7, labels[7]);
                dataLoader.loadLabel_offset(label, 8, labels[8]);
                dataLoader.loadLabel_offset(label, 9, labels[9]);
                condInput = clip.get_full_clip_prompt_embeds(label);
        	}
        	
        	System.out.println("start create test images.");

            GPUOP.getInstance().cudaRandn(noise);
            noise.copyGPU(noise2);
            
            Tensor sample = icplan.forward_with_path_drop_cfg_heun_step(network, noise, t, condInput, condInput_ynull, cos, sin, latend, eps, 1.0f);

            Tensor result = vae.decode(sample);
            
            JCuda.cudaDeviceSynchronize();
            
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            OmegaDiTTest.showImgs("D:\\test\\dit_fluxvae\\omega_path_drop_sprint\\" + i, result, mean, std);
            
            System.out.println("finish create.");
            
            sample = icplan.forward_with_path_drop_cfg_heun_step(network, noise2, t, condInput, condInput_ynull, cos, sin, latend, eps, 2.5f);

            result = vae.decode(sample);
            
            JCuda.cudaDeviceSynchronize();
            
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            OmegaDiTTest.showImgs("D:\\test\\dit_fluxvae\\omega_path_drop_sprint\\" + i + "_T", result, mean, std);
            
            System.out.println("finish create.");
        }
        
	}
	
	public static void test_flux_vae() {
		int imgSize = 256;
    	int latendDim = 32;
        int num_res_blocks = 2;
        int[] ch_mult = new int[]{1, 2, 4, 4};
        int ch = 128;
        Flux_VAE2 vae = new Flux_VAE2(LossType.MSE, UpdaterType.adamw, latendDim, imgSize, ch_mult, ch, num_res_blocks);
        vae.CUDNN = true;
        vae.learnRate = 0.001f;
        vae.RUN_MODEL = RunModel.EVAL;
        String vaeWeight = "D:\\models\\flux2_vae\\flux2_vae.json";
        ModeLoaderlUtils.loadWeight(LagJsonReader.readJsonFileSmallWeight(vaeWeight), vae, true);
        
        int batchSize = 4;
        int imageSize = 256;
        float[] mean = new float[]{0.5f, 0.5f, 0.5f};
        float[] std = new float[]{0.5f, 0.5f, 0.5f};
        String imgDirPath = "D:\\dataset\\amine\\256\\";
        DiffusionImageDataLoader dataLoader = new DiffusionImageDataLoader(imgDirPath, imageSize, imageSize, batchSize, true, true, mean, std);
        
        int[] indexs = new int[]{3960, 145, 2, 9876};
//        int[] indexs = new int[] {145};
        Tensor input = new Tensor(batchSize, 3, imageSize, imageSize, true);
        dataLoader.loadData(indexs, input);
        JCudaDriver.cuCtxSynchronize();
        
        for(int i = 0;i<4;i++) {

            Tensor latent = vae.encode(input);
            		
            latent.showShape();
            //		Tensor latent = new Tensor(batchSize, 4, 32, 32, RandomUtils.gaussianRandom(batchSize * 4 * 32 * 32, 1.0f, 0.0f), true);
            Tensor out = vae.decode(latent);
            //		out.showDM("out");
            out.showShape();
            out.syncHost();
            out.data = MatrixOperation.clampSelf(out.data, -1, 1);
            /**
             * print image
             */
            MBSGDOptimizer.showImgs("D:\\test\\flux_vae\\_"+i, out, "test", mean, std);
        }
        
        
	}
	
    public static void main(String[] args) {
		 
        try {
           
//        	test_flux_vae();
        	
//        	omega_sprint_b1_iddpm_train_flux2vae();
        	
//        	omega_sprint_b1_iddpm_train_flux2vae_512();
        	
//        	test_omega_sprint_path_drop_cfg_flux2vae();
        	
//        	omega_b1_iddpm_train_flux2vae();
        	
//        	test_omega_cfg_flux2vae();
        	
//        	omega_sprint_b1_iddpm_train_flux2vae_v();
        	
//        	omega_sprint_b1_iddpm_train_flux2vae_v_512();
        	
//        	omega_sprint_b1_clip_train_flux2vae_v();
        	
//        	test_omega_sprint_path_drop_cfg_flux2vae_v();
        	
//        	test_omega_sprint_path_drop_cfg_flux2vae_v_512();
        	
//        	test_omega_sprint_path_drop_cfg_flux2vae_v_512_fid();
        	
//        	test_omega_sprint_path_drop_cfg_flux2vae_512();
        	
//        	test_omega_t5_cfg_flux2vae_v();
        	
//        	omega_sprint_b1_t5_train_flux2vae_v();
        	
//        	omega_sprint_b1_t5_train_flux2vae_repa2_v();
        	
//        	omega_sprint_b1_iddpm_train_flux2vae_v_512_pd_dino_forcing();
        	
        	omega_sprint_b1_t5_train_flux2vae_v_256();
        	
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        } finally {
            // TODO: handle finally clause
            CUDAMemoryManager.free();
        }
  }
	
}
