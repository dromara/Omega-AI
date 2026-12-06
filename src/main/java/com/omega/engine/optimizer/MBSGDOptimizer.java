package com.omega.engine.optimizer;

import java.io.File;
import java.math.BigDecimal;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

import com.omega.common.data.utils.DataTransforms;
import com.omega.common.utils.ImageUtils;
import com.omega.common.utils.JsonUtils;
import com.omega.common.utils.MathUtils;
import com.omega.common.utils.MatrixOperation;
import com.omega.common.utils.MatrixUtils;
import com.omega.common.utils.RandomUtils;
import com.omega.engine.check.BaseCheck;
import com.omega.engine.gpu.CUDAModules;
import com.omega.engine.gpu.GPUOP;
import com.omega.engine.nn.data.BaseData;
import com.omega.engine.nn.grad.GradClipping;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.dit.kernel.ContextMaskKernel;
import com.omega.engine.nn.layer.dit.video.rope.RoPE3DKernel;
import com.omega.engine.nn.layer.gpu.RoPEKernel;

import com.omega.engine.nn.network.ClipText;
import com.omega.engine.nn.network.ClipTextModel;
import com.omega.engine.nn.network.DiffusionUNet;
import com.omega.engine.nn.network.DiffusionUNetCond;
import com.omega.engine.nn.network.DiffusionUNetCond2;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.OpenSoraDIT;
import com.omega.engine.nn.network.OutputsNetwork;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.T5Encoder;
import com.omega.engine.nn.network.Yolo;
import com.omega.engine.nn.network.dit.DiT;
import com.omega.engine.nn.network.dit.DiT_ORG;
import com.omega.engine.nn.network.dit.DiT_ORG2;
import com.omega.engine.nn.network.dit.DiT_ORG_SRA;
import com.omega.engine.nn.network.dit.DiT_SRA;
import com.omega.engine.nn.network.dit.DiT_TXT;
import com.omega.engine.nn.network.dit.Dinov2;
import com.omega.engine.nn.network.dit.FluxDiT;
import com.omega.engine.nn.network.dit.FluxDiT2;
import com.omega.engine.nn.network.dit.FluxDiT_REG;
import com.omega.engine.nn.network.dit.FluxDiT_REPA;
import com.omega.engine.nn.network.dit.FluxDiT_SPRINT;
import com.omega.engine.nn.network.dit.FluxDiT_SPRINT3;
import com.omega.engine.nn.network.dit.FluxDiT_SPRINT4;
import com.omega.engine.nn.network.dit.FluxDiT_SPRINT_REG;
import com.omega.engine.nn.network.dit.FluxDiT_TREAD;
import com.omega.engine.nn.network.dit.JiT;
import com.omega.engine.nn.network.dit.JiT_REPA;
import com.omega.engine.nn.network.dit.JiT_Sprint;
import com.omega.engine.nn.network.dit.JiT_Sprint2;
import com.omega.engine.nn.network.dit.MMDiT;
import com.omega.engine.nn.network.dit.MMDiT_RoPE;
import com.omega.engine.nn.network.dit.MMJiT;
import com.omega.engine.nn.network.dit.MMJiT_REPA;

import com.omega.engine.nn.network.dit.MMJiT_Sprint;
import com.omega.engine.nn.network.dit.OmegaDiT;
import com.omega.engine.nn.network.dit.OmegaDiT_DINO_FORCING;
import com.omega.engine.nn.network.dit.OmegaDiT2;
import com.omega.engine.nn.network.dit.OmegaDiTFullLabel;
import com.omega.engine.nn.network.dit.OmegaDiT_Self_Flow;
import com.omega.engine.nn.network.dit.OmegaDiT_T5;
import com.omega.engine.nn.network.dit.OmegaDiT_T5_VAE_REPA;
import com.omega.engine.nn.network.dit.PixArtDiT;
import com.omega.engine.nn.network.dit.SanaDiT;
import com.omega.engine.nn.network.vae.DC_AE;
import com.omega.engine.nn.network.vae.SD_VAE;
import com.omega.engine.nn.network.vae.TinyVAE;
import com.omega.engine.nn.network.vae.TinyVQVAE;
import com.omega.engine.nn.network.vae.TinyVQVAE2;
import com.omega.engine.nn.network.vae.VA_VAE;
import com.omega.engine.nn.network.vae.VQVAE;
import com.omega.engine.nn.network.vae.VQVAE2;
import com.omega.engine.nn.network.vae.WFVAE;
import com.omega.engine.nn.network.video.OmegaVideo;
import com.omega.engine.nn.network.video.OmegaVideo2;
import com.omega.engine.nn.network.video.OmegaVideoI2V;
import com.omega.engine.nn.network.video.OmegaVideoI2V2;
import com.omega.engine.nn.network.video.MiniSora;
import com.omega.engine.nn.network.vqgan.LPIPS;
import com.omega.engine.nn.network.vqgan.PatchGANDiscriminator;
import com.omega.engine.optimizer.lr.LearnRateUpdate;
import com.omega.engine.tensor.Tensor;
import com.omega.example.diffusion.utils.DiffusionImageDataLoader;
import com.omega.example.dit.dataset.ImageClipDataLoader;
import com.omega.example.dit.dataset.ImageClip_REAP_DataLoader;
import com.omega.example.dit.dataset.LatendDataset;
import com.omega.example.dit.dataset.LatendDataset_t5_clip;
import com.omega.example.dit.models.ICPlan;
import com.omega.example.dit.models.IDDPM;
import com.omega.example.dit.utils.RandomMaskUtils;
import com.omega.example.opensora.dataset.LatendDatasetI2V;
import com.omega.example.opensora.dataset.MiniSoraDataset;
import com.omega.example.opensora.utils.MiniSoraFlow;
import com.omega.example.opensora.vae.dataset.VideoDataLoaderEN;
import com.omega.example.rnn.data.OneHotDataLoader;
import com.omega.example.rnn.data.RNNDataLoader;
import com.omega.example.sd.utils.SDImageDataLoader;
import com.omega.example.sd.utils.SDImageDataLoaderEN;
import com.omega.example.sd.utils.SDImageLoader;
import com.omega.example.transformer.utils.ModelUtils;
import com.omega.example.yolo.data.BaseDataLoader;
import com.omega.example.yolo.data.DetectionDataLoader;
import com.omega.example.yolo.utils.YoloLabelUtils;

import jcuda.driver.JCudaDriver;
import jcuda.runtime.JCuda;

/**
 * Mini Batch Stochastic Gradient Descent
 *
 * @author Administrator
 */
public class MBSGDOptimizer extends Optimizer {
    private YoloLabelUtils u;

    public MBSGDOptimizer(Network network, int trainTime, float error, int batchSize, boolean warmUp) throws Exception {
        super(network, batchSize, trainTime, error, warmUp);
        // TODO Auto-generated constructor stub
        this.batchSize = batchSize;
        this.loss = new Tensor(batchSize, this.network.oChannel, this.network.oHeight, this.network.oWidth);
        this.lossDiff = new Tensor(batchSize, this.network.oChannel, this.network.oHeight, this.network.oWidth);
    }

    public MBSGDOptimizer(String sid, Network network, int trainTime, float error, int batchSize, boolean warmUp) throws Exception {
        super(network, batchSize, trainTime, error, warmUp);
        // TODO Auto-generated constructor stub
        this.setSid(sid);
        this.batchSize = batchSize;
        this.loss = new Tensor(batchSize, this.network.oChannel, this.network.oHeight, this.network.oWidth);
        this.lossDiff = new Tensor(batchSize, this.network.oChannel, this.network.oHeight, this.network.oWidth);
    }

    public MBSGDOptimizer(Network network, int trainTime, float error, int batchSize, LearnRateUpdate learnRateUpdate, boolean warmUp) throws Exception {
        super(network, batchSize, trainTime, error, warmUp);
        // TODO Auto-generated constructor stub
        this.batchSize = batchSize;
        this.loss = new Tensor(batchSize, this.network.oChannel, this.network.oHeight, this.network.oWidth);
        this.lossDiff = new Tensor(batchSize, this.network.oChannel, this.network.oHeight, this.network.oWidth);
        this.learnRateUpdate = learnRateUpdate;
    }

    public MBSGDOptimizer(Network network, int trainTime, float error, int batchSize, LearnRateUpdate learnRateUpdate, boolean warmUp, BaseCheck check) throws Exception {
        super(network, batchSize, trainTime, error, warmUp);
        // TODO Auto-generated constructor stub
        this.batchSize = batchSize;
        this.loss = new Tensor(batchSize, this.network.oChannel, this.network.oHeight, this.network.oWidth);
        this.lossDiff = new Tensor(batchSize, this.network.oChannel, this.network.oHeight, this.network.oWidth);
        this.learnRateUpdate = learnRateUpdate;
        this.check = check;
    }

    public MBSGDOptimizer(String sid, Network network, int trainTime, float error, int batchSize, LearnRateUpdate learnRateUpdate, boolean warmUp) throws Exception {
        super(network, batchSize, trainTime, error, warmUp);
        // TODO Auto-generated constructor stub
        this.setSid(sid);
        this.batchSize = batchSize;
        this.loss = new Tensor(batchSize, this.network.oChannel, this.network.oHeight, this.network.oWidth);
        this.lossDiff = new Tensor(batchSize, this.network.oChannel, this.network.oHeight, this.network.oWidth);
        this.learnRateUpdate = learnRateUpdate;
    }

    public static void q_mean_variance(Tensor x_0, Tensor x_t, Tensor t, float[] posterior_mean_coef1, float[] posterior_mean_coef2, float[] posterior_mean) {
        for (int b = 0; b < x_t.number; b++) {
            for (int i = 0; i < x_t.getOnceSize(); i++) {
                int idx = b * x_t.getOnceSize() + i;
                posterior_mean[idx] = posterior_mean_coef1[b] * x_0.data[idx] - posterior_mean_coef2[b] * x_t.data[idx];
            }
        }
    }

    public static void sample_prev_timestep(DiffusionUNetCond2 network, Tensor condInput, Tensor xt, Tensor t, Tensor x0, int timestep, float[] a, float[] b, float[] betas, float[] alphas, float[] alphas_bar) {
        for (int i = 0; i < xt.number; i++) {
            t.data[i] = timestep;
        }
        t.hostToDevice();
        Tensor noisePred = null;
        if (condInput != null) {
            noisePred = network.forward(xt, t, condInput);
        } else {
            noisePred = network.forward(xt, t);
        }
        noisePred.syncHost();
        JCuda.cudaDeviceSynchronize();
        if (timestep > 0) {
            System.err.println("timestep:" + timestep);
            float var = (1.0f - alphas_bar[timestep - 1]) / (1.0f - alphas_bar[timestep]) * betas[timestep];
            float sigma = (float) Math.pow(var, 0.5);
            float[] noise = RandomUtils.gaussianRandom(noisePred.dataLength, 1.0f);
            for (int i = 0; i < xt.dataLength; i++) {
                xt.data[i] = (float) ((xt.data[i] - (betas[timestep] * noisePred.data[i]) / b[timestep]) / Math.sqrt(alphas[timestep])) + sigma * noise[i];
            }
        } else {
            /**
             * mean

             */
            for (int i = 0; i < xt.dataLength; i++) {
                xt.data[i] = (float) ((xt.data[i] - (betas[timestep] * noisePred.data[i]) / b[timestep]) / Math.sqrt(alphas[timestep]));
            }
        }
        xt.hostToDevice();
    }
    
    public static void sample_prev_timestep(DiT network, Tensor condInput, Tensor xt, Tensor t,Tensor cos,Tensor sin, int timestep, float[] a, float[] b, float[] betas, float[] alphas, float[] alphas_bar) {
        for (int i = 0; i < xt.number; i++) {
            t.data[i] = timestep;
        }
        t.hostToDevice();
        Tensor noisePred = network.forward(xt, t, condInput, cos, sin);
        noisePred.syncHost();
        JCuda.cudaDeviceSynchronize();
        if (timestep > 0) {
            System.err.println("timestep:" + timestep);
            float var = (1.0f - alphas_bar[timestep - 1]) / (1.0f - alphas_bar[timestep]) * betas[timestep];
            float sigma = (float) Math.pow(var, 0.5);
            float[] noise = RandomUtils.gaussianRandom(noisePred.dataLength, 1.0f);
            for (int i = 0; i < xt.dataLength; i++) {
                xt.data[i] = (float) ((xt.data[i] - (betas[timestep] * noisePred.data[i]) / b[timestep]) / Math.sqrt(alphas[timestep])) + sigma * noise[i];
            }
        } else {
            /**
             * mean
             */
            for (int i = 0; i < xt.dataLength; i++) {
                xt.data[i] = (float) ((xt.data[i] - (betas[timestep] * noisePred.data[i]) / b[timestep]) / Math.sqrt(alphas[timestep]));
            }
        }
        xt.hostToDevice();
    }
    
    public static void sample_prev_timestep(DiT network, Tensor condInput, Tensor xt, Tensor t, Tensor x0, int timestep, float[] a, float[] b, float[] betas, float[] alphas, float[] alphas_bar) {
        for (int i = 0; i < xt.number; i++) {
            t.data[i] = timestep;
        }
        t.hostToDevice();
        Tensor noisePred = network.forward(xt, t, condInput);
        noisePred.syncHost();
        JCuda.cudaDeviceSynchronize();
        if (timestep > 0) {
            System.err.println("timestep:" + timestep);
            float var = (1.0f - alphas_bar[timestep - 1]) / (1.0f - alphas_bar[timestep]) * betas[timestep];
            float sigma = (float) Math.pow(var, 0.5);
            float[] noise = RandomUtils.gaussianRandom(noisePred.dataLength, 1.0f);
            for (int i = 0; i < xt.dataLength; i++) {
                xt.data[i] = (float) ((xt.data[i] - (betas[timestep] * noisePred.data[i]) / b[timestep]) / Math.sqrt(alphas[timestep])) + sigma * noise[i];
            }
        } else {
            /**
             * mean
             */
            for (int i = 0; i < xt.dataLength; i++) {
                xt.data[i] = (float) ((xt.data[i] - (betas[timestep] * noisePred.data[i]) / b[timestep]) / Math.sqrt(alphas[timestep]));
            }
        }
        xt.hostToDevice();
    }

    public static void showImgs(String outputPath, Tensor input) {
        ImageUtils utils = new ImageUtils();
        if (input.isHasGPU()) {
            input.syncHost();
        }
        for (int b = 0; b < input.number; b++) {
            float[] once = input.getByNumber(b);
            //			once = MatrixOperation.add(once, 0.5f);
            utils.createRGBImage(outputPath + b + ".png", "png", ImageUtils.color2rgb2(once, input.channel, input.height, input.width, true), input.height, input.width, null, null);
        }
    }
    
    public static void showVideos(String outputPath, int numFrames, Tensor input, String it, float[] mean, float[] std) {
        ImageUtils utils = new ImageUtils();
        if (input.isHasGPU()) {
            input.syncHost();
        }
        float[] once = new float[3 * input.height * input.width];
        for (int b = 0; b < input.number; b++) {
        	File dir = new File(outputPath + it + "_" + b + "/");
        	if(!dir.exists()) {
        		dir.mkdir();
        	}
        	for(int d = 0;d<numFrames;d++) {
        		System.arraycopy(input.data, b * input.getOnceSize() + d * once.length, once, 0, once.length);
                utils.createRGBImage(outputPath + it + "_" + b + "/" + d + ".png", "png", ImageUtils.color2rgb2(once, 3, input.height, input.width, true, mean, std), input.height, input.width, null, null);
        	}
        }
    }
    
    public static void showImgs(String outputPath, Tensor input, String it, float[] mean, float[] std) {
        ImageUtils utils = new ImageUtils();
        for (int b = 0; b < input.number; b++) {
            float[] once = input.getByNumber(b);
            if(mean != null) {
            	utils.createRGBImage(outputPath + it + "_" + b + ".png", "png", ImageUtils.color2rgb2(once, input.channel, input.height, input.width, true, mean, std), input.height, input.width, null, null);
            }else {
            	utils.createRGBImage(outputPath + it + "_" + b + ".png", "png", ImageUtils.color2rgb2(once, input.channel, input.height, input.width, true), input.height, input.width, null, null);
            }
            
        }
    }

    public static void showImgs(String outputPath, Tensor input, String it, float[] mean, float[] std, String[] labels) {
        ImageUtils utils = new ImageUtils();
        if (labels != null) {
            for (int b = 0; b < input.number; b++) {
                float[] once = input.getByNumber(b);
                String title = labels[b];
                if (title.length() > 30) {
                    title = title.substring(0, 30);
                }
                utils.createRGBImage(outputPath + it + "_[" + title + "]" + b + ".png", "png", ImageUtils.color2rgb2(once, input.channel, input.height, input.width, true, mean, std), input.height, input.width, null, null);
            }
        } else {
            for (int b = 0; b < input.number; b++) {
                float[] once = input.getByNumber(b);
                utils.createRGBImage(outputPath + it + "_" + b + ".png", "png", ImageUtils.color2rgb2(once, input.channel, input.height, input.width, true, mean, std), input.height, input.width, null, null);
            }
        }
    }

    public static void showImgsLabel(String outputPath, Tensor input, String it, float[] mean, float[] std, String[] labels) {
        ImageUtils utils = new ImageUtils();
        for (int b = 0; b < input.number; b++) {
            float[] once = input.getByNumber(b);
            utils.createRGBImage(outputPath + it + "_[" + labels[b] + "]" + b + "_label.png", "png", ImageUtils.color2rgb2(once, input.channel, input.height, input.width, true, mean, std), input.height, input.width, null, null);
        }
    }

    public static void showImgs(String outputPath, Tensor input, String it) {
        ImageUtils utils = new ImageUtils();
        //		if(input.isHasGPU()) {
        //			input.syncHost();
        //		}
        for (int b = 0; b < input.number; b++) {
            float[] once = input.getByNumber(b);
            //			once = MatrixOperation.add(once, 0.5f);
            utils.createRGBImage(outputPath + it + "_" + b + ".png", "png", ImageUtils.color2rgb2(once, input.channel, input.height, input.width, true), input.height, input.width, null, null);
        }
    }

    public static void showImgs(String outputPath, Tensor input, float[] mean, float[] std) {
        ImageUtils utils = new ImageUtils();
        if (input.isHasGPU()) {
            input.syncHost();
        }
        for (int b = 0; b < input.number; b++) {
            float[] once = input.getByNumber(b);
            //			once = MatrixOperation.add(once, 0.5f);
            utils.createRGBImage(outputPath + b + ".png", "png", ImageUtils.color2rgb2(once, input.channel, input.height, input.width, true, mean, std), input.height, input.width, null, null);
        }
    }

    public static void testSD(String it, Tensor noiseInput, Tensor t, Tensor condInput, DiffusionUNetCond2 network, TinyVQVAE2 vae, String[] labels) {
        try {
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            //			float scale_factor = 0.143262f;
            float scale_factor = 0.18215f;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            //			noiseInput.data = RandomUtils.val(noiseInput.dataLength, 1.0f);
            //			noiseInput.hostToDevice();
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            Tensor xt = noiseInput;
            for (int ts = T - 1; ts >= 0; ts--) {
                sample_prev_timestep(network, condInput, xt, t, null, ts, sqrt_alphas_bar, sqrt_one_minus_alphas_bar, betas, alphas, alphas_bar);
            }
            JCuda.cudaDeviceSynchronize();
            network.tensorOP.mul(xt, 1 / scale_factor, xt);
            //			Tensor result = vae.decodeCode(xt);
            //			xt.showDM("xt");
            Tensor result = vae.decode(xt);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image

             */
            showImgs("H://vae_dataset//pokemon-blip//vqvae2//sd//", result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public static void testSD(String it, Tensor noiseInput, Tensor t, Tensor condInput, DiffusionUNetCond2 network, VQVAE2 vae, String[] labels) {
        try {
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            //			float scale_factor = 0.143262f;
            float scale_factor = 0.18215f;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            //			noiseInput.data = RandomUtils.val(noiseInput.dataLength, 1.0f);
            //			noiseInput.hostToDevice();
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            Tensor xt = noiseInput;
            for (int ts = T - 1; ts >= 0; ts--) {
                sample_prev_timestep(network, condInput, xt, t, null, ts, sqrt_alphas_bar, sqrt_one_minus_alphas_bar, betas, alphas, alphas_bar);
            }
            JCuda.cudaDeviceSynchronize();
            network.tensorOP.mul(xt, 1.0f / scale_factor, xt);
            //			Tensor result = vae.decodeCode(xt);
            //			xt.showDM("xt");
            Tensor result = vae.decode(xt);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            showImgs("/omega/test/sd/", result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public static void testSD(String it, Tensor noiseInput, Tensor t, Tensor condInput, DiffusionUNetCond2 network, VQVAE2 vae, String[] labels, String outputPath) {
        try {
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            float scale_factor = 0.18215f;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            Tensor xt = noiseInput;
            for (int ts = T - 1; ts >= 0; ts--) {
                sample_prev_timestep(network, condInput, xt, t, null, ts, sqrt_alphas_bar, sqrt_one_minus_alphas_bar, betas, alphas, alphas_bar);
            }
            network.tensorOP.mul(xt, 1.0f / scale_factor, xt);
            Tensor result = vae.decode(xt);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            /**
             * print image
             */
            showImgs(outputPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testSD(String it, Tensor noiseInput, Tensor t, Tensor condInput, DiffusionUNetCond2 network, VQVAE2 vae, String outputPath) {
        try {
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            float scale_factor = 0.18215f;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            Tensor xt = noiseInput;
            for (int ts = T - 1; ts >= 0; ts--) {
                sample_prev_timestep(network, condInput, xt, t, null, ts, sqrt_alphas_bar, sqrt_one_minus_alphas_bar, betas, alphas, alphas_bar);
            }
            network.tensorOP.mul(xt, 1.0f / scale_factor, xt);
            Tensor result = vae.decode(xt);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            /**
             * print image
             */
            showImgs(outputPath, result, it, mean, std);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testSD(String it, Tensor noiseInput, Tensor t, Tensor condInput, Tensor latend_mean, Tensor latend_std, DiffusionUNetCond2 network, SD_VAE vae, ICPlan icplan, String[] labels, String outputPath) {
        try {
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            Tensor xt = noiseInput;
            for (int ts = T - 1; ts >= 0; ts--) {
                sample_prev_timestep(network, condInput, xt, t, null, ts, sqrt_alphas_bar, sqrt_one_minus_alphas_bar, betas, alphas, alphas_bar);
            }
//            network.tensorOP.mul(xt, 1.0f / scale_factor, xt);
            icplan.latend_un_norm(xt, latend_mean, latend_std);    
            Tensor result = vae.decode(xt);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            /**
             * print image
             */
            showImgs(outputPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testSD(String it, Tensor noiseInput, Tensor t, Tensor condInput, DiffusionUNetCond2 network, VQVAE2 vae, float scale_factor, String[] labels, String outputPath) {
        try {
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            Tensor xt = noiseInput;
            for (int ts = T - 1; ts >= 0; ts--) {
                sample_prev_timestep(network, condInput, xt, t, null, ts, sqrt_alphas_bar, sqrt_one_minus_alphas_bar, betas, alphas, alphas_bar);
            }
            network.tensorOP.mul(xt, 1.0f / scale_factor, xt);
//            icplan.latend_un_norm(xt, latend_mean, latend_std);    
            Tensor result = vae.decode(xt);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            /**
             * print image
             */
            showImgs(outputPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT(String it, Tensor noiseInput, Tensor t, Tensor condInput,Tensor cos,Tensor sin, DiT network, VQVAE2 vae, String[] labels) {
        try {
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            //			float scale_factor = 0.143262f;
            float scale_factor = 0.18215f;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            //			noiseInput.data = RandomUtils.val(noiseInput.dataLength, 1.0f);
            //			noiseInput.hostToDevice();
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            Tensor xt = noiseInput;
            for (int ts = T - 1; ts >= 0; ts--) {
                sample_prev_timestep(network, condInput, xt, t, cos, sin, ts, sqrt_alphas_bar, sqrt_one_minus_alphas_bar, betas, alphas, alphas_bar);
            }
            JCuda.cudaDeviceSynchronize();
            network.tensorOP.mul(xt, 1.0f / scale_factor, xt);
            //			Tensor result = vae.decodeCode(xt);
            //			xt.showDM("xt");
            Tensor result = vae.decode(xt);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
//            showImgs("/omega/test/sd/", result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT(String it, Tensor noiseInput, Tensor t, Tensor condInput, DiT network, VQVAE2 vae, String[] labels) {
        try {
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            //			float scale_factor = 0.143262f;
            float scale_factor = 0.18215f;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            //			noiseInput.data = RandomUtils.val(noiseInput.dataLength, 1.0f);
            //			noiseInput.hostToDevice();
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            Tensor xt = noiseInput;
            for (int ts = T - 1; ts >= 0; ts--) {
                sample_prev_timestep(network, condInput, xt, t, null, ts, sqrt_alphas_bar, sqrt_one_minus_alphas_bar, betas, alphas, alphas_bar);
            }
            JCuda.cudaDeviceSynchronize();
            network.tensorOP.mul(xt, 1.0f / scale_factor, xt);
            //			Tensor result = vae.decodeCode(xt);
            //			xt.showDM("xt");
            Tensor result = vae.decode(xt);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
//            showImgs("/omega/test/sd/", result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor score, MMDiT network, SD_VAE vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);

            Tensor sample = iddpm.p_sample_mean(network, noiseInput, noise, condInput, t, score);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor score, MMDiT network, VA_VAE vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor,Tensor latend_mean,Tensor latend_std) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);

            Tensor sample = iddpm.p_sample_mean(network, noiseInput, noise, condInput, t, score);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);
            iddpm.latend_un_norm(sample, latend_mean, latend_std);
            
            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor score, PixArtDiT network, SD_VAE vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);

            Tensor sample = iddpm.p_sample_mean(network, noiseInput, noise, condInput, t, score);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);

            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin,Tensor predMean,Tensor predVar, DiT network, VQVAE2 vae,IDDPM iddpm, String[] labels,String testPath) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            
            Tensor sample = iddpm.p_sample(network, cos, sin, noiseInput, noise, condInput, t, predMean, predVar);
            
            JCuda.cudaDeviceSynchronize();
            float scale_factor = 0.18215f;
            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin,Tensor predMean,Tensor predVar, DiT_ORG network, VQVAE2 vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            
            Tensor sample = iddpm.p_sample(network, cos, sin, noiseInput, noise, condInput, t, predMean, predVar);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin,Tensor predMean,Tensor predVar, DiT_ORG network, SD_VAE vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            
            Tensor sample = iddpm.p_sample(network, cos, sin, noiseInput, noise, condInput, t, predMean, predVar);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor predMean,Tensor predVar, PixArtDiT network, SD_VAE vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            
            Tensor sample = iddpm.p_sample(network, noiseInput, noise, condInput, t, predMean, predVar);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin,Tensor predMean,Tensor predVar, PixArtDiT network, SD_VAE vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            
            Tensor sample = iddpm.p_sample(network, cos, sin, noiseInput, noise, condInput, t, predMean, predVar);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin,Tensor predMean,Tensor predVar, MMDiT_RoPE network, SD_VAE vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            
            Tensor sample = iddpm.p_sample(network, cos, sin, noiseInput, noise, condInput, t, predMean, predVar);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin, Tensor score, MMDiT_RoPE network, SD_VAE vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);

            Tensor sample = iddpm.p_sample_mean(network, cos, sin, noiseInput, noise, condInput, t, score);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin, Tensor score, MMDiT_RoPE network, SD_VAE vae,IDDPM iddpm, String[] labels,String testPath,Tensor latendMean,Tensor latendStd,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);

            Tensor sample = iddpm.p_sample_mean(network, cos, sin, noiseInput, noise, condInput, t, score);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);
            
            iddpm.latend_un_norm(sample, latendMean, latendStd);
            
            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin, Tensor score, MMDiT_RoPE network, VA_VAE vae,IDDPM iddpm, String[] labels,String testPath,Tensor latendMean,Tensor latendStd,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);

            Tensor sample = iddpm.p_sample_mean(network, cos, sin, noiseInput, noise, condInput, t, score);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);
            
            iddpm.latend_un_norm(sample, latendMean, latendStd);
            
            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin, Tensor score, DiT_ORG2 network, SD_VAE vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            
            Tensor sample = iddpm.p_sample_mean(network, cos, sin, noiseInput, noise, condInput, t, score);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void test_MMDiT_RoPE_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin, Tensor score, MMDiT_RoPE network, SD_VAE vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            
            Tensor sample = iddpm.p_sample_mean(network, cos, sin, noiseInput, noise, condInput, t, score);
            
            JCuda.cudaDeviceSynchronize();

            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_SRA_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin,Tensor predMean,Tensor predVar, DiT_SRA network, VQVAE2 vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            
            Tensor sample = iddpm.p_sample(network, cos, sin, noiseInput, noise, condInput, t, predMean, predVar);
            
            JCuda.cudaDeviceSynchronize();
//            float scale_factor = 0.18215f;
            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testDiT_ORG_SRA_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor cos,Tensor sin,Tensor predMean,Tensor predVar, DiT_ORG_SRA network, VQVAE2 vae,IDDPM iddpm, String[] labels,String testPath,float scale_factor) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            
            Tensor sample = iddpm.p_sample(network, cos, sin, noiseInput, noise, condInput, t, predMean, predVar);
            
            JCuda.cudaDeviceSynchronize();
//            float scale_factor = 0.18215f;
            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static void testSD_IDDPM(String it, Tensor noiseInput,Tensor noise, Tensor t, Tensor condInput,Tensor predMean,Tensor predVar, DiffusionUNetCond2 network, VQVAE2 vae,IDDPM iddpm, String[] labels,String testPath) {
        try {
            
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            
            Tensor sample = iddpm.p_sample(network, noiseInput, noise, condInput, t, predMean, predVar);
            
            JCuda.cudaDeviceSynchronize();
            float scale_factor = 0.18215f;
            network.tensorOP.mul(sample, 1.0f / scale_factor, sample);

            Tensor result = vae.decode(sample);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            //			System.err.println("in");
            /**
             * print image
             */
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
//            showImgs("H:\\vae_dataset\\anime_test256\\dit_test2\\", result, it, mean, std, labels);
            showImgs(testPath, result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public static String output2TXT(Tensor output, RNNDataLoader trainData) {
        String txt = "";
        //		output.showDMByNumber(0);
        OneHotDataLoader tr = (OneHotDataLoader) trainData;
        for (int i = 0; i < output.number; i++) {
            int charIndex = pickTopN(output.getByNumber(i), 1);
            char c = tr.dictionaryData[charIndex];
            txt += c;
        }
        return txt;
    }

    public static int pickTopN(float[] x, int n) {
        float[] sort = Arrays.copyOf(x, x.length);
        Arrays.sort(sort);
        float[] topN = Arrays.copyOfRange(sort, sort.length - n, sort.length);
        float v = topN[RandomUtils.getRandomNumber(topN)];
        for (int i = 0; i < x.length; i++) {
            if (v == x[i]) {
                return i;
            }
        }
        return 0;
    }

    public YoloLabelUtils dataEnhanceInstance() {
        if (u == null) {
            u = new YoloLabelUtils(1, 4);
        }
        return u;
    }

    @Override
    public void train(BaseData trainingData) {
        // TODO Auto-generated method stub
        try {
            //			CUDAModules.initCUDAFunctions();
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = new Tensor(batchSize, 1, 1, trainingData.labelSize, true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = MathUtils.randomInts(trainingData.number, this.batchSize);
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    //				for(int it = 0;it<1;it++) {
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    long start = System.nanoTime();
                    this.loss.clear();
                    this.lossDiff.clear();
                    trainingData.getRandomData(indexs[it], input, label);
                    input.hostToDevice();
                    label.hostToDevice();
                    //					input.showDM();
                    //					long output_start = System.nanoTime();
                    /**
                     * forward

                     */
                    Tensor output = this.network.forward(input);
                    //					System.out.println(JsonUtils.toJson(output.data));
                    //					System.out.println("output1:"+(System.nanoTime() - output_start) / 1e6 + "ms.");
                    //					output.syncHost();
                    //					System.out.println(JsonUtils.toJson(output.data));
                    //					System.out.println("output2:"+(System.nanoTime() - output_start) / 1e6 + "ms.");
                    /**
                     * loss

                     */
                    this.loss = this.network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = this.network.lossDiff(output, label);
                    //					System.out.println("=========>:"+JsonUtils.toJson(lossDiff.data));
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    //					long back_start = System.nanoTime();
                    lossDiff.hostToDevice();
                    /**
                     * back

                     */
                    this.network.back(this.lossDiff);
                    /**
                     * update

                     */
                    this.network.update();
                    output.syncHost();
                    //					System.out.println("back:"+(System.nanoTime() - back_start) / 1e6 + "ms.");
                    float error = this.accuracy(output, label, trainingData.labelSet);
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") accuracy:{" + error + "%} currentError:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    //					/**
                    //					 * update learning rate
                    //					 */
                    //					this.updateLR();
                    this.batchIndex++;
                }
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
            //			System.out.println(JsonUtils.toJson(this.network.layerList));
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    @Override
    public void train(BaseData trainingData, BaseData testData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = new Tensor(batchSize, 1, 1, trainingData.labelSize, true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = MathUtils.randomInts(trainingData.number, this.batchSize);
                this.network.RUN_MODEL = RunModel.TRAIN;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    long start = System.nanoTime();
                    //					this.loss.clear();
                    //
                    //					this.lossDiff.clear();
                    trainingData.getRandomData(indexs[it], input, label);
                    input.hostToDevice();
                    label.hostToDevice();
                    //					input.showDM();
                    //					long output_start = System.nanoTime();
                    /**
                     * forward

                     */
                    Tensor output = this.network.forward(input);
                    //					System.out.println(JsonUtils.toJson(output.data));
                    //					System.out.println("output1:"+(System.nanoTime() - output_start) / 1e6 + "ms.");
                    //					System.out.println(JsonUtils.toJson(output.data));
                    //					System.out.println("output2:"+(System.nanoTime() - output_start) / 1e6 + "ms.");
                    /**
                     * loss

                     */
                    this.loss = this.network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = this.network.lossDiff(output, label);
                    //					System.out.println(JsonUtils.toJson(label.syncHost()));
                    //
                    //					System.out.println(JsonUtils.toJson(output.syncHost()));
                    //
                    //					System.out.println(JsonUtils.toJson(this.lossDiff.syncHost()));
                    //					System.out.println("=========>:"+JsonUtils.toJson(lossDiff.data));
                    //					long back_start = System.nanoTime();
                    //					loss.hostToDevice();
                    //					lossDiff.hostToDevice();
                    /**
                     * back

                     */
                    this.network.back(this.lossDiff);
                    /**
                     * update

                     */
                    this.network.update();
                    JCudaDriver.cuCtxSynchronize();
                    //					System.out.println("back:"+(System.nanoTime() - back_start) / 1e6 + "ms.");
                    output.syncHost();
                    float error = this.accuracy(output, label, trainingData.labelSet);
                    /**
                     * current time error

                     */
                    this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") accuracy:{" + error + "%} currentError:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    //					/**
                    //					 * update learning rate
                    //					 */
                    //					this.updateLR();
                    this.batchIndex++;
                }
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
                /**
                 * vail data test

                 */
                this.test(testData, this.batchSize);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
            //			System.out.println(JsonUtils.toJson(this.network.layerList));
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    @Override
    public void train(BaseData trainingData, BaseData validata, BaseData testData) {
        // TODO Auto-generated method stub
    }

    public void train(BaseData trainingData, BaseData validata, float[] mean, float[] std) {
        // TODO Auto-generated method stub
        try {
            //			CUDAModules.initCUDAFunctions();
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = new Tensor(batchSize, 1, 1, trainingData.labelSize, true);
            Tensor transData = new Tensor(trainingData.number, trainingData.channel, trainingData.height, trainingData.width);
            Tensor vail_input = new Tensor(batchSize, validata.channel, validata.height, validata.width, true);
            Tensor vail_label = new Tensor(batchSize, 1, 1, validata.labelSize, true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                transforms(trainingData.input, transData, mean, std);
                this.trainIndex = i + 1;
                int[][] indexs = MathUtils.randomInts(trainingData.number, this.batchSize);
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.randomData(indexs[it], transData.data, input, label);
                    input.hostToDevice();
                    label.hostToDevice();
                    /**
                     * forward

                     */
                    Tensor output = this.network.forward(input);
                    /**
                     * loss

                     */
                    this.loss = this.network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = this.network.lossDiff(output, label);
                    /**
                     * back

                     */
                    this.network.back(this.lossDiff);
                    /**
                     * update

                     */
                    this.network.update();
                    output.syncHost();
                    float error = this.accuracy(output, label, trainingData.labelSet);
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") accuracy:{" + error + "%} train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * vail data test

                 */
                float vail_loss = this.testAndLoss(validata, vail_input, vail_label, this.batchSize);
                /**
                 * update learning rate

                 */
                this.updateLR(vail_loss);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void train(BaseDataLoader trainingData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            this.dataSize = trainingData.number;
            //			/**
            //			 * normalize vailSet
            //			 */
            //			DataTransforms.normalize(validata.input, mean, std);
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = new Tensor(batchSize, 1, 1, trainingData.labelSize, true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input, label);
                    //					System.out.println(JsonUtils.toJson(label.data));
                    //					input.hostToDevice();
                    //
                    //					label.hostToDevice();
                    /**
                     * forward

                     */
                    Tensor output = this.network.forward(input);
                    //					System.out.println(JsonUtils.toJson(output.syncHost()));
                    /**
                     * loss

                     */
                    this.loss = this.network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = this.network.lossDiff(output, label);
                    /**
                     * back

                     */
                    this.network.back(this.lossDiff);
                    /**
                     * update

                     */
                    this.network.update();
                    //					output.syncHost();
                    //					float error = this.accuracy(output, label, trainingData.labelSet);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") accuracy:{" + error + "%} train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                //				/**
                //				 * vail data test
                //				 */
                //				float vail_loss = this.testAndLoss(validata, vail_input, vail_label, this.batchSize);
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void train(BaseDataLoader trainingData, BaseDataLoader valiData, BaseCheck check) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = trainingData.initLabelTensor();
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.network.RUN_MODEL = RunModel.TRAIN;
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    this.loss.clear();
                    this.lossDiff.clear();
                    /**
                     * 读取训练数据

                     */
                    trainingData.loadData(indexs[it], input, label);
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    /**
                     * loss

                     */
                    Tensor loss = this.network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, label);
                    /**
                     * back

                     */
                    network.back(lossDiff);
                    /**
                     * update

                     */
                    this.network.update();
                    if (loss.isHasGPU()) {
                        loss.syncHost();
                    }
                    float accuracy = check.check(output, label, trainingData.labelSet, false);
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") (loss:" + loss.getByIndex(0, 0, 0, 0) + ") (accuracy:" + accuracy / batchSize * 100 + "%) [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
                if (this.trainIndex % 10 == 0) {
                    System.out.println("----------------testing start----------------");
                    this.testAndLoss(valiData, input, label, this.batchSize, check);
                    System.out.println("----------------testing finish---------------");
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainObjectRecognition(BaseData trainingData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = new Tensor(batchSize, 1, 1, trainingData.labelSize, true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = MathUtils.randomInts(trainingData.number, this.batchSize);
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    this.loss.clear();
                    this.lossDiff.clear();
                    trainingData.getRandomData(indexs[it], input, label);
                    input.hostToDevice();
                    label.hostToDevice();
                    //					input.showDM();
                    //					long output_start = System.nanoTime();
                    /**
                     * forward

                     */
                    Tensor output = this.network.forward(input);
                    //					System.out.println(JsonUtils.toJson(output.data));
                    //					System.out.println("output1:"+(System.nanoTime() - output_start) / 1e6 + "ms.");
                    //					output.syncHost();
                    //					System.out.println(JsonUtils.toJson(output.data));
                    //					System.out.println("output2:"+(System.nanoTime() - output_start) / 1e6 + "ms.");
                    /**
                     * loss

                     */
                    this.loss = this.network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = this.network.lossDiff(output, label);
                    //					System.out.println("=========>:"+JsonUtils.toJson(lossDiff.data));
                    //					long back_start = System.nanoTime();
                    /**
                     * back

                     */
                    this.network.back(this.lossDiff);
                    /**
                     * update

                     */
                    this.network.update();
                    //					JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    //					System.out.println("back:"+(System.nanoTime() - back_start) / 1e6 + "ms.");
                    //					float error = 0.0f;
                    //
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
            //			System.out.println(JsonUtils.toJson(this.network.layerList));
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainObjectRecognition(BaseData trainingData, BaseData validata) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = new Tensor(batchSize, 1, 1, trainingData.labelSize, true);
            Tensor vail_input = new Tensor(batchSize, validata.channel, validata.height, validata.width, true);
            Tensor vail_label = new Tensor(batchSize, 1, 1, validata.labelSize, true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.network.RUN_MODEL = RunModel.TRAIN;
                this.trainIndex = i + 1;
                int[][] indexs = MathUtils.randomInts(trainingData.number, this.batchSize);
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    this.loss.clear();
                    this.lossDiff.clear();
                    trainingData.getRandomData(indexs[it], input, label);
                    input.hostToDevice();
                    label.hostToDevice();
                    /**
                     * forward

                     */
                    Tensor output = this.network.forward(input);
                    /**
                     * loss

                     */
                    this.loss = this.network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = this.network.lossDiff(output, label);
                    /**
                     * back

                     */
                    this.network.back(this.lossDiff);
                    /**
                     * update

                     */
                    this.network.update();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    //
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
                if (this.trainIndex % 100 == 0) {
                    System.out.println("----------------testing start----------------");
                    this.testObjectRecognition(validata, vail_input, vail_label, this.batchSize);
                    System.out.println("----------------testing finish---------------");
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    //	public static void main(String[] args) {
    //
    //		try {
    //
    //			int N = 2;
    //			int C = 3;
    //			int H = 4;
    //			int W = 4;
    //			int T = 10;
    //			float beta_1 = 1e-4f;
    //			float beta_T = 0.02f;
    //
    //			Tensor noiseInput = new Tensor(N, C, H, W, true);
    //
    //			Tensor t = new Tensor(N, 1, 1, 1, true);
    //
    //			testGaussianDiffusion(noiseInput, t, T, beta_1, beta_T);
    //
    //		} catch (Exception e) {
    //			// TODO: handle exception
    //			e.printStackTrace();
    //		}
    //
    //	}
    //	public void testGaussianDiffusion(String it,int ddim_timesteps,Tensor noiseInput,Tensor noise) {
    //
    //		try {
    //
    //			DuffsionUNet network = (DuffsionUNet) this.network;
    //
    //			float beta_1 = 1e-4f;
    //			float beta_T = 0.02f;
    //			int T = 1000;
    //			float[] mean = new float[] {0.5f, 0.5f, 0.5f};
    //			float[] std = new float[] {0.5f, 0.5f, 0.5f};
    //
    ////			Tensor noiseInput = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
    //
    //			Tensor t = new Tensor(batchSize, 1, 1, 1, true);
    //
    ////			RandomUtils.gaussianRandom(noiseInput);
    //
    //			float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
    //			float[] alphas = MatrixOperation.subtraction(1, betas);
    //			float[] alphas_bar = MatrixUtils.cumprod(alphas);
    //
    //			int step = T / ddim_timesteps;
    //
    //			float[] ddim_timestep_seq = MatrixUtils.range(0, T, step, 1);
    //
    //			float[] ddim_timestep_prev_seq = new float[ddim_timestep_seq.length];
    //
    //			for(int i = 1;i<ddim_timestep_seq.length;i++) {
    //				ddim_timestep_prev_seq[i] = ddim_timestep_seq[i - 1];
    //			}
    //			int[] t_data = new int[batchSize];
    //			int[] prev_t_data = new int[batchSize];
    //			for(int timestep = ddim_timesteps - 1;timestep>=0;timestep--) {
    //				for(int i = 0;i<batchSize;i++) {
    //					t_data[i] = (int) ddim_timestep_seq[timestep];
    //					prev_t_data[i] = (int) ddim_timestep_prev_seq[timestep];
    //				}
    //				t.setData(t_data);
    //
    //				Tensor eps = noise;
    ////				eps.showDMByOffset(0, 100);
    //				float[] exsa1 = MatrixUtils.gather(alphas_bar, t_data);
    //
    //				float[] exsa2 = MatrixUtils.gather(alphas_bar, prev_t_data);
    //
    //				prev_mean_from_eps(noiseInput, eps, exsa1, exsa2, 1, timestep);
    //
    //				noiseInput.hostToDevice();
    //
    //				if(timestep == 100) {
    //					MatrixOperation.clampSelf(noiseInput.data, -1, 1);
    //
    //					/**
    //					 * print image
    //					 */
    //					showImgs("H:\\voc\\gan_anime\\duffsion_test\\", noiseInput, it+"_100");
    //				}
    //
    //			}
    //
    //			MatrixOperation.clampSelf(noiseInput.data, -1, 1);
    //
    //			/**
    //			 * print image
    //			 */
    //			showImgs("H:\\voc\\gan_anime\\duffsion_test\\", noiseInput, it);
    //
    //		} catch (Exception e) {
    //			// TODO: handle exception
    //			e.printStackTrace();
    //		}
    //
    //	}
    public void trainObjectRecognition(BaseData trainingData, BaseData validata, boolean dataEnhance) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = new Tensor(batchSize, 1, 1, trainingData.labelSize, true);
            Tensor vail_input = new Tensor(batchSize, validata.channel, validata.height, validata.width, true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.network.RUN_MODEL = RunModel.TRAIN;
                this.trainIndex = i + 1;
                int[][] indexs = MathUtils.randomInts(trainingData.number, this.batchSize);
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    this.loss.clear();
                    this.lossDiff.clear();
                    trainingData.getRandomData(indexs[it], input, label);
                    /**
                     * 数据增强

                     */
                    if (dataEnhance) {
                        dataEnhanceInstance().transforms(input, label);
                        YoloLabelUtils.formatToYolo(label, input.height, input.width);
                    }
                    input.hostToDevice();
                    label.hostToDevice();
                    /**
                     * forward

                     */
                    Tensor output = this.network.forward(input);
                    /**
                     * loss

                     */
                    this.loss = this.network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = this.network.lossDiff(output, label);
                    /**
                     * back

                     */
                    this.network.back(this.lossDiff);
                    /**
                     * update

                     */
                    this.network.update();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    //
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
                if (this.trainIndex % 100 == 0) {
                    System.out.println("----------------testing start----------------");
                    this.testObjectRecognition(validata, vail_input, label, this.batchSize);
                    System.out.println("----------------testing finish---------------");
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainObjectRecognition(DetectionDataLoader trainingData, DetectionDataLoader valiData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            this.dataSize = trainingData.number;
            Yolo network = (Yolo) this.network;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = trainingData.initLabelTensor();
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.network.RUN_MODEL = RunModel.TRAIN;
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    this.loss.clear();
                    this.lossDiff.clear();
                    /**
                     * 读取训练数据

                     */
                    trainingData.loadData(indexs[it], input, label);
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    /**
                     * loss

                     */
                    this.network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, label);
                    /**
                     * back

                     */
                    network.back(lossDiff);
                    /**
                     * update

                     */
                    this.network.update();
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
                if (this.trainIndex % 100 == 0) {
                    System.out.println("----------------testing start----------------");
                    this.testObjectRecognition(valiData, input, label, this.batchSize);
                    System.out.println("----------------testing finish---------------");
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainObjectRecognitionOutputs(BaseData trainingData, BaseData valiData, boolean dataEnhance) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            OutputsNetwork network = (OutputsNetwork) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = new Tensor(batchSize, 1, 1, trainingData.labelSize);
            Tensor vail_input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.network.RUN_MODEL = RunModel.TRAIN;
                this.trainIndex = i + 1;
                int[][] indexs = MathUtils.randomInts(trainingData.number, this.batchSize);
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    this.loss.clear();
                    this.lossDiff.clear();
                    trainingData.getRandomData(indexs[it], input, label);
                    /**
                     * 数据增强

                     */
                    if (dataEnhance) {
                        dataEnhanceInstance().transforms(input, label);
                        YoloLabelUtils.formatToYoloV3(label, input.height, input.width);
                    }
                    input.hostToDevice();
                    label.hostToDevice();
                    /**
                     * forward

                     */
                    network.forward(input);
                    /**
                     * loss

                     */
                    network.loss(label);
                    /**
                     * loss diff

                     */
                    Tensor[] lossDiffs = network.lossDiff(label);
                    /**
                     * back

                     */
                    network.back(lossDiffs);
                    /**
                     * update

                     */
                    this.network.update();
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
                if (this.trainIndex % 100 == 0) {
                    System.out.println("----------------testing start----------------");
                    this.testObjectRecognitionOutputs(valiData, vail_input, label, this.batchSize);
                    System.out.println("----------------testing finish---------------");
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainObjectRecognitionOutputs(BaseDataLoader trainingData, BaseDataLoader valiData, boolean dataEnhance) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            OutputsNetwork network = (OutputsNetwork) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = new Tensor(batchSize, 1, 1, trainingData.labelSize, true);
            Tensor vail_input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor vail_label = new Tensor(batchSize, 1, 1, valiData.labelSize, true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.network.RUN_MODEL = RunModel.TRAIN;
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    this.loss.clear();
                    this.lossDiff.clear();
                    trainingData.loadData(indexs[it], input, label);
                    /**
                     * 数据增强

                     */
                    if (dataEnhance) {
                        dataEnhanceInstance().transforms(input, label);
                        YoloLabelUtils.formatToYolo(label, input.height, input.width);
                    }
                    input.hostToDevice();
                    label.hostToDevice();
                    /**
                     * forward

                     */
                    network.forward(input);
                    /**
                     * loss

                     */
                    network.loss(label);
                    System.out.println("in--------------->");
                    /**
                     * loss diff

                     */
                    Tensor[] lossDiffs = network.lossDiff(label);
                    /**
                     * back

                     */
                    network.back(lossDiffs);
                    /**
                     * update

                     */
                    this.network.update();
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
                if (this.trainIndex % 100 == 0) {
                    System.out.println("----------------testing start----------------");
                    this.testObjectRecognitionOutputs(valiData, vail_input, vail_label, this.batchSize);
                    System.out.println("----------------testing finish---------------");
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainObjectRecognitionOutputs(DetectionDataLoader trainingData, DetectionDataLoader valiData) {
        // TODO Auto-generated method stub
        try {
            //			CUDAModules.initCUDAFunctions();
            OutputsNetwork network = (OutputsNetwork) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = trainingData.initLabelTensor();
            Tensor vail_input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                if (this.trainIndex == 2) {
                    this.network.unfreeze();
                }
                this.network.RUN_MODEL = RunModel.TRAIN;
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    this.loss.clear();
                    this.lossDiff.clear();
                    trainingData.loadData(indexs[it], input, label);
                    /**
                     * forward

                     */
                    network.forward(input);
                    /**
                     * loss

                     */
                    network.loss(label);
                    /**
                     * loss diff

                     */
                    Tensor[] lossDiffs = network.lossDiff(label);
                    /**
                     * back

                     */
                    network.back(lossDiffs);
                    /**
                     * update
                     */
                    this.network.update();
                    String msg = "training[" + this.trainIndex + "]{" + (it + 1) + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                /**
                 * update learning rate
                 */
                this.updateLR(this.lr_step);
                if (this.trainIndex % 100 == 0) {
                    System.out.println("----------------testing start----------------");
                    this.testObjectRecognitionOutputs(valiData, vail_input, label, this.batchSize);
                    System.out.println("----------------testing finish---------------");
                }
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void testRNN(Tensor input) {
        try {
            CUDAModules.initCUDAFunctions();
            /**
             * forward

             */
            Tensor output = this.network.forward(input);
            output.showDM();
            /**
             * loss diff

             */
            float[] ld = MatrixUtils.one(output.dataLength);
            this.lossDiff = new Tensor(output.number, output.channel, output.height, output.width, ld, true);
            /**
             * back

             */
            this.network.back(this.lossDiff);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainRNN(RNNDataLoader trainingData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(trainingData.time * batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = trainingData.initLabelTensor();
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.network.RUN_MODEL = RunModel.TRAIN;
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    this.loss.clear();
                    this.lossDiff.clear();
                    /**
                     * 读取训练数据

                     */
                    trainingData.loadData(indexs[it], input, label);
                    //					System.out.println(output2TXT(input, trainingData));
                    /**
                     * forward

                     */
                    Tensor output = this.network.forward(input);
                    /**
                     * loss

                     */
                    this.loss = this.network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, label);
                    //					System.out.println(JsonUtils.toJson(output.syncHost()));
                    //					GradClipping.gradClipping(this.lossDiff, 1e-7f);
                    /**
                     * back

                     */
                    this.network.back(this.lossDiff);
                    /**
                     * grad clipping

                     */
                    //					this.gradClipping(this.network);
                    /**
                     * update

                     */
                    this.network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / input.number;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / input.number;
                    }
                    //					train_loss += this.currentError;
                    output.syncHost();
                    float error = this.accuracy(output, label);
                    //					if(error > 99) {
                    //						break;
                    //					}
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") accuracy:{" + error + "%} train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainSeg(BaseDataLoader trainingData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = new Tensor(batchSize, 1, this.network.getHeight(), this.network.getWidth(), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input, label);
                    /**
                     * forward

                     */
                    Tensor output = this.network.forward(input);
                    /**
                     * loss

                     */
                    this.loss = this.network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = this.network.lossDiff(output, label);
                    /**
                     * back

                     */
                    this.network.back(this.lossDiff);
                    /**
                     * update

                     */
                    this.network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public Map<String, float[]> initGussianDiffusionTest(Tensor x_t, int T, float beta_1, float beta_T) {
        Map<String, float[]> result = new HashMap<String, float[]>();
        float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
        float[] alphas = MatrixOperation.subtraction(1, betas);
        float[] alphas_bar = MatrixUtils.cumprod(alphas);
        float[] alphas_bar_prev = new float[alphas_bar.length];
        alphas_bar_prev[0] = 1.0f;
        for (int i = 1; i < alphas_bar_prev.length; i++) {
            alphas_bar_prev[i] = alphas_bar[i - 1];
        }
        float[] sqrt_recip_alphas_bar = new float[alphas_bar.length];
        float[] sqrt_recipm1_alphas_bar = new float[alphas_bar.length];
        float[] posterior_var = new float[alphas_bar.length];
        float[] posterior_log_var_clipped = new float[alphas_bar.length];
        float[] posterior_mean_coef1 = new float[alphas_bar.length];
        float[] posterior_mean_coef2 = new float[alphas_bar.length];
        float[] model_log_var = new float[alphas_bar.length];
        for (int i = 0; i < alphas_bar.length; i++) {
            sqrt_recip_alphas_bar[i] = (float) Math.sqrt(1 / alphas_bar[i]);
            sqrt_recipm1_alphas_bar[i] = (float) Math.sqrt(1 / alphas_bar[i] - 1);
            posterior_var[i] = betas[i] * (1 - alphas_bar_prev[i]) / (1 - alphas_bar[i]);
            if (i == 0) {
                posterior_log_var_clipped[i] = (float) Math.log(betas[1] * (1 - alphas_bar_prev[1]) / (1 - alphas_bar[1]));
            } else {
                posterior_log_var_clipped[i] = (float) Math.log(posterior_var[i]);
            }
            posterior_mean_coef1[i] = (float) (Math.sqrt(alphas_bar_prev[i]) * betas[i] / (1 - alphas_bar[i]));
            posterior_mean_coef2[i] = (float) (Math.sqrt(alphas[i]) * (1 - alphas_bar_prev[i]) / (1 - alphas_bar[i]));
            if (i == 0) {
                model_log_var[i] = (float) Math.log(betas[1] * (1 - alphas_bar_prev[1]) / (1 - alphas_bar[1]));
            } else {
                model_log_var[i] = (float) Math.log(betas[i]);
            }
        }
        float[] posterior_mean = new float[x_t.dataLength];
        result.put("model_log_var", model_log_var);
        result.put("sqrt_recip_alphas_bar", sqrt_recip_alphas_bar);
        result.put("sqrt_recipm1_alphas_bar", sqrt_recipm1_alphas_bar);
        result.put("posterior_mean_coef1", posterior_mean_coef1);
        result.put("posterior_mean_coef2", posterior_mean_coef2);
        result.put("posterior_mean", posterior_mean);
        return result;
    }

    public void testGaussianDiffusion(Tensor x_t, Tensor t, int T, float beta_1, float beta_T, Map<String, float[]> params, float[] mean, float[] std) {
        try {
            DiffusionUNet network = (DiffusionUNet) this.network;
            RandomUtils.gaussianRandom(x_t);
            float[] model_log_var = params.get("model_log_var");
            float[] sqrt_recip_alphas_bar = params.get("sqrt_recip_alphas_bar");
            float[] sqrt_recipm1_alphas_bar = params.get("sqrt_recipm1_alphas_bar");
            float[] posterior_mean_coef1 = params.get("posterior_mean_coef1");
            float[] posterior_mean_coef2 = params.get("posterior_mean_coef2");
            float[] posterior_mean = params.get("posterior_mean");
            for (int timestep = T - 1; timestep >= 0; timestep--) {
                int[] t_data = MatrixUtils.valInt(x_t.number, timestep);
                float[] model_log_var_t = MatrixUtils.gather(model_log_var, t_data);
                float[] exsa1 = MatrixUtils.gather(sqrt_recip_alphas_bar, t_data);
                float[] exsa2 = MatrixUtils.gather(sqrt_recipm1_alphas_bar, t_data);
                float[] posterior_mean_coef1_t = MatrixUtils.gather(posterior_mean_coef1, t_data);
                float[] posterior_mean_coef2_t = MatrixUtils.gather(posterior_mean_coef2, t_data);
                //				float[] posterior_log_var_clipped_t = MatrixUtils.gather(posterior_log_var_clipped, t_data);
                t.setData(t_data);
                Tensor eps = network.forward(x_t, t);
                predict_xstart_from_eps(x_t, t, eps, exsa1, exsa2, posterior_mean_coef1_t, posterior_mean_coef2_t, posterior_mean);
                decodeXT(posterior_mean, model_log_var_t, x_t, timestep);
                System.out.println(timestep);
            }
            MatrixOperation.clampSelf(x_t.data, -1, 1);
            /**
             * print image

             */
            showImgs("H:\\voc\\gan_anime\\duffsion_test\\", x_t);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void decodeXT(float[] mean, float[] log_var, Tensor x_t, int it) {
        for (int b = 0; b < x_t.number; b++) {
            for (int i = 0; i < x_t.getOnceSize(); i++) {
                int idx = b * x_t.getOnceSize() + i;
                if (it == 0) {
                    x_t.data[idx] = mean[idx];
                } else {
                    x_t.data[idx] = (float) (mean[idx] + Math.exp(0.5 * log_var[b]) * RandomUtils.randomGaussianFloat());
                }
            }
        }
        x_t.hostToDevice();
    }

    public void predict_xstart_from_eps(Tensor x_t, Tensor t, Tensor eps, float[] sqrt_recip_alphas_bar, float[] sqrt_recipm1_alphas_bar, float[] posterior_mean_coef1, float[] posterior_mean_coef2, float[] posterior_mean) {
        float[] eps_data = eps.syncHost();
        for (int b = 0; b < x_t.number; b++) {
            for (int i = 0; i < x_t.getOnceSize(); i++) {
                int idx = b * x_t.getOnceSize() + i;
                float x_0 = sqrt_recip_alphas_bar[b] * x_t.data[idx] - sqrt_recipm1_alphas_bar[b] * eps_data[idx];
                posterior_mean[idx] = posterior_mean_coef1[b] * x_0 - posterior_mean_coef2[b] * x_t.data[idx];
            }
        }
    }

    public void sample_prev_timestep(SDImageDataLoader trainingData, TinyVQVAE2 vae, Tensor xt, Tensor t, Tensor x0, int timestep, float[] a, float[] b, float[] betas, float[] alphas, float[] alphas_bar) {
        for (int i = 0; i < xt.number; i++) {
            t.data[i] = timestep;
        }
        t.hostToDevice();
        DiffusionUNet network = (DiffusionUNet) this.network;
        Tensor noisePred = network.forward(xt, t);
        noisePred.syncHost();
        //		if(x0 != null) {
        //
        //			trainingData.unNoise(a, b, xt, noisePred, x0);
        //
        //			TensorOP.clamp(x0, -1, 1, x0);
        //
        //		}
        JCuda.cudaDeviceSynchronize();
        if (timestep > 0) {
            System.err.println("timestep:" + timestep);
            float var = (1.0f - alphas_bar[timestep - 1]) / (1.0f - alphas_bar[timestep]) * betas[timestep];
            float sigma = (float) Math.pow(var, 0.5);
            float[] noise = RandomUtils.gaussianRandom(noisePred.dataLength, 1.0f);
            for (int i = 0; i < xt.dataLength; i++) {
                xt.data[i] = (float) ((xt.data[i] - (betas[timestep] * noisePred.data[i]) / b[timestep]) / Math.sqrt(alphas[timestep])) + sigma * noise[i];
            }
        } else {
            /**
             * mean

             */
            for (int i = 0; i < xt.dataLength; i++) {
                xt.data[i] = (float) ((xt.data[i] - (betas[timestep] * noisePred.data[i]) / b[timestep]) / Math.sqrt(alphas[timestep]));
            }
        }
        xt.hostToDevice();
    }

    public void sample_prev_timestep(DiffusionUNetCond network, SDImageDataLoader trainingData, TinyVQVAE2 vae, Tensor condInput, Tensor xt, Tensor t, Tensor x0, int timestep, float[] a, float[] b, float[] betas, float[] alphas, float[] alphas_bar) {
        for (int i = 0; i < xt.number; i++) {
            t.data[i] = timestep;
        }
        t.hostToDevice();
        Tensor noisePred = network.forward(xt, t, condInput);
        noisePred.syncHost();
        //		if(x0 != null) {
        //
        //			trainingData.unNoise(a, b, xt, noisePred, x0);
        //
        //			TensorOP.clamp(x0, -1, 1, x0);
        //
        //		}
        JCuda.cudaDeviceSynchronize();
        if (timestep > 0) {
            System.err.println("timestep:" + timestep);
            float var = (1.0f - alphas_bar[timestep - 1]) / (1.0f - alphas_bar[timestep]) * betas[timestep];
            float sigma = (float) Math.pow(var, 0.5);
            float[] noise = RandomUtils.gaussianRandom(noisePred.dataLength, 1.0f);
            for (int i = 0; i < xt.dataLength; i++) {
                xt.data[i] = (float) ((xt.data[i] - (betas[timestep] * noisePred.data[i]) / b[timestep]) / Math.sqrt(alphas[timestep])) + sigma * noise[i];
            }
        } else {
            /**
             * mean

             */
            for (int i = 0; i < xt.dataLength; i++) {
                xt.data[i] = (float) ((xt.data[i] - (betas[timestep] * noisePred.data[i]) / b[timestep]) / Math.sqrt(alphas[timestep]));
            }
        }
        xt.hostToDevice();
    }

    public void prev_mean_from_eps(Tensor xt, Tensor t, float[] alphas_bar, float[] alphas_bar_prev, float eta, int timestep) {
        DiffusionUNet network = (DiffusionUNet) this.network;
        //		xt.showDMByOffset(0, 100);
        Tensor eps = network.forward(xt, t);
        float[] eps_data = eps.syncHost();
        float[] noise = RandomUtils.gaussianRandom(eps.dataLength, 1.0f);
        //		System.out.println(JsonUtils.toJson(noise));
        //		xt.syncHost();
        //		eps.showDMByOffset(0, 96);
        for (int b = 0; b < xt.number; b++) {
            float sigma_t = (float) (eta * Math.sqrt((1.0f - alphas_bar_prev[b]) / (1.0f - alphas_bar[b]) * (1.0f - alphas_bar[b] / alphas_bar_prev[b])));
            for (int l = 0; l < xt.getOnceSize(); l++) {
                int i = b * xt.getOnceSize() + l;
                float pred_x0 = (float) ((xt.data[i] - Math.sqrt(1.0f - alphas_bar[b]) * eps_data[i]) / Math.sqrt(alphas_bar[b]));
                if (pred_x0 > 1) {
                    pred_x0 = 1;
                } else if (pred_x0 < -1) {
                    pred_x0 = -1;
                }
                float pred_dir_xt = (float) (Math.sqrt(1.0f - alphas_bar_prev[b] - sigma_t * sigma_t) * eps_data[i]);
                xt.data[i] = (float) Math.sqrt(alphas_bar_prev[b]) * pred_x0 + pred_dir_xt + sigma_t * noise[i];
                //				xt.data[i] = (float) (Math.sqrt(alphas_bar_prev[b]) * pred_x0 + pred_dir_xt + sigma_t);
            }
        }
        xt.hostToDevice();
        //		xt.showDMByOffset(0, 100);
    }

    public void prev_mean_from_eps(DiffusionUNetCond network, Tensor xt, Tensor t, float[] alphas_bar, float[] alphas_bar_prev, float eta, int timestep) {
        //		xt.showDMByOffset(0, 100);
        Tensor eps = network.forward(xt, t);
        float[] eps_data = eps.syncHost();
        float[] noise = RandomUtils.gaussianRandom(eps.dataLength, 1.0f);
        //		System.out.println(JsonUtils.toJson(noise));
        //		xt.syncHost();
        //		eps.showDMByOffset(0, 96);
        for (int b = 0; b < xt.number; b++) {
            float sigma_t = (float) (eta * Math.sqrt((1.0f - alphas_bar_prev[b]) / (1.0f - alphas_bar[b]) * (1.0f - alphas_bar[b] / alphas_bar_prev[b])));
            for (int l = 0; l < xt.getOnceSize(); l++) {
                int i = b * xt.getOnceSize() + l;
                float pred_x0 = (float) ((xt.data[i] - Math.sqrt(1.0f - alphas_bar[b]) * eps_data[i]) / Math.sqrt(alphas_bar[b]));
                if (pred_x0 > 1) {
                    pred_x0 = 1;
                } else if (pred_x0 < -1) {
                    pred_x0 = -1;
                }
                float pred_dir_xt = (float) (Math.sqrt(1.0f - alphas_bar_prev[b] - sigma_t * sigma_t) * eps_data[i]);
                xt.data[i] = (float) Math.sqrt(alphas_bar_prev[b]) * pred_x0 + pred_dir_xt + sigma_t * noise[i];
                //				xt.data[i] = (float) (Math.sqrt(alphas_bar_prev[b]) * pred_x0 + pred_dir_xt + sigma_t);
            }
        }
        xt.hostToDevice();
        //		xt.showDMByOffset(0, 100);
    }

    public void prev_mean_from_eps(DiffusionUNetCond network, Tensor xt, Tensor t, Tensor condInput, float[] alphas_bar, float[] alphas_bar_prev, float eta, int timestep) {
        //		xt.showDMByOffset(0, 100);
        Tensor eps = network.forward(xt, t, condInput);
        float[] eps_data = eps.syncHost();
        float[] noise = RandomUtils.gaussianRandom(eps.dataLength, 1.0f);
        //		System.out.println(JsonUtils.toJson(noise));
        //		xt.syncHost();
        //		eps.showDMByOffset(0, 96);
        for (int b = 0; b < xt.number; b++) {
            float sigma_t = (float) (eta * Math.sqrt((1.0f - alphas_bar_prev[b]) / (1.0f - alphas_bar[b]) * (1.0f - alphas_bar[b] / alphas_bar_prev[b])));
            for (int l = 0; l < xt.getOnceSize(); l++) {
                int i = b * xt.getOnceSize() + l;
                //				System.err.println(b+":"+xt.getOnceSize());
                float pred_x0 = (float) ((xt.data[i] - Math.sqrt(1.0f - alphas_bar[b]) * eps_data[i]) / Math.sqrt(alphas_bar[b]));
                if (pred_x0 > 1) {
                    pred_x0 = 1;
                } else if (pred_x0 < -1) {
                    pred_x0 = -1;
                }
                float pred_dir_xt = (float) (Math.sqrt(1.0f - alphas_bar_prev[b] - sigma_t * sigma_t) * eps_data[i]);
                xt.data[i] = (float) Math.sqrt(alphas_bar_prev[b]) * pred_x0 + pred_dir_xt + sigma_t * noise[i];
                //				xt.data[i] = (float) (Math.sqrt(alphas_bar_prev[b]) * pred_x0 + pred_dir_xt + sigma_t);
            }
        }
        xt.hostToDevice();
        //		xt.showDMByOffset(0, 100);
    }

    public void testGaussianDiffusion(String it, int ddim_timesteps, Tensor noiseInput, Tensor t) {
        try {
            float beta_1 = 1e-4f;
            float beta_T = 0.02f;
            int T = 1000;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            //			Tensor noiseInput = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            //
            //			Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            //			RandomUtils.gaussianRandom2(noiseInput, 0, 1);
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            int step = T / ddim_timesteps;
            float[] ddim_timestep_seq = MatrixUtils.range(0, T, step, 1);
            float[] ddim_timestep_prev_seq = new float[ddim_timestep_seq.length];
            for (int i = 1; i < ddim_timestep_seq.length; i++) {
                ddim_timestep_prev_seq[i] = ddim_timestep_seq[i - 1];
            }
            int[] t_data = new int[batchSize];
            int[] prev_t_data = new int[batchSize];
            for (int timestep = ddim_timesteps - 1; timestep >= 0; timestep--) {
                for (int i = 0; i < batchSize; i++) {
                    t.data[i] = ddim_timestep_seq[timestep];
                    t_data[i] = (int) ddim_timestep_seq[timestep];
                    prev_t_data[i] = (int) ddim_timestep_prev_seq[timestep];
                }
                t.hostToDevice();
                float[] exsa1 = MatrixUtils.gather(alphas_bar, t_data);
                float[] exsa2 = MatrixUtils.gather(alphas_bar, prev_t_data);
                prev_mean_from_eps(noiseInput, t, exsa1, exsa2, 1, timestep);
            }
            noiseInput.data = MatrixOperation.clampSelf(noiseInput.data, -1, 1);
            /**
             * print image

             */
            showImgs("H:\\voc\\gan_anime\\duffsion_test\\", noiseInput, it, mean, std);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainGaussianDiffusion(DiffusionImageDataLoader trainingData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            DiffusionUNet network = (DiffusionUNet) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            float beta_1 = 1e-4f;
            float beta_T = 0.02f;
            int T = 1000;
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            //			Tensor x_t = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            //			Map<String,float[]> testParams = initGussianDiffusionTest(input, T, beta_1, beta_T);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    //					int[] t_data = RandomUtils.randomInt2(0, T - 1, batchSize);
                    int[] t_data = RandomUtils.randomInt(0, T - 1, batchSize);
                    //					int[] t_data = new int[] {100, 902, 31, 698};
                    //					System.out.println(JsonUtils.toJson(t_data));
                    t.setData(t_data);
                    //					t.showDM();
                    float[] exsa1 = MatrixUtils.gather(sqrt_alphas_bar, t_data);
                    float[] exsa2 = MatrixUtils.gather(sqrt_one_minus_alphas_bar, t_data);
                    trainingData.loadData(indexs[it], exsa1, exsa2, input, noise);
                    JCudaDriver.cuCtxSynchronize();
                    //					/**
                    //					 * print image
                    //					 */
                    //					if(it > 0 && it % 1 == 0) {
                    //						float[] mean = new float[] {0.5f, 0.5f, 0.5f};
                    //						float[] std = new float[] {0.5f, 0.5f, 0.5f};
                    //						showImgs("E:\\voc\\gan_anime\\duffsion_test_input\\", input, mean, std);
                    //					}
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input, t);
                    /**
                     * loss

                     */
                    this.loss = network.loss(output, noise);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, noise);
                    /**
                     * back

                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        //						System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    if (it > 0 && it % 500 == 0) {
                        network.RUN_MODEL = RunModel.TEST;
                        System.out.println("start create test images.");
                        //						testGaussianDiffusion(i + "_" + it, 200, input, noise);
                        testGaussianDiffusion(i + "_" + it, 200, input, t);
                        System.out.println("finish create.");
                        //						testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                        network.RUN_MODEL = RunModel.TRAIN;
                        //						this.network.learnRate = this.network.learnRate * 0.1f;
                    }
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainTinyVAE(DiffusionImageDataLoader trainingData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            TinyVAE network = (TinyVAE) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    /**
                     * loss

                     */
                    float loss = network.totalLoss(output, input);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, input);
                    /**
                     * back

                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    this.currentError = loss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate

                     */
                    //					this.updateLR(this.lr_step);
                    //					updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
                if (i % 10 == 0) {
                    /**
                     * showImage

                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    //					output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image

                     */
                    showImgs("H:\\vae_dataset\\pokemon-blip\\test\\", output, i + "", trainingData.mean, trainingData.std);
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainVQVAE(DiffusionImageDataLoader trainingData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            VQVAE network = (VQVAE) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    /**
                     * loss

                     */
                    float loss = network.totalLoss(output, input);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, input);
                    /**
                     * back

                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    this.currentError = loss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate

                     */
                    //					this.updateLR(this.lr_step);
                    //					updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
                if (i % 1 == 0) {
                    /**
                     * showImage

                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    //					output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image

                     */
                    showImgs("H:\\vae_dataset\\pokemon-blip\\test128\\", output, i + "", trainingData.mean, trainingData.std);
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainTinyVQVAE(DiffusionImageDataLoader trainingData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            TinyVQVAE network = (TinyVQVAE) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    /**
                     * loss

                     */
                    float loss = network.totalLoss(output, input);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, input);
                    /**
                     * back

                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    this.currentError = loss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate

                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                    //					if(it % 100 == 0) {
                    //
                    //						/**
                    //						 * showImage
                    //						 */
                    //						this.network.RUN_MODEL = RunModel.TEST;
                    //
                    //						output = network.forward(input);
                    //						output.syncHost();
                    ////						output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    //
                    //						/**
                    //						 * print image
                    //						 */
                    //						showImgs("H:\\vae_dataset\\pokemon-blip\\test256\\", output, i + "", trainingData.mean, trainingData.std);
                    //
                    //						this.network.RUN_MODEL = RunModel.TRAIN;
                    //
                    //					}
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                //				this.updateLR(this.lr_step);
                if (i % 10 == 0) {
                    /**
                     * showImage

                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    //					output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image

                     */
                    showImgs("H:\\vae_dataset\\pokemon-blip\\test256\\", output, i + "", trainingData.mean, trainingData.std);
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainTinyVQVAE2(DiffusionImageDataLoader trainingData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            TinyVQVAE2 network = (TinyVQVAE2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    /**
                     * loss

                     */
                    float loss = network.totalLoss(output, input);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, input);
                    /**
                     * back

                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    this.currentError = loss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate

                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                    //					if(it % 100 == 0) {
                    //
                    //						/**
                    //						 * showImage
                    //						 */
                    //						this.network.RUN_MODEL = RunModel.TEST;
                    //
                    //						output = network.forward(input);
                    //						output.syncHost();
                    ////						output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    //
                    //						/**
                    //						 * print image
                    //						 */
                    //						showImgs("H:\\vae_dataset\\pokemon-blip\\test256\\", output, i + "", trainingData.mean, trainingData.std);
                    //
                    //						this.network.RUN_MODEL = RunModel.TRAIN;
                    //
                    //					}
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                //				this.updateLR(this.lr_step);
                if (i % 1 == 0) {
                    /**
                     * showImage

                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image

                     */
                    showImgs("H:\\vae_dataset\\pokemon-blip\\test256\\", output, i + "", trainingData.mean, trainingData.std);
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainTinyVQVAE_lpips(DiffusionImageDataLoader trainingData, LPIPS lpips) {
        // TODO Auto-generated method stub
        try {
            float perceptual_weight = 1;
            CUDAModules.initCUDAFunctions();
            TinyVQVAE network = (TinyVQVAE) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor lpipLoss = new Tensor(1, 1, 1, 1, true);
            Tensor lpipsLossDiff = new Tensor(batchSize, 1, 1, 1, MatrixUtils.val(batchSize, 1.0f / batchSize), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    //					if(Math.abs(this.currentError) <= this.error) {
                    //						break;
                    //					}
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    Tensor lpipsOutput = lpips.forward(output, input);
                    /**
                     * current time error

                     */
                    network.tensorOP.mean(lpipsOutput, 0, lpipLoss);
                    /**
                     * loss

                     */
                    float loss = network.totalLoss(output, input);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, input);
                    lpips.back(lpipsLossDiff);
                    network.tensorOP.add(this.lossDiff, lpips.lpips.diff, this.lossDiff);
                    /**
                     * back

                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    float ploss = lpipLoss.syncHost()[0];
                    System.out.println("ploss:" + ploss);
                    this.currentError = loss + perceptual_weight * ploss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate

                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                //				this.updateLR(this.lr_step);
                if (i % 10 == 0) {
                    /**
                     * showImage

                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image

                     */
                    showImgs("H:\\vae_dataset\\pokemon-blip\\test128\\", output, i + "", trainingData.mean, trainingData.std);
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainTinyVQVAE2_lpips(DiffusionImageDataLoader trainingData, LPIPS lpips) {
        // TODO Auto-generated method stub
        try {
            float perceptual_weight = 1;
            CUDAModules.initCUDAFunctions();
            TinyVQVAE2 network = (TinyVQVAE2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor lpipLoss = new Tensor(1, 1, 1, 1, true);
            Tensor lpipsLossDiff = new Tensor(batchSize, 1, 1, 1, MatrixUtils.val(batchSize, 1.0f / batchSize), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    Tensor lpipsOutput = lpips.forward(output, input);
                    /**
                     * current time error

                     */
                    network.tensorOP.mean(lpipsOutput, 0, lpipLoss);
                    /**
                     * loss

                     */
                    float loss = network.totalLoss(output, input);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, input);
                    lpips.back(lpipsLossDiff);
                    network.tensorOP.add(this.lossDiff, lpips.lpips.diff, this.lossDiff);
                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    float ploss = lpipLoss.syncHost()[0];
                    System.out.println("ploss:" + ploss);
                    this.currentError = loss + perceptual_weight * ploss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                    //					if(it % 100 == 0) {
                    //
                    //						/**
                    //						 * showImage
                    //						 */
                    //						this.network.RUN_MODEL = RunModel.TEST;
                    //
                    //						output = network.forward(input);
                    //						output.syncHost();
                    ////						output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    //
                    //						/**
                    //						 * print image
                    //						 */
                    //						showImgs("H:\\vae_dataset\\pokemon-blip\\test256\\", output, i + "", trainingData.mean, trainingData.std);
                    //
                    //						this.network.RUN_MODEL = RunModel.TRAIN;
                    //
                    //					}
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                //				this.updateLR(this.lr_step);
                if (i % 1 == 0) {
                    /**
                     * showImage

                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image

                     */
                    showImgs("H:\\vae_dataset\\pokemon-blip\\test128\\", output, i + "", trainingData.mean, trainingData.std);
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainTinyVQVAE2_lpips_patchGANDisc(DiffusionImageDataLoader trainingData, LPIPS lpips, PatchGANDiscriminator disc, int discStepStart) {
        // TODO Auto-generated method stub
        try {
            float perceptual_weight = 1;
            float disc_weight = 0.5f;
            CUDAModules.initCUDAFunctions();
            TinyVQVAE2 network = (TinyVQVAE2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor lpipLoss = new Tensor(1, 1, 1, 1, true);
            Tensor lpipsLossDiff = new Tensor(batchSize, 1, 1, 1, MatrixUtils.val(batchSize, 1.0f / batchSize), true);
            Tensor ones = null;
            Tensor zeros = null;
            int stepCount = 0;
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    Tensor lpipsOutput = lpips.forward(output, input);
                    /**
                     * current time error

                     */
                    network.tensorOP.mean(lpipsOutput, 0, lpipLoss);
                    /**
                     * loss

                     */
                    float loss = network.totalLoss(output, input);
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, input);
                    lpips.back(lpipsLossDiff);
                    network.tensorOP.add(this.lossDiff, lpips.lpips.diff, this.lossDiff);
                    Tensor discFakePred = null;
                    if (stepCount > discStepStart) {
                        discFakePred = disc.forward(output);
                        if (ones == null) {
                            ones = discFakePred.createLike(1);
                            zeros = discFakePred.createLike(0);
                        }
                        Tensor fakeGLoss = disc.loss(discFakePred, ones);
                        Tensor fakeGDiff = disc.lossDiff(discFakePred, ones);
                        network.tensorOP.mul(fakeGDiff, disc_weight, fakeGDiff);
                        disc.back(fakeGDiff);
                        float fakeGloss = MatrixOperation.sum(fakeGLoss.syncHost()) / batchSize;
                        loss += fakeGloss * disc_weight;
                        network.tensorOP.add(this.lossDiff, disc.disc.diff, this.lossDiff);
                    }
                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update
                     */
                    network.update();
                    /**
                     * train discriminator
                     */
                    if (stepCount > discStepStart) {
                        Tensor fakeDLoss = disc.loss(discFakePred, zeros);
                        Tensor fakeDDiff = disc.lossDiff(discFakePred, zeros);
                        network.tensorOP.mul(fakeDDiff, disc_weight, fakeDDiff);
                        disc.back(fakeDDiff);
                        /**
                         * 梯度叠加
                         */
                        disc.accGrad(2);
                        Tensor discRealPred = disc.forward(input);
                        Tensor realDLoss = disc.loss(discRealPred, ones);
                        Tensor realDDiff = disc.lossDiff(discRealPred, ones);
                        network.tensorOP.mul(realDDiff, disc_weight, realDDiff);
                        disc.back(realDDiff);
                        /**
                         * 梯度叠加
                         */
                        disc.accGrad(2);
                        disc.update();
                        float discLoss = (MatrixOperation.sum(fakeDLoss.syncHost()) + MatrixOperation.sum(realDLoss.syncHost())) / this.batchSize * disc_weight;
                        System.out.println("discLoss:" + discLoss);
                    }
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    float ploss = lpipLoss.syncHost()[0];
                    System.out.println("ploss:" + ploss);
                    this.currentError = loss + perceptual_weight * ploss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate

                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                    stepCount++;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                //				this.updateLR(this.lr_step);
                if (i % 1 == 0) {
                    /**
                     * showImage

                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image

                     */
                    showImgs("/omega/test/vqvae/anime/", output, i + "", trainingData.mean, trainingData.std);
                }
                if (i > 0 && i % 10 == 0) {
                    String save_model_path = "/omega/models/anime_vqvae2_256_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainTinyVQVAE2_lpips_nogan(DiffusionImageDataLoader trainingData, LPIPS lpips) {
        // TODO Auto-generated method stub
        try {
            float perceptual_weight = 1;
            CUDAModules.initCUDAFunctions();
            TinyVQVAE2 network = (TinyVQVAE2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor lpipLoss = new Tensor(1, 1, 1, 1, true);
            Tensor lpipsLossDiff = new Tensor(batchSize, 1, 1, 1, MatrixUtils.val(batchSize, 1.0f / batchSize), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    Tensor lpipsOutput = lpips.forward(output, input);
                    /**
                     * current time error

                     */
                    network.tensorOP.mean(lpipsOutput, 0, lpipLoss);
                    /**
                     * loss

                     */
                    float loss = network.totalLoss(output, input);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, input);
                    lpips.back(lpipsLossDiff);
                    network.tensorOP.add(this.lossDiff, lpips.lpips.diff, this.lossDiff);
                    /**
                     * back

                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    float ploss = lpipLoss.syncHost()[0];
                    System.out.println("ploss:" + ploss);
                    this.currentError = loss + perceptual_weight * ploss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate

                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                //				this.updateLR(this.lr_step);
                if (i % 1 == 0) {
                    /**
                     * showImage

                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image

                     */
                    showImgs("/omega/test/vqvae/anime/", output, i + "", trainingData.mean, trainingData.std);
                }
                if (i > 0 && i % 10 == 0) {
                    String save_model_path = "/omega/models/anime_vqvae2_256_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainVQVAE2_lpips_nogan(DiffusionImageDataLoader trainingData, LPIPS lpips, String showPath) {
        // TODO Auto-generated method stub
        try {
            float perceptual_weight = 1;
            VQVAE2 network = (VQVAE2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor lpipLoss = new Tensor(1, 1, 1, 1, true);
            Tensor lpipsLossDiff = new Tensor(batchSize, 1, 1, 1, MatrixUtils.val(batchSize, 1.0f / batchSize), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward
                     */
                    Tensor output = network.forward(input);
                    Tensor lpipsOutput = lpips.forward(output, input);
                    /**
                     * current time error
                     */
                    network.tensorOP.mean(lpipsOutput, 0, lpipLoss);
                    /**
                     * loss
                     */
                    float loss = network.totalLoss(output, input);
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, input);
                    lpips.back(lpipsLossDiff);
                    //					lossDiff.showDMByOffsetRed(0, 100, "lossDiff");
                    network.tensorOP.add(this.lossDiff, lpips.lpips.diff, this.lossDiff);
                    //					lossDiff.showDMByOffsetRed(0, 100, "lossDiff2");
                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    float ploss = lpipLoss.syncHost()[0];
                    System.out.println("ploss:" + ploss);
                    this.currentError = loss + perceptual_weight * ploss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate
                 */
                //				this.updateLR(this.lr_step);
                if (i % 10 == 0) {
                    /**
                     * showImage

                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image
                     */
                    //					showImgs("/omega/test/vqvae/anime/", output, i + "", trainingData.mean, trainingData.std);
                    showImgs(showPath, output, i + "", trainingData.mean, trainingData.std);
                }
                if (i > 0 && i % 200 == 0) {
                    String save_model_path = "/omega/models/anime_vqvae2_256_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void trainVQVAE2_lpips_patchGANDisc(DiffusionImageDataLoader trainingData, LPIPS lpips, PatchGANDiscriminator disc,int discStepStart) {
        // TODO Auto-generated method stub
        try {
            float perceptual_weight = 1f;
            float disc_weight = 0.5f;
//            CUDAModules.initCUDAFunctions();
            VQVAE2 network = (VQVAE2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor lpipLoss = new Tensor(1, 1, 1, 1, true);
            Tensor lpipsLossDiff = new Tensor(batchSize, 1, 1, 1, MatrixUtils.val(batchSize, 1.0f / batchSize), true);
            
            Tensor discFakePred = null;
            Tensor fakeGLoss = null;
            Tensor fakeGDiff = null;
            
            Tensor discLoss = null;
            Tensor discReadDiff = null;
            Tensor discFakeDiff = null;
            
            int stepCount = 0;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward
                     */
                    Tensor output = network.forward(input);
                    Tensor lpipsOutput = lpips.forward(output, input);
              
                    /**
                     * current time error
                     */
                    network.tensorOP.mean(lpipsOutput, 0, lpipLoss);
                    /**
                     * loss
                     */
                    float loss = network.totalLoss(output, input);
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, input);
                    
                    lpips.back(lpipsLossDiff);
//                    network.tensorOP.mul(lpips.lpips.diff, perceptual_weight, lpips.lpips.diff);
                    network.tensorOP.add(this.lossDiff, lpips.lpips.diff, this.lossDiff);

                    /**
                     * add discriminator fakePred
                     */
                    if (stepCount > discStepStart) {
                        Tensor discOut = disc.forward(output);
                        if (discFakePred == null) {
                        	discFakePred = discOut.createLike(); 
                            fakeGLoss = new Tensor(1, 1, 1, 1, true);
                            fakeGDiff = discFakePred.createLike(1 / discFakePred.number * disc_weight);
                        }
                        discOut.copyGPU(discFakePred);
                        disc.hingeGLoss(discFakePred, fakeGLoss);
                        disc.back(fakeGDiff);
                        float fakeGloss = MatrixOperation.sum(fakeGLoss.syncHost()) / batchSize;
                        loss += fakeGloss * disc_weight;
                        System.out.println("fakeGloss:"+fakeGloss * disc_weight);
                        network.tensorOP.add(this.lossDiff, disc.disc.diff, this.lossDiff);
                    }
                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update
                     */
                    network.update();
                    /**
                     * train discriminator
                     */
                    if (stepCount > discStepStart) {
                    	if(discLoss ==  null) {
                    		discLoss = discFakePred.createLike(0);
                    		discReadDiff = discFakePred.createLike(0); 
                    		discFakeDiff = discFakePred.createLike(0);
                    	}
                    	Tensor discRealPred = disc.forward(input);
                        disc.hingeDLoss(discRealPred, discFakePred, discLoss);
                        disc.hingeDLossBack(discRealPred, discFakePred, discReadDiff, discFakeDiff);
                        network.tensorOP.mul(discReadDiff, disc_weight, discReadDiff);
                        network.tensorOP.mul(discFakeDiff, disc_weight, discFakeDiff);
                        
                        disc.back(discReadDiff);
                        disc.accGrad(2);
                        
                    	Tensor discFakeOut = disc.forward(output);
                        disc.back(discFakeDiff);
                        disc.accGrad(2);

                        disc.update();
                        float discLossVal = MatrixOperation.sum(discLoss.syncHost()) * disc_weight;
                        System.out.println("discLoss:" + discLossVal);
                    }
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    float ploss = lpipLoss.syncHost()[0];
                    System.out.println("ploss:" + ploss);
                    this.currentError = loss + perceptual_weight * ploss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                    stepCount++;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate
                 */
                //				this.updateLR(this.lr_step);
                if (i % 10 == 0) {
                    /**
                     * showImage
                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image
                     */
                    //					showImgs("/omega/test/vqvae/anime/", output, i + "", trainingData.mean, trainingData.std);
                    showImgs("D:\\test\\vae\\256\\", output, i + "", trainingData.mean, trainingData.std);
                }
//                if (i > 0 && i % 20 == 0) {
//                    String save_model_path = "/omega/models/anime_vqvae2_256_" + i + ".model";
//                    ModelUtils.saveModel(network, save_model_path);
//                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void trainTinyVQVAE_lpips_patchGANDisc(DiffusionImageDataLoader trainingData, LPIPS lpips, PatchGANDiscriminator disc, int discStepStart) {
        // TODO Auto-generated method stub
        try {
            float perceptual_weight = 1;
            float disc_weight = 0.5f;
            CUDAModules.initCUDAFunctions();
            TinyVQVAE network = (TinyVQVAE) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor lpipLoss = new Tensor(1, 1, 1, 1, true);
            Tensor lpipsLossDiff = new Tensor(batchSize, 1, 1, 1, MatrixUtils.val(batchSize, 1.0f / batchSize), true);
            Tensor ones = null;
            Tensor zeros = null;
            int stepCount = 0;
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    Tensor lpipsOutput = lpips.forward(output, input);
                    /**
                     * current time error

                     */
                    network.tensorOP.mean(lpipsOutput, 0, lpipLoss);
                    /**
                     * loss

                     */
                    float loss = network.totalLoss(output, input);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, input);
                    lpips.back(lpipsLossDiff);
                    network.tensorOP.add(this.lossDiff, lpips.lpips.diff, this.lossDiff);
                    Tensor discFakePred = null;
                    if (stepCount > discStepStart) {

                        discFakePred = disc.forward(output);
                        if (ones == null) {
                            ones = discFakePred.createLike(1.0f);
                            zeros = discFakePred.createLike(0.0f);
                        }
                        Tensor discFakeLoss = disc.loss(discFakePred, ones);
                        Tensor discFakeDiff = disc.lossDiff(discFakePred, ones);
                        network.tensorOP.mul(discFakeDiff, disc_weight, discFakeDiff);
                        disc.back(discFakeDiff);
                        /**
                         * 梯度叠加
                         */
                        disc.accGrad(3);
                        loss += MatrixOperation.sum(discFakeLoss.syncHost()) / this.batchSize * disc_weight;
                        network.tensorOP.add(this.lossDiff, disc.disc.diff, this.lossDiff);
                    }
                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update
                     */
                    network.update();
                    /**
                     * train discriminator
                     */
                    if (stepCount > discStepStart) {
                        Tensor discFakeLoss = disc.loss(discFakePred, zeros);
                        Tensor discFakeDiff = disc.lossDiff(discFakePred, zeros);
                        disc.back(discFakeDiff);
                        /**
                         * 梯度叠加
                         */
                        disc.accGrad(3);
                        Tensor discRealPred = disc.forward(input);
                        Tensor discRealLoss = disc.loss(discRealPred, ones);
                        Tensor discRealDiff = disc.lossDiff(discRealPred, ones);
                        disc.back(discRealDiff);
                        /**
                         * 梯度叠加
                         */
                        disc.accGrad(3);
                        disc.update();
                        float discLoss = (MatrixOperation.sum(discFakeLoss.syncHost()) + MatrixOperation.sum(discRealLoss.syncHost())) / this.batchSize * disc_weight / 2;
                        System.out.println("discLoss:" + discLoss);
                    }
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    float ploss = lpipLoss.syncHost()[0];
                    System.out.println("ploss:" + ploss);
                    this.currentError = loss + perceptual_weight * ploss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                    stepCount++;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                //				this.updateLR(this.lr_step);
                if (i % 1 == 0) {
                    /**
                     * showImage

                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image

                     */
                    showImgs("H:\\vae_dataset\\pokemon-blip\\test128\\", output, i + "", trainingData.mean, trainingData.std);
                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_wfvae(VideoDataLoaderEN trainingData, LPIPS lpips, String showPath,String weightPath) {
        // TODO Auto-generated method stub
        try {

            WFVAE network = (WFVAE) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor org_input = new Tensor(batchSize, trainingData.num_frames * this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor input = new Tensor(batchSize, this.network.getChannel() * trainingData.num_frames, this.network.getHeight(), this.network.getWidth(), true);

            int depth = trainingData.num_frames;
            int channel = 3;
            int height = this.network.getHeight();
            int width = this.network.getWidth();
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
//                int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], org_input);
                    JCudaDriver.cuCtxSynchronize();
//                    System.err.println((System.nanoTime() - start)/1e6+"ms.");
                    /**
                     * [B, T, C, H, W] > B, C, T, H, W
                     */
                    network.tensorOP.permute(org_input, input, new int[] {batchSize, depth, channel, height, width}, new int[] {batchSize, channel, depth, height, width}, new int[] {0, 2, 1, 3, 4});
                    
                    /**
                     * forward
                     */
                    Tensor output = network.forward(input);
                    
                    /**
                     * loss
                     */
                    float loss = network.totalLoss(output, input, lpips);
                    
                    /**
                     * back
                     */
                    network.backward(lpips);

                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");

                if (i % 10 == 0) {
                    /**
                     * showImage
                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    /**
                     * [B, C, T, H, W] > B, T, C, H, W
                     */
                    network.tensorOP.permute(output, input, new int[] {batchSize, channel, depth, height, width}, new int[] {batchSize, depth, channel, height, width}, new int[] {0, 2, 1, 3, 4});
                    input.syncHost();
                    input.data = MatrixOperation.clampSelf(input.data, -1, 1);
                    /**
                     * print image
                     */
                    showVideos(showPath, depth, input, i + "", trainingData.mean, trainingData.std);
                }
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = weightPath + "wfvae_256_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void trainDCAE_lpips(DiffusionImageDataLoader trainingData, LPIPS lpips) {
        // TODO Auto-generated method stub
        try {
            DC_AE network = (DC_AE) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor lpipLoss = new Tensor(1, 1, 1, 1, true);
            Tensor lpipsLossDiff = new Tensor(batchSize, 1, 1, 1, MatrixUtils.val(batchSize, 1.0f / batchSize), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward
                     */
                    Tensor output = network.forward(input);
                    Tensor lpipsOutput = lpips.forward(output, input);
                    /**
                     * current time error
                     */
                    network.tensorOP.mean(lpipsOutput, 0, lpipLoss);
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, input);
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, input);
                    lpips.back(lpipsLossDiff);
                    //					lossDiff.showDMByOffsetRed(0, 100, "lossDiff");
                    network.tensorOP.add(this.lossDiff, lpips.lpips.diff, this.lossDiff);
                    //					lossDiff.showDMByOffsetRed(0, 100, "lossDiff2");
                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    float ploss = lpipLoss.syncHost()[0];
                    System.out.println("ploss:" + ploss);
                    this.currentError = MatrixOperation.sum(loss.syncHost())/loss.number + ploss;
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate
                 */
                //				this.updateLR(this.lr_step);
                if (i % 10 == 0) {
                    /**
                     * showImage
                     */
                    this.network.RUN_MODEL = RunModel.TEST;
                    Tensor output = network.forward(input);
                    output.syncHost();
                    output.data = MatrixOperation.clampSelf(output.data, -1, 1);
                    /**
                     * print image
                     */
                    //					showImgs("/omega/test/vqvae/anime/", output, i + "", trainingData.mean, trainingData.std);
                    showImgs("H:\\vae_dataset\\pokemon-blip\\test128\\", output, i + "", trainingData.mean, trainingData.std);
                }
//                if (i > 0 && i % 20 == 0) {
//                    String save_model_path = "/omega/models/anime_vqvae2_256_" + i + ".model";
//                    ModelUtils.saveModel(network, save_model_path);
//                }
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void trainLPIPIS(DiffusionImageDataLoader trainingData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            LPIPS network = (LPIPS) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            int len = batchSize * 3 * 256 * 256;
            Tensor label = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), MatrixUtils.order(len, 0.0001f, 0.0001f), true);
            Tensor loss = new Tensor(1, 1, 1, 1, true);
            Tensor lossDiff = new Tensor(batchSize, 1, 1, 1, MatrixUtils.val(batchSize, 1.0f / batchSize), true);
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                //				int[][] indexs = trainingData.shuffle();
                int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
//                    trainingData.loadData(indexs[it], label);
//                    JCudaDriver.cuCtxSynchronize();
                    network.tensorOP.mul(label, 0.9f, input);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(label, input);
                    System.err.println("output:");
                    output.showDM();
                    /**
                     * current time error
                     */
                    loss.clearGPU();
                    network.tensorOP.mean(output, 0, loss);
                    this.currentError = loss.syncHost()[0];
                    System.err.println(this.currentError);
                    /**
                     * back
                     */
                    network.back(lossDiff);
                    JCudaDriver.cuCtxSynchronize();
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainLPatchGANDisc(DiffusionImageDataLoader trainingData) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            PatchGANDiscriminator network = (PatchGANDiscriminator) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            Tensor label = null;
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward

                     */
                    Tensor output = network.forward(input);
                    //					System.err.println("output:");
                    //					output.showDM();
                    if (label == null) {
                        label = output.createLike(1.0f);
                    }
                    /**
                     * loss

                     */
                    this.loss = network.loss(output, label);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, label);
                    //					this.lossDiff.showDM();
                    /**
                     * back

                     */
                    network.back(lossDiff);
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        //						System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainSD(SDImageDataLoader trainingData, TinyVQVAE2 vae, ClipText clip) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            DiffusionUNetCond network = (DiffusionUNetCond) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            Tensor mask = new Tensor(batchSize, 1, 1, network.maxContextLen, true);
            String[] labels = new String[batchSize];
            Tensor context = null;
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            float scale_factor = 0.18215f;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor a = new Tensor(batchSize, 1, 1, 1, true);
            Tensor b = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor condInput = null;
            Tensor latend = null;
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    int[] t_data = RandomUtils.randomInt(0, T - 1, batchSize);
                    //					int[] t_data = new int[] {100, 902, 31, 698};
                    //					System.out.println(JsonUtils.toJson(t_data));
                    t.setData(t_data);
                    //					t.showDM();
                    float[] exsa1 = MatrixUtils.gather(sqrt_alphas_bar, t_data);
                    float[] exsa2 = MatrixUtils.gather(sqrt_one_minus_alphas_bar, t_data);
                    a.setData(exsa1);
                    b.setData(exsa2);
                    trainingData.loadData(indexs[it], input, label, mask, noise, labels);
                    JCudaDriver.cuCtxSynchronize();
                    //					System.out.println("in");
                    /**
                     * get latend

                     */
                    //					input.showShape();
                    latend = vae.encode(input);
                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd

                     */
                    condInput = clip.forward(label, mask);
                    //					latend.showDMByOffset(0, 100, "before latend");
                    /**
                     * latend add noise

                     */
                    trainingData.addNoise(a, b, latend, noise, network.cudaManager);
                    if (context == null) {
                        context = condInput.createLike();
                    }
                    network.tensorOP.mul(condInput, condInput.norm(network.tensorOP), context);
                    network.tensorOP.div(condInput, context, context);
                    //					context.showDMByOffset(0, 100, "condInput");
                    //					latend.showDMByOffset(0, 100, "after latend");
                    /**
                     * forward

                     */
                    Tensor output = network.forward(latend, t, context);
                    //					output.showDMByOffset(0, 100, "output");
                    //					output.showDM();
                    /**
                     * loss

                     */
                    this.loss = network.loss(output, noise);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, noise);
                    /**
                     * back

                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        //						System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    //					if(it % 10 == 0) {
                    //						network.RUN_MODEL = RunModel.TEST;
                    //						System.out.println("start create test images.");
                    ////						testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //						testSD(i + "", 200, latend, t, condInput, network, vae);
                    //						System.out.println("finish create.");
                    ////						testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    //						network.RUN_MODEL = RunModel.TRAIN;
                    ////						this.network.learnRate = this.network.learnRate * 0.1f;
                    //					}
                }
                if (i % 1 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    //					testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //String it,Tensor noiseInput,Tensor t,Tensor condInput,Tensor input,DiffusionUNetCond network,TinyVQVAE2 vae,SDImageDataLoader trainingData
                    testSD(i + "", latend, t, context, network, vae, trainingData, labels);
                    //					testSD_DDPM(i + "", latend, t, context, network, vae, trainingData, labels);
                    //					testSD(i + "", 200, latend, t, context, input, network, vae, labels);
                    System.out.println("finish create.");
                    //					testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    network.RUN_MODEL = RunModel.TRAIN;
                    //					this.network.learnRate = this.network.learnRate * 0.1f;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainTinySD(SDImageDataLoader trainingData, TinyVQVAE2 vae, ClipText clip) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            DiffusionUNetCond2 network = (DiffusionUNetCond2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            Tensor mask = new Tensor(batchSize, 1, 1, network.maxContextLen, true);
            String[] labels = new String[batchSize];
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            float scale_factor = 0.18215f;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor a = new Tensor(batchSize, 1, 1, 1, true);
            Tensor b = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor condInput = null;
            Tensor latend = null;
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    int[] t_data = RandomUtils.randomInt(0, T - 1, batchSize);
                    //					int[] t_data = new int[] {100, 902, 31, 698};
                    //					System.out.println(JsonUtils.toJson(t_data));
                    t.setData(t_data);
                    //					t.showDM();
                    float[] exsa1 = MatrixUtils.gather(sqrt_alphas_bar, t_data);
                    float[] exsa2 = MatrixUtils.gather(sqrt_one_minus_alphas_bar, t_data);
                    a.setData(exsa1);
                    b.setData(exsa2);
                    trainingData.loadData(indexs[it], input, label, mask, noise, labels);
                    JCudaDriver.cuCtxSynchronize();
                    //					System.out.println("in");
                    /**
                     * get latend

                     */
                    //					input.showShape();
                    latend = vae.encode(input);
                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd

                     */
                    condInput = clip.forward(label, mask);
                    //					latend.showDMByOffset(0, 100, "before latend");
                    /**
                     * latend add noise

                     */
                    trainingData.addNoise(a, b, latend, noise, network.cudaManager);
                    //					if(context == null) {
                    //						context = condInput.createLike();
                    //					}
                    //
                    //					TensorOP.mul(condInput, condInput.norm(), context);
                    //
                    //					TensorOP.div(condInput, context, context);
                    //					context.showDMByOffset(0, 100, "condInput");
                    //					latend.showDMByOffset(0, 100, "after latend");
                    /**
                     * forward

                     */
                    Tensor output = network.forward(latend, t, condInput);
                    //					output.showDMByOffset(0, 100, "output");
                    //					output.showDM();
                    /**
                     * loss

                     */
                    this.loss = network.loss(output, noise);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, noise);
                    /**
                     * back

                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        //						System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                if (i % 1 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    //					testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //String it,Tensor noiseInput,Tensor t,Tensor condInput,Tensor input,DiffusionUNetCond network,TinyVQVAE2 vae,SDImageDataLoader trainingData
                    testSD(i + "", latend, t, condInput, network, vae, labels);
                    //					testSD_DDPM(i + "", latend, t, context, network, vae, trainingData, labels);
                    //					testSD(i + "", 200, latend, t, context, input, network, vae, labels);
                    System.out.println("finish create.");
                    //					testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    network.RUN_MODEL = RunModel.TRAIN;
                    //					this.network.learnRate = this.network.learnRate * 0.1f;
                }
                if (i > 0 && i % 500 == 0) {
                    String save_model_path = "/omega/models/pm_sd_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void trainSD_iddpm(SDImageDataLoaderEN trainingData, VQVAE2 vae, ClipTextModel clip,IDDPM iddpm,String testPath) {
        // TODO Auto-generated method stub
        try {
          
            DiffusionUNetCond2 network = (DiffusionUNetCond2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            String[] labels = new String[batchSize];
            int T = 1000;
            float scale_factor = 0.18215f;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);
            
            Tensor condInput = null;
            Tensor latend = null;
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    int[] t_data = RandomUtils.randomInt(0, T - 1, batchSize);
                    t.setData(t_data);
                   
                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();
                    //					System.out.println("in");
                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput);
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    /**
                     * back
                     */
                    network.back(delta);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                        this.currentError = mse_loss + vb_loss;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    //					testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //String it,Tensor noiseInput,Tensor t,Tensor condInput,Tensor input,DiffusionUNetCond network,TinyVQVAE2 vae,SDImageDataLoader trainingData
                    testSD_IDDPM(i + "", latend, noise, t, condInput, mean, var, network, vae, iddpm, labels, testPath);
                    //					testSD_DDPM(i + "", latend, t, context, network, vae, trainingData, labels);
                    //					testSD(i + "", 200, latend, t, context, input, network, vae, labels);
                    System.out.println("finish create.");
                    //					testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    network.RUN_MODEL = RunModel.TRAIN;
                    //					this.network.learnRate = this.network.learnRate * 0.1f;
                }
                if (i > 0 && i % 500 == 0) {
                    String save_model_path = "/omega/models/pm_sd_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainTinySD(SDImageDataLoader trainingData, TinyVQVAE2 vae) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            DiffusionUNetCond2 network = (DiffusionUNetCond2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            float scale_factor = 0.18215f;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor a = new Tensor(batchSize, 1, 1, 1, true);
            Tensor b = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor latend = null;
            Tensor noiseLatend = null;
            Tensor latendLoss = null;
            Tensor latendDiff = null;
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    int[] t_data = RandomUtils.randomInt(0, T - 1, batchSize);
                    //					int[] t_data = new int[] {100, 902, 31, 698};
                    //					System.out.println(JsonUtils.toJson(t_data));
                    t.setData(t_data);
                    //					t.showDM();
                    float[] exsa1 = MatrixUtils.gather(sqrt_alphas_bar, t_data);
                    float[] exsa2 = MatrixUtils.gather(sqrt_one_minus_alphas_bar, t_data);
                    a.setData(exsa1);
                    b.setData(exsa2);
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    //					System.out.println("in");
                    /**
                     * get latend

                     */
                    //					input.showShape();
                    latend = vae.encode(input);
                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    //					latend.showDMByOffset(0, 100, "before latend");
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    /**
                     * latend add noise

                     */
                    if (noiseLatend == null) {
                        noiseLatend = latend.createLike();
                    }
                    trainingData.addNoise(a, b, latend, noise, noiseLatend, network.cudaManager);
                    /**
                     * forward

                     */
                    Tensor output = network.forward(noiseLatend, t);
                    //					output.showDMByOffset(0, 100, "output");
                    //					output.showDM();
                    /**
                     * loss

                     */
                    this.loss = network.loss(output, noise);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, noise);
                    if (latendLoss == null) {
                        latendLoss = this.loss.createLike();
                        latendDiff = this.lossDiff.createLike();
                    }
                    /**
                     * get noise latend

                     */
                    trainingData.unNoise(a, b, noiseLatend, output, network.cudaManager);
                    network.loss(noiseLatend, latend, latendLoss);
                    network.tensorOP.mul(latendLoss, 0.1f, latendLoss);
                    network.tensorOP.add(this.loss, latendLoss, this.loss);
                    /**
                     * back

                     */
                    network.lossDiff(noiseLatend, latend, latendDiff);
                    trainingData.unMulGrad(a, b, latendDiff, output, latendDiff, network.cudaManager);
                    network.tensorOP.mul(latendDiff, 0.1f, latendDiff);
                    network.tensorOP.add(this.lossDiff, latendDiff, this.lossDiff);
                    /**
                     * back

                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        //						System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    System.out.println("latent loss:" + JsonUtils.toJson(MatrixOperation.sum(latendLoss.syncHost()) / this.batchSize));
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                if (i % 1 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    //					testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //String it,Tensor noiseInput,Tensor t,Tensor condInput,Tensor input,DiffusionUNetCond network,TinyVQVAE2 vae,SDImageDataLoader trainingData
                    testSD(i + "", latend, t, null, network, vae, null);
                    //					testSD_DDPM(i + "", latend, t, context, network, vae, trainingData, labels);
                    //					testSD(i + "", 200, latend, t, context, input, network, vae, labels);
                    System.out.println("finish create.");
                    //					testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    network.RUN_MODEL = RunModel.TRAIN;
                    //					this.network.learnRate = this.network.learnRate * 0.1f;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainTinySD_Anime(SDImageDataLoaderEN trainingData, VQVAE2 vae, ClipTextModel clip) {
        // TODO Auto-generated method stub
        try {
//            CUDAModules.initCUDAFunctions();
            DiffusionUNetCond2 network = (DiffusionUNetCond2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            String[] labels = new String[batchSize];
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            float scale_factor = 0.18215f;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor a = new Tensor(batchSize, 1, 1, 1, true);
            Tensor b = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor condInput = null;
            Tensor latend = null;
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    int[] t_data = RandomUtils.randomInt(0, T - 1, batchSize);
                    //					int[] t_data = new int[] {100, 902, 31, 698};
                    //					System.out.println(JsonUtils.toJson(t_data));
                    t.setData(t_data);
                    //					t.showDM();
                    float[] exsa1 = MatrixUtils.gather(sqrt_alphas_bar, t_data);
                    float[] exsa2 = MatrixUtils.gather(sqrt_one_minus_alphas_bar, t_data);
                    a.setData(exsa1);
                    b.setData(exsa2);
                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();
                    //					System.out.println("in");
                    /**
                     * get latend
                     */
                    //					input.showShape();
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
                    JCudaDriver.cuCtxSynchronize();
                    //					latend.showDMByOffset(0, 100, "before latend");
                    /**
                     * latend add noise
                     */
                    trainingData.addNoise(a, b, latend, noise, network.cudaManager);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(latend, t, condInput);
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, noise);
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, noise);
                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate

                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    //					testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //String it,Tensor noiseInput,Tensor t,Tensor condInput,Tensor input,DiffusionUNetCond network,TinyVQVAE2 vae,SDImageDataLoader trainingData
                    testSD(i + "", latend, t, condInput, network, vae, labels);
                    //					testSD_DDPM(i + "", latend, t, context, network, vae, trainingData, labels);
                    //					testSD(i + "", 200, latend, t, context, input, network, vae, labels);
                    System.out.println("finish create.");
                    //					testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    network.RUN_MODEL = RunModel.TRAIN;
                    //					this.network.learnRate = this.network.learnRate * 0.1f;
                }
                if (i > 0 && i % 20 == 0) {
                    String save_model_path = "/omega/models/anime_sd_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                //				this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void trainTinySD_Anime(LatendDataset trainingData, String weightPath) {
        // TODO Auto-generated method stub
        try {
            DiffusionUNetCond2 network = (DiffusionUNetCond2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize , 1, 1, trainingData.clipEmbd, true);

            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            float scale_factor = 0.18215f;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor a = new Tensor(batchSize, 1, 1, 1, true);
            Tensor b = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor mean = new Tensor(4, 1, 1, 1, new float[] {-1.5806748f,1.0461304f,-0.9298408f,2.448873f}, true);
            Tensor std = new Tensor(4, 1, 1, 1, new float[] {8.031608f,6.7848864f,7.57806f,5.9034166f}, true);		
            
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                trainingData.loadData(indexs[0], latend, condInput, 0);
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    int[] t_data = RandomUtils.randomInt(0, T - 1, batchSize);
                    //					int[] t_data = new int[] {100, 902, 31, 698};
                    //					System.out.println(JsonUtils.toJson(t_data));
                    t.setData(t_data);
                    //					t.showDM();
                    float[] exsa1 = MatrixUtils.gather(sqrt_alphas_bar, t_data);
                    float[] exsa2 = MatrixUtils.gather(sqrt_one_minus_alphas_bar, t_data);
                    a.setData(exsa1);
                    b.setData(exsa2);
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    JCudaDriver.cuCtxSynchronize();
                    trainingData.latend_norm(latend, mean, std, network.cudaManager);    
//                    network.tensorOP.mul(latend, scale_factor, latend);
                    
                    /**
                     * latend add noise
                     */
                    trainingData.addNoise(a, b, latend, noise, network.cudaManager);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(latend, t, condInput);
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, noise);
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, noise);
                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i > 0 && i % 10 == 0) {
                    String save_model_path = weightPath + "/anime_sd_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void trainTinySD_Anime_iddpm(SDImageDataLoaderEN trainingData, VQVAE2 vae, ClipTextModel clip,IDDPM iddpm,String testPath) {
        // TODO Auto-generated method stub
        try {
//            CUDAModules.initCUDAFunctions();
            DiffusionUNetCond2 network = (DiffusionUNetCond2) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            String[] labels = new String[batchSize];
            int T = 1000;
            float scale_factor = 0.18215f;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);
            
            Tensor condInput = null;
            Tensor latend = null;
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    int[] t_data = RandomUtils.randomInt(0, T - 1, batchSize);
                    t.setData(t_data);

                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();
                    //					System.out.println("in");
                    /**
                     * get latend
                     */
                    //					input.showShape();
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
                    JCudaDriver.cuCtxSynchronize();
                    //					latend.showDMByOffset(0, 100, "before latend");
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput);
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    /**
                     * back
                     */
                    network.back(delta);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                        this.currentError = mse_loss + vb_loss;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    //					testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //String it,Tensor noiseInput,Tensor t,Tensor condInput,Tensor input,DiffusionUNetCond network,TinyVQVAE2 vae,SDImageDataLoader trainingData
                    testSD_IDDPM(i + "", latend, noise, t, condInput, mean, var, network, vae, iddpm, labels, testPath);
                    //					testSD_DDPM(i + "", latend, t, context, network, vae, trainingData, labels);
                    //					testSD(i + "", 200, latend, t, context, input, network, vae, labels);
                    System.out.println("finish create.");
                    //					testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    network.RUN_MODEL = RunModel.TRAIN;
                    //					this.network.learnRate = this.network.learnRate * 0.1f;
                }
                if (i > 0 && i % 20 == 0) {
                    String save_model_path = "/omega/models/anime_sd_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                //				this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void trainSD(SDImageDataLoader trainingData, TinyVQVAE2 vae) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            DiffusionUNetCond network = (DiffusionUNetCond) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            //			float scale_factor = 0.18215f;
            float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor a = new Tensor(batchSize, 1, 1, 1, true);
            Tensor b = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor latend = null;
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    int[] t_data = RandomUtils.randomInt(0, T - 1, batchSize);
                    //					int[] t_data = new int[] {100, 902, 31, 698};
                    //					System.out.println(JsonUtils.toJson(t_data));
                    t.setData(t_data);
                    //					t.showDM();
                    float[] exsa1 = MatrixUtils.gather(sqrt_alphas_bar, t_data);
                    float[] exsa2 = MatrixUtils.gather(sqrt_one_minus_alphas_bar, t_data);
                    a.setData(exsa1);
                    b.setData(exsa2);
                    trainingData.loadData(indexs[it], input);
                    JCudaDriver.cuCtxSynchronize();
                    //					System.out.println("in");
                    /**
                     * get latend

                     */
                    //					input.showShape();
                    latend = vae.encode(input);
                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    //					latend.showDMByOffset(0, 100, "before latend");
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    /**
                     * latend add noise

                     */
                    trainingData.addNoise(a, b, latend, noise, network.cudaManager);
                    /**
                     * forward

                     */
                    Tensor output = network.forward(latend, t);
                    //					output.showDMByOffset(0, 100, "output");
                    //					output.showDM();
                    /**
                     * loss

                     */
                    this.loss = network.loss(output, noise);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, noise);
                    /**
                     * back

                     */
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        //						System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    //					if(it % 10 == 0) {
                    //						network.RUN_MODEL = RunModel.TEST;
                    //						System.out.println("start create test images.");
                    ////						testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //						testSD(i + "", 200, latend, t, condInput, network, vae);
                    //						System.out.println("finish create.");
                    ////						testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    //						network.RUN_MODEL = RunModel.TRAIN;
                    ////						this.network.learnRate = this.network.learnRate * 0.1f;
                    //					}
                }
                if (i % 1 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    //					testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //String it,Tensor noiseInput,Tensor t,Tensor condInput,Tensor input,DiffusionUNetCond network,TinyVQVAE2 vae,SDImageDataLoader trainingData
                    //					testSD(i + "", latend, t, context, network, vae, trainingData, labels);
                    testSD_DDPM(i + "", latend, t, network, vae, trainingData);
                    //					testSD(i + "", 200, latend, t, context, input, network, vae, labels);
                    System.out.println("finish create.");
                    //					testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    network.RUN_MODEL = RunModel.TRAIN;
                    //					this.network.learnRate = this.network.learnRate * 0.1f;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void trainSD_uncond(SDImageDataLoader trainingData, TinyVQVAE2 vae) {
        // TODO Auto-generated method stub
        try {
            CUDAModules.initCUDAFunctions();
            DiffusionUNet network = (DiffusionUNet) this.network;
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            float beta_1 = 1e-4f;
            float beta_T = 0.02f;
            int T = 1000;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor a = new Tensor(batchSize, 1, 1, 1, true);
            Tensor b = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, this.network.getChannel(), network.height, network.width, true);
            Tensor noiseTest = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor latend = null;
            Tensor noiseLatend = null;
            Tensor latendLoss = null;
            Tensor latendDiff = null;
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集

                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    int[] t_data = RandomUtils.randomInt(0, T - 1, batchSize);
                    //					int[] t_data = new int[] {100, 902, 31, 698};
                    //					System.out.println(JsonUtils.toJson(t_data));
                    t.setData(t_data);
                    //					t.showDM();
                    float[] exsa1 = MatrixUtils.gather(sqrt_alphas_bar, t_data);
                    float[] exsa2 = MatrixUtils.gather(sqrt_one_minus_alphas_bar, t_data);
                    a.setData(exsa1);
                    b.setData(exsa2);
                    trainingData.loadData_uncond(indexs[it], input, noise);
                    JCudaDriver.cuCtxSynchronize();
                    //					System.out.println("in");
                    /**
                     * get latend

                     */
                    //					input.showShape();
                    latend = vae.encode(input);
                    latend.showShape();
                    //					latend.showDMByOffset(0, 100, "before latend");
                    /**
                     * latend add noise

                     */
                    if (noiseLatend == null) {
                        noiseLatend = latend.createLike();
                    }
                    trainingData.addNoise(a, b, latend, noise, noiseLatend, network.cudaManager);
                    RandomUtils.gaussianRandom(noiseTest, 0, 1);
                    trainingData.addNoise(a, b, input, noiseTest, network.cudaManager);
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * forward

                     */
                    Tensor output = network.forward(noiseLatend, t);
                    //					output.showDMByOffset(0, 100, "output");
                    //					output.showDM();
                    /**
                     * loss

                     */
                    this.loss = network.loss(output, noise);
                    /**
                     * loss diff

                     */
                    this.lossDiff = network.lossDiff(output, noise);
                    //					if(latendLoss == null) {
                    //						latendLoss = this.loss.createLike();
                    //						latendDiff = this.lossDiff.createLike();
                    //					}
                    //
                    //					/**
                    //					 * get noise latend
                    //					 */
                    //					trainingData.unNoise(a, b, noiseLatend, output);
                    //					network.loss(noiseLatend, latend, latendLoss);
                    //
                    //					TensorOP.mul(latendLoss, 0.1f, latendLoss);
                    //					TensorOP.add(this.loss, latendLoss, this.loss);
                    //
                    //					/**
                    //					 * back
                    //					 */
                    //					network.lossDiff(noiseLatend, latend, latendDiff);
                    //					trainingData.unMulGrad(a, b, latendDiff, output, latendDiff);
                    //					TensorOP.mul(latendDiff, 0.1f, latendDiff);
                    //					TensorOP.add(this.lossDiff, latendDiff, this.lossDiff);
                    network.back(this.lossDiff);
                    //					System.out.println(JsonUtils.toJson(this.loss.syncHost()));
                    /**
                     * update

                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error

                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                }
                if (i % 1 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    //					testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //String it,Tensor noiseInput,Tensor t,Tensor input,TinyVQVAE2 vae,SDImageDataLoader trainingData,Tensor a,Tensor b
                    testSD(i + "", latend, t, input, vae, trainingData);
                    System.out.println("finish create.");
                    //					testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    network.RUN_MODEL = RunModel.TRAIN;
                    //					this.network.learnRate = this.network.learnRate * 0.1f;
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_Anime(SDImageDataLoaderEN trainingData, VQVAE2 vae, ClipTextModel clip) {
        // TODO Auto-generated method stub
        try {
//            CUDAModules.initCUDAFunctions();
            DiT network = (DiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            String[] labels = new String[batchSize];
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            float scale_factor = 0.18215f;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor a = new Tensor(batchSize, 1, 1, 1, true);
            Tensor b = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor condInput = null;
            Tensor latend = null;
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            int[] t_data = new int[batchSize];
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    t_data = RandomUtils.randomInt(T, t_data);
                    //					int[] t_data = new int[] {100, 902, 31, 698};
                    System.out.println(JsonUtils.toJson(t_data));
                    t.setData(t_data);
                    //					t.showDM();
                    float[] exsa1 = MatrixUtils.gather(sqrt_alphas_bar, t_data);
                    float[] exsa2 = MatrixUtils.gather(sqrt_one_minus_alphas_bar, t_data);
                    a.setData(exsa1);
                    b.setData(exsa2);
                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();
                    //					System.out.println("in");
                    /**
                     * get latend
                     */
                    //					input.showShape();
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    //					latend.showDMByOffset(0, 100, "before latend");
                    /**
                     * latend add noise
                     */
                    trainingData.addNoise(a, b, latend, noise, network.cudaManager);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(latend, t, condInput, cos, sin);
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, noise);
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, noise);
                    /**
                     * back
                     */
                    network.back(this.lossDiff, cos, sin);
                    /**
                     * update
                     */
                    if (network.CLIP_GRAD_NORM) {
                        network.clipGradNorm(1.0f);
                    }
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    //					testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //String it,Tensor noiseInput,Tensor t,Tensor condInput,Tensor input,DiffusionUNetCond network,TinyVQVAE2 vae,SDImageDataLoader trainingData
                    testDiT(i + "", latend, t, condInput, cos, sin, network, vae, labels);
                    //					testSD_DDPM(i + "", latend, t, context, network, vae, trainingData, labels);
                    //					testSD(i + "", 200, latend, t, context, input, network, vae, labels);
                    System.out.println("finish create.");
                    //					testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    network.RUN_MODEL = RunModel.TRAIN;
                    //					this.network.learnRate = this.network.learnRate * 0.1f;
                }
//                if (i > 0 && i % 20 == 0) {
//                    String save_model_path = "/omega/models/anime_sd_" + i + ".model";
//                    ModelUtils.saveModel(network, save_model_path);
//                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate
                 */
                //				this.updateLR(this.lr_step);
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_iddpm(SDImageDataLoaderEN trainingData, VQVAE2 vae, ClipTextModel clip,IDDPM iddpm,String testPath,String weightPath) {
        // TODO Auto-generated method stub
        try {
//            CUDAModules.initCUDAFunctions();
            DiT network = (DiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            String[] labels = new String[batchSize];
            int T = 1000;
            float scale_factor = 0.18215f;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);
            
            Tensor condInput = null;
            Tensor latend = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);

                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                        this.currentError = mse_loss + vb_loss;
                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    testDiT_IDDPM(i + "", latend, noise, t, condInput, cos, sin, mean, var, network, vae, iddpm, labels, testPath);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
//                if (i > 0 && i % 20 == 0) {
//                    String save_model_path = "/omega/models/anime_sd_" + i + ".model";
//                    ModelUtils.saveModel(network, save_model_path);
//                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");

            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_ORG_iddpm(SDImageDataLoaderEN trainingData, VQVAE2 vae, ClipTextModel clip,IDDPM iddpm,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {
//            CUDAModules.initCUDAFunctions();
            DiT_ORG network = (DiT_ORG) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            String[] labels = new String[batchSize];
            int T = 1000;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);
            
            Tensor condInput = null;
            Tensor latend = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);

                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                        this.currentError = mse_loss + vb_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    labels[0] = "a highly detailed anime landscape,big tree on the water, epic sky,golden grass,detailed.";
                    labels[1] = "a vibrant anime mountain lands";
                    trainingData.loadLabel_offset(label, 0, labels[0]);
                    trainingData.loadLabel_offset(label, 1, labels[1]);
                    condInput = clip.forward(label);
                    testDiT_IDDPM(i + "", latend, noise, t, condInput, cos, sin, mean, var, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
//                if (i > 0 && i % 20 == 0) {
//                    String save_model_path = "/omega/models/anime_sd_" + i + ".model";
//                    ModelUtils.saveModel(network, save_model_path);
//                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");

            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_ICPlan(LatendDataset trainingData,ICPlan icplan,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {

            DiT_ORG network = (DiT_ORG) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize , 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
         
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor mean = new Tensor(4, 1, 1, 1, new float[] {1.2692487f,0.53773075f,-0.30631456f,1.6842138f}, true);
            Tensor std = new Tensor(4, 1, 1, 1, new float[] {9.447528f,6.495828f,7.30328f,6.17809f}, true);
            
            float runing_loss = 0.0f;
            int runTime = 0;
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                trainingData.loadData(indexs[0], latend, condInput, 0);

                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);

                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);
//                    xt.showDM();
//                    ut.showDM("ut");
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);
//                    lossDiff.showDM();
                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);
                    
                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
//                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss;
//                        runTime++;
//                        runing_loss += mse_loss;
//                        if(runTime == 100) {
//                            String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + runing_loss/100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                        	System.out.println(msg);
//                        	runTime = 0;
//                        	runing_loss = 0;
//                        }
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
               
                if (i > 0 && i % 2 == 0) {
                    String save_model_path = weightPath + "/dit_b/2_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_ICPlan(LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

            DiT_ORG network = (DiT_ORG) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize , 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
         
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            float runing_loss = 0.0f;
            int runTime = 0;
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                trainingData.loadData(indexs[0], latend, condInput, 0);

                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);

                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);
//                    xt.showDM();
//                    ut.showDM("ut");
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);
//                    lossDiff.showDM();
                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);
                    
                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
//                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss;
//                        runTime++;
//                        runing_loss += mse_loss;
//                        if(runTime == 100) {
//                            String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + runing_loss/100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                        	System.out.println(msg);
//                        	runTime = 0;
//                        	runing_loss = 0;
//                        }
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
               
                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/dit_b2_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_ICPlan2(LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT network = (FluxDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
//                    RandomUtils.gaussianRandom(noise, 0, 1);

                    trainingData.loadData(indexs[it], latend, condInput, it);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                  
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);

                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
      
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
//                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;
//                    String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                    System.out.println(msg);
                    this.batchIndex++;
                    
                    if (it > 0 && it % weightCount == 0) {
                        String save_model_path = weightPath + "/flux_dit_xl2_" + i + "_" + it + ".model";
                        ModelUtils.saveModel(network, save_model_path);
                    }
                    
                }

//                if (i > 0 && i % weightCount == 0) {
//                    String save_model_path = weightPath + "/flux_dit_xl1_" + i + ".model";
//                    ModelUtils.saveModel(network, save_model_path);
//                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_ICPlan2(FluxDiT ema, LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT network = (FluxDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);

                    trainingData.loadData(indexs[it], latend, condInput, it);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                  
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);

                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
      
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * update ema
                     */
                    if(i == 0 && it == 0) {
                    	ema.copyParams(network);        
                    }
                    ema.update_ema(network, 0.9999f);
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;
                    this.batchIndex++;
                    
                    if (it > 0 && it % weightCount == 0) {
                        String save_model_path = weightPath + "/flux_dit_l1_" + i + "_" + it + ".model";
                        ModelUtils.saveModel(network, save_model_path);
                        ema.main.labelEmbd.setY_embedding(network.main.labelEmbd.getY_embedding());
                        String save_model_ema_path = weightPath + "/flux_dit_l1_ema" + i + "_" + it + ".model";
                        ModelUtils.saveModel(ema, save_model_ema_path);
                    }
                    
                }

                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_ICPlan2_resume(FluxDiT ema, LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT network = (FluxDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);

                    trainingData.loadData(indexs[it], latend, condInput, it);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                  
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);

                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
      
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * update ema
                     */
                    ema.update_ema(network, 0.9999f);
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;
                    this.batchIndex++;
                    
                    if (it > 0 && it % weightCount == 0) {
                        String save_model_path = weightPath + "/flux_dit_l1_" + i + "_" + it + ".model";
                        ModelUtils.saveModel(network, save_model_path);
                        ema.main.labelEmbd.setY_embedding(network.main.labelEmbd.getY_embedding());
                        String save_model_ema_path = weightPath + "/flux_dit_l1_ema" + i + "_" + it + ".model";
                        ModelUtils.saveModel(ema, save_model_ema_path);
                    }
                    
                }

                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_REPA_ICPlan(Dinov2 repa, SDImageDataLoaderEN dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT_REPA network = (FluxDiT_REPA) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
//            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);

                    trainingData.loadData(indexs[it], latend, condInput, it);
                    dataLoader.loadData(indexs[it], img);
                    
                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);
                    
                    /**
                     * cos loss
                     */
//                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
//                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);
//                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();

//                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength;
//                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

//                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                    System.out.println(msg);
                    
                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_ddt_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_ICPlan(Dinov2 repa, SDImageDataLoaderEN dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT_SPRINT network = (FluxDiT_SPRINT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
//            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / cfm_loss.dataLength * -1;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_ICPlan2(Dinov2 repa, SDImageLoader dataLoader, LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaDiT network = (OmegaDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
       
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
//            Tensor idskeep = new Tensor(batchSize, 1, 1, (int)(network.time * (1 - network.token_drop_ratio)), true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);
                    
//                    int hw = (int) Math.sqrt(network.time);
            
//                    RandomMaskUtils.getStructuredMaskWithRandomOffset_idskeep_tensor(batchSize, hw, hw, 2, 1, idskeep);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
//                    Tensor output = null;
//                    if(network.token_drop_ratio > 0) {
//                    	output = network.forward(xt, t, condInput, cos, sin, idskeep);
//                    }else {
//                    	output = network.forward(xt, t, condInput, cos, sin);
//                    }

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
//                    if(network.token_drop_ratio > 0) {
//                    	network.back(lossDiff, cos, sin, idskeep);
//                    }else {
//                    	network.back(lossDiff, cos, sin);
//					}
                    	
                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_ICPlan(Dinov2 repa, SDImageLoader dataLoader, LatendDataset_t5_clip trainingData, ICPlan icplan, String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaDiTFullLabel network = (OmegaDiTFullLabel) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor clipInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            Tensor t5Input = new Tensor(batchSize * trainingData.t5MaxTime, 1, 1, trainingData.t5Embd, true);

            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, clipInput, t5Input, it);
                    dataLoader.loadData(indexs[it], next, img, it);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, clipInput, t5Input, cos, sin);

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    	
                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_ICPlan2(Dinov2 repa, SDImageDataLoaderEN dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, float shift_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaDiT network = (OmegaDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor idskeep = new Tensor(batchSize, 1, 1, (int)(network.time * (1 - network.token_drop_ratio)), true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);
                    
                    int hw = (int) Math.sqrt(network.time);
            
                    RandomMaskUtils.getStructuredMaskWithRandomOffset_idskeep_tensor(batchSize, hw, hw, 2, 1, idskeep);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                    network.tensorOP.add(latend, shift_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);
                    
                    /**
                     * forward
                     */
                    Tensor output = null;
                    if(network.token_drop_ratio > 0) {
                    	output = network.forward(xt, t, condInput, cos, sin, idskeep);
                    }else {
                    	output = network.forward(xt, t, condInput, cos, sin);
                    }
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);
                    
                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    if(network.token_drop_ratio > 0) {
                    	network.back(lossDiff, cos, sin, idskeep);
                    }else {
                    	network.back(lossDiff, cos, sin);
					}
                    	
                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_ICPlan2_512(Dinov2 repa, SDImageLoader dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaDiT network = (OmegaDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                    if (it > 0 && it % 5000 == 0) {
                        String save_model_path = weightPath + "/flux_sprint_b1_512_" + i + "_" + it + ".model";
                        ModelUtils.saveModel(network, save_model_path);
                    }
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_512_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_ICPlan_X(Dinov2 repa, SDImageLoader dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaDiT network = (OmegaDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor z = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor v = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor v_pred = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

//            Tensor delta = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t, 0.8f, 0.8f);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);
                    
                    /**
                     * Target x:  z = t * x + (1 - t) * e
                     * (clean latend) v = (x - z) / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_z(latend, t, noise, z);
                    icplan.compute_v(latend, t, z, v, 5e-2f);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(z, t, condInput, cos, sin);
                    
                    /**
                     * v_pred = (net_out - z) / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_v(output, t, z, v_pred, 5e-2f);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(v_pred, v);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(v_pred, v);
                    
                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(v, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(v_pred, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(v_pred, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);                    

                    icplan.compute_dv(lossDiff, t, lossDiff, 5e-2f);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    	
                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if((it + 1) % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + (it + 1) + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                    if (it > 0 && it % 20000 == 0) {
                        String save_model_path = weightPath + "/flux_sprint_b1_512_" + i + "_" + it + ".model";
                        ModelUtils.saveModel(network, save_model_path);
                    }
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Self_Flow_ICPlan_V(OmegaDiT_Self_Flow ema,LatendDataset trainingData,ICPlan icplan,String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaDiT_Self_Flow network = (OmegaDiT_Self_Flow) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor s = new Tensor(batchSize, 1, 1, 1, true);
            Tensor teacherT = new Tensor(batchSize, 1, 1, 1, true);
            
            Tensor mask = new Tensor(batchSize * (trainingData.clipMaxTime + network.main.hw), 1, 1, 1, true);
            
            Tensor s_patch_t = new Tensor(batchSize * (trainingData.clipMaxTime + network.main.hw), 1, 1, 1, true);
            Tensor t_patch_t = new Tensor(batchSize * (trainingData.clipMaxTime + network.main.hw), 1, 1, 1, true);
            
            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            int gh = trainingData.height / network.patchSize;
            int gw = trainingData.width / network.patchSize;
            
            Tensor t_xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor sf_loss = new Tensor(batchSize * network.main.hw , 1, 1, 1, true);
            Tensor sf_loss_diff = new Tensor(batchSize * network.main.hw, 1, 1, 1, true);
            sf_loss_diff.fill(-0.8f/sf_loss.dataLength, network.tensorOP.op);
            Tensor all_dStudent = new Tensor(batchSize * (trainingData.clipMaxTime + network.main.hw), 1, 1, network.hiddenSize, true);
            Tensor dStudent = new Tensor(batchSize * network.main.hw, 1, 1, network.hiddenSize, true);
            
            Tensor student_z = new Tensor(batchSize * network.main.hw, 1, 1, network.hiddenSize, true);
            Tensor teacher_z = new Tensor(batchSize *  network.main.hw, 1, 1, network.hiddenSize, true);
            
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            int hw = network.main.hw;
            int maxContextLen = network.maxContextLen;
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t, 0.8f, 0.8f);
                    icplan.t(s, 0.8f, 0.8f);
                    
                    icplan.maximum(t, s, teacherT);
                    
                    GPUOP.getInstance().cudaRandom(mask);//0-1
                    icplan.expand_mask_skip_text(t, s, mask, s_patch_t,
                            trainingData.clipMaxTime + network.main.hw, trainingData.clipMaxTime, 0.25f);
                    icplan.expand_(teacherT, t_patch_t, trainingData.clipMaxTime + network.main.hw);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(s_patch_t, noise, latend, xt, trainingData.channel, gh, gw, network.patchSize, trainingData.clipMaxTime);
                    icplan.compute_ut(s_patch_t, noise, latend, ut, trainingData.channel, gh, gw, network.patchSize);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, s_patch_t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);
                    
                    if(i == 0 && it == 0) {
                    	ema.copyParams(network); 
                        ema.main.labelEmbd.setY_embedding(network.main.labelEmbd.getY_embedding());
                    	ema.RUN_MODEL = RunModel.EVAL;
                    }
                    
                    /**
                     * self flow
                     * projection loss
                     */
                    icplan.compute_xt(teacherT, noise, latend, t_xt);
                    Tensor all_teacher_z = ema.forward_teacher(t_xt, t_patch_t, condInput, cos, sin);

                    network.tensorOP.getByChannel(all_teacher_z, teacher_z, new int[] {batchSize, maxContextLen + hw, 1, network.hiddenSize}, maxContextLen, hw);
                    network.tensorOP.getByChannel(network.main.getZ(), student_z, new int[] {batchSize, maxContextLen + hw, 1, network.hiddenSize}, maxContextLen, hw);

                    /**
                     * # Cosine similarity loss
			           repr_loss = 1.0 - F.cosine_similarity(student_proj, teacher_repr.detach(), dim=-1)
                     */
                    icplan.cosine_similarity(student_z, teacher_z, sf_loss, -1, 1e-08f);
                    network.tensorOP.sub(1, sf_loss, sf_loss);
                    icplan.cosine_similarity_back(sf_loss_diff, student_z, teacher_z, dStudent, -1, 1e-08f);

                    network.tensorOP.getByChannel_back(all_dStudent, dStudent, new int[] {batchSize, maxContextLen + hw, 1, network.hiddenSize}, maxContextLen, hw);
                    network.main.setZGrad(all_dStudent);
                    
                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = icplan.cfm_loss(network.cudaManager, output, cfm_ut);
                    Tensor cfm_delta = icplan.cfm_loss_back(network.cudaManager, output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    	
                    /**
                     * update
                     */
                    network.clipGradNormFast(1.0f);
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * update ema
                     */
                    ema.update_ema(network, 0.9999f);
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(sf_loss.syncHost()) / sf_loss.dataLength * 0.8f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sf_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                    ema.main.labelEmbd.setY_embedding(network.main.labelEmbd.getY_embedding());
                    String save_model_ema_path = weightPath + "/flux_sf_ema" + i + ".model";
                    ModelUtils.saveModel(ema, save_model_ema_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_ICPlan_X(LatendDataset trainingData,ICPlan icplan,String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaDiT2 network = (OmegaDiT2) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor z = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor v = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor v_pred = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
//            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t, 0.8f, 0.8f);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    
                    /**
                     * Target x:  z = t * x + (1 - t) * e
                     * (clean latend) v = (x - z) / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_z(latend, t, noise, z);
                    icplan.compute_v(latend, t, z, v, 5e-2f);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(z, t, condInput, cos, sin);
                    
                    /**
                     * v_pred = (net_out - z) / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_v(output, t, z, v_pred, 5e-2f);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(v_pred, v);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(v_pred, v);
                    
//                    /**
//                     * cfm loss
//                     * Contrastive Flow Matching
//                     */
//                    network.tensorOP.roll(v, cfm_ut, 1, 0);
//                    Tensor cfm_loss = repa.cfm_loss(v_pred, cfm_ut);
//                    Tensor cfm_delta = repa.cfm_loss_back(v_pred, cfm_ut);
//                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
//                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);                    

                    icplan.compute_dv(lossDiff, t, lossDiff, 5e-2f);

                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    	
                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
//                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
//                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
//                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
//                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_ICPlan4(Dinov2 repa, SDImageDataLoaderEN dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT_SPRINT4 network = (FluxDiT_SPRINT4) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] pe_img = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos_img = pe_img[0];
            Tensor sin_img = pe_img[1];
            
            Tensor[] pe_txt = RoPEKernel.getCosAndSin2D(trainingData.clipMaxTime + 1, network.hiddenSize, network.headNum);
            Tensor cos_txt = pe_txt[0];
            Tensor sin_txt = pe_txt[1];
            
            sin_txt.showDM("sin_txt");
            
            Tensor cos = new Tensor(trainingData.clipMaxTime + 1 + network.time, 1, 1, network.hiddenSize/network.headNum, true);
            Tensor sin = new Tensor(trainingData.clipMaxTime + 1 + network.time, 1, 1, network.hiddenSize/network.headNum, true);     
            network.tensorOP.cat_batch(cos_txt, cos_img, cos);
            network.tensorOP.cat_batch(sin_txt, sin_img, sin);
            cos.view(1, 1, trainingData.clipMaxTime + 1 + network.time, network.hiddenSize/network.headNum);
            sin.view(1, 1, trainingData.clipMaxTime + 1 + network.time, network.hiddenSize/network.headNum);
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor idskeep = new Tensor(batchSize, 1, 1, (int)(network.time * (1 - network.token_drop_ratio)), true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);
                    
                    RandomMaskUtils.getStructuredMaskWithRandomOffset_idskeep_tensor(batchSize, network.height, network.width, 2, 1, idskeep);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = null;
                    if(network.token_drop_ratio > 0) {
                    	output = network.forward(xt, t, condInput, cos, sin, idskeep);
                    }else {
                    	output = network.forward(xt, t, condInput, cos, sin);
                    }

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    if(network.token_drop_ratio > 0) {
                    	network.back(lossDiff, cos, sin, idskeep);
                    }else {
                    	network.back(lossDiff, cos, sin);
					}
                    	
                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 1 == 0) {
                        	loss_100 = loss_100 / 1;
                        	z_loss_100 = z_loss_100 / 1;
                        	cfm_loss_100 = cfm_loss_100 / 1;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_ICPlan3(Dinov2 repa, SDImageDataLoaderEN dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT_SPRINT3 network = (FluxDiT_SPRINT3) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
//                    icplan.t_time_shift(t, latend.channel, latend.height, latend.width);
//                    t.showDM();
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_ICPlan5(Dinov2 repa, SDImageDataLoaderEN dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT_TREAD network = (FluxDiT_TREAD) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
//                    icplan.t_time_shift(t, latend.channel, latend.height, latend.width);
//                    t.showDM();
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_Reg_ICPlan(Dinov2 repa, SDImageDataLoaderEN dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT_SPRINT_REG network = (FluxDiT_SPRINT_REG) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor ct = new Tensor(batchSize, 1, 1, network.cls_dim, true);
            Tensor cut = new Tensor(batchSize, 1, 1, network.cls_dim, true);
            Tensor cfm_cut = new Tensor(batchSize, 1, 1, network.cls_dim, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cls_noise = new Tensor(batchSize, 1, 1, network.cls_dim, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                float cls_loss_100 = 0.0f;
                float cfm_cls_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    GPUOP.getInstance().cudaRandn(cls_noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * get cls_token
                     */
                    Tensor z = repa.forward_features_all(img);
                    Tensor cls_token = repa.getClstokens();
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);
                    
                    /**
                     * cls_token add noise
                     */
                    icplan.compute_xt(t, cls_noise, cls_token, ct);
                    icplan.compute_ut(t, cls_noise, cls_token, cut);
                    
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, ct, cos, sin);
                    
                    /**
                     * loss img
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss img diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * loss cls
                     */
                    Tensor cls_loss = repa.cls_loss(network.main.getCLS(), cut);
                    Tensor cls_delta = repa.cls_loss_back(network.main.getCLS(), cut);
                    network.tensorOP.mul(cls_delta, 0.03f, cls_delta);
//                    cls_delta.showDM("cls_delta");
                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    network.tensorOP.roll(cut, cfm_cut, 1, 0);
                    Tensor cfm_cls_loss = repa.cfm_cls_loss(network.main.getCLS(), cfm_cut);
                    Tensor cfm_cls_delta = repa.cfm_cls_loss_back(network.main.getCLS(), cfm_cut);
                    network.tensorOP.mul(cfm_cls_delta, -0.05f, cfm_cls_delta);
                    network.tensorOP.add(cls_delta, cfm_cls_delta, cls_delta);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_z_loss(network.main.getZ(), z);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cls_delta, cos, sin);

                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / cfm_loss.dataLength * -1;
                    	float cls_loss_mean = MatrixOperation.sum(cls_loss.syncHost()) / cls_loss.dataLength;
                    	float cfm_cls_loss_mean = MatrixOperation.sum(cfm_cls_loss.syncHost()) / cfm_cls_loss.dataLength * -1;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        cls_loss_100 += cls_loss_mean;
                        cfm_cls_loss_100 += cfm_cls_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	cls_loss_100 = cls_loss_100 / 100;
                        	cfm_cls_loss_100 = cfm_cls_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            System.err.println("cls_loss:"+cls_loss_100 + " cfm_cls_loss:" + cfm_cls_loss_100);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                            cls_loss_100 = 0;
                            cfm_cls_loss_100 = 0;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_REG_ICPlan(Dinov2 repa, SDImageDataLoaderEN dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT_REG network = (FluxDiT_REG) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor ct = new Tensor(batchSize, 1, 1, network.cls_dim, true);
            Tensor cut = new Tensor(batchSize, 1, 1, network.cls_dim, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cls_noise = new Tensor(batchSize, 1, 1, network.cls_dim, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    GPUOP.getInstance().cudaRandn(cls_noise);

                    trainingData.loadData(indexs[it], latend, condInput, it);
                    dataLoader.loadData(indexs[it], img);
                    
                    /**
                     * get cls_token
                     */
                    Tensor z = repa.forward_features_all(img);
                    Tensor cls_token = repa.getClstokens();
                    
                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);
                    
                    /**
                     * cls_token add noise
                     */
                    icplan.compute_xt(t, cls_noise, cls_token, ct);
                    icplan.compute_ut(t, cls_noise, cls_token, cut);
                    
                    
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, ct, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                    this.lossDiff = network.lossDiff(output, ut);
                    
                    /**
                     * cosine loss
                     */
                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);
                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
                    
                    /**
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_z_loss(network.main.getZ(), z);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * cls loss
                     */
                    Tensor cls_loss = repa.cls_loss(network.main.getCLS(), cut);
                    Tensor cls_delta = repa.cls_loss_back(network.main.getCLS(), cut);
                    network.main.finalLayer.setDCLS(cls_delta);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength;
                    	float cls_loss_mean = MatrixOperation.sum(cls_loss.syncHost()) / cls_loss.dataLength;
//                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean + cls_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_ddt_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux2_ICPlan(LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT2 network = (FluxDiT2) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);

                    trainingData.loadData(indexs[it], latend, condInput, it);
                    
                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                  
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);

                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
      
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
//                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_ddt_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux2_ICPlan(FluxDiT2 ema, LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT2 network = (FluxDiT2) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);

                    trainingData.loadData(indexs[it], latend, condInput, it);
                    
                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                  
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);

                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
      
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();
                    /**
                     * update ema
                     */
                    if(i == 0 && it == 0) {
                    	ema.copyParams(network);        
                    }
                    ema.update_ema(network, 0.9999f);
                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
//                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;
//                    String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                    System.out.println(msg);
                    this.batchIndex++;
                    
//                    if (it > 0 && it % weightCount == 0) {
//                        String save_model_path = weightPath + "/flux2_dit_xl2_" + i + "_" + it + ".model";
//                        ModelUtils.saveModel(network, save_model_path);
//                    }
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_ddt_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                    ema.main.labelEmbd.setY_embedding(network.main.labelEmbd.getY_embedding());
                    String save_model_ema_path = weightPath + "/flux_ddt_b1_ema" + i + ".model";
                    ModelUtils.saveModel(ema, save_model_ema_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux2_ICPlan_resume(FluxDiT2 ema, LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT2 network = (FluxDiT2) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);

                    trainingData.loadData(indexs[it], latend, condInput, it);
                    
                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                  
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);

                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
      
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();
                    /**
                     * update ema
                     */
                    ema.update_ema(network, 0.9999f);
                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;
                    this.batchIndex++;
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_ddt_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                    ema.main.labelEmbd.setY_embedding(network.main.labelEmbd.getY_embedding());
                    String save_model_ema_path = weightPath + "/flux_ddt_b1_ema" + i + ".model";
                    ModelUtils.saveModel(ema, save_model_ema_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux2_ICPlan_unsample(LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	FluxDiT2 network = (FluxDiT2) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor meanStd = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);

                    trainingData.loadData(indexs[it], meanStd, condInput, it);
                    Tensor latend = trainingData.sample(network.tensorOP, meanStd);
                    
                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                  
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);

                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
      
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
//                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;
//                    String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                    System.out.println(msg);
                    this.batchIndex++;
                    
//                    if (it > 0 && it % weightCount == 0) {
//                        String save_model_path = weightPath + "/flux2_dit_xl2_" + i + "_" + it + ".model";
//                        ModelUtils.saveModel(network, save_model_path);
//                    }
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_ddt_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_TXT_ICPlan2(LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

            DiT_TXT network = (DiT_TXT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
         
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            float runing_loss = 0.0f;
            int runTime = 0;
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
//                    RandomUtils.gaussianRandom(noise, 0, 1);

                    trainingData.loadData(indexs[it], latend, condInput, it);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

//                    xt.showDM();
//                    ut.showDM("ut");

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                  
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

//                    lossDiff.showDM();
                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);

                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
      
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
//                    	network.tensorOP.sum(this.loss, sum_loss);
//                    	float mse_loss = sum_loss.syncHost()[0] / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
//                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }

                    train_loss += this.currentError;
//                    String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                    System.out.println(msg);
                    this.batchIndex++;

//                    /**
//                     * update learning rate
//                     */
//                    this.updateLR(this.lr_step);
//                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
               
                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/dit_xl2_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_SANA_ICPlan2(LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

            SanaDiT network = (SanaDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
         
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);

                    trainingData.loadData(indexs[it], latend, condInput, it);

                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput);
                  
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

//                    lossDiff.showDM();
                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);

                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
      
                    /**
                     * back
                     */
                    network.back(lossDiff);

                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
//                    	network.tensorOP.sum(this.loss, sum_loss);
//                    	float mse_loss = sum_loss.syncHost()[0] / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
//                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss;

                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }

                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;

//                    /**
//                     * update learning rate
//                     */
//                    this.updateLR(this.lr_step);
//                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
               
                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/sana_dit_xl2_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_TXT_ICPlan(LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount, int gradAccSteps) {
        // TODO Auto-generated method stub
        try {

            DiT_TXT network = (DiT_TXT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
         
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            float runing_loss = 0.0f;
            int runTime = 0;
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                trainingData.loadData(indexs[0], latend, condInput, 0);

                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);

                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);
//                    xt.showDM();
//                    ut.showDM("ut");
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);
//                    lossDiff.showDM();
                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);
                    
                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    
                    /**
                     * update
                     */
                    if (gradAccSteps > 1) {
                        network.accGrad(gradAccSteps);
                    }
                    if (it > 1 && it % gradAccSteps == 0) {
                        if (this.network.CLIP_GRAD_NORM) {
                            this.network.clipGradNorm(1.0f);
                        }
                        this.network.update();
                    }
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
//                    	network.tensorOP.sum(this.loss, sum_loss);
//                    	float mse_loss = sum_loss.syncHost()[0] / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
//                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss;
//                        runTime++;
//                        runing_loss += mse_loss;
//                        if(runTime == 100) {
//                            String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + runing_loss/100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                        	System.out.println(msg);
//                        	runTime = 0;
//                        	runing_loss = 0;
//                        }
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }

                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
//                    /**
//                     * update learning rate
//                     */
//                    this.updateLR(this.lr_step);
//                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
               
                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/dit_xl2_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_TXT_ICPlan(LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, float scale_factor, int weightCount) {
        // TODO Auto-generated method stub
        try {

            MMDiT_RoPE network = (MMDiT_RoPE) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
         
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor cosine_similarity_loss = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                trainingData.loadData(indexs[0], latend, condInput, 0);

                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);

                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    icplan.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);
//                    lossDiff.showDM();
                    icplan.cosine_similarity_loss(output, ut, cosine_similarity_loss);
                    
                    icplan.cosine_similarity_loss_back(output, ut, cosine_similarity_loss);
                    
                    network.tensorOP.add(lossDiff, cosine_similarity_loss, lossDiff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
//                    String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                    System.out.println(msg);
                    this.batchIndex++;
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * update learning rate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    if (it > 0 && it % weightCount == 0) {
                        String save_model_path = weightPath + "/mmdit_xl1_" + i + "_" + it + ".model";
                        ModelUtils.saveModel(network, save_model_path);
                    }
                }
               
//                if (i > 0 && i % weightCount == 0) {
//                    String save_model_path = weightPath + "/mmdit_b2_" + i + ".model";
//                    ModelUtils.saveModel(network, save_model_path);
//                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_ORG_iddpm(LatendDataset trainingData,IDDPM iddpm,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {

            DiT_ORG network = (DiT_ORG) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize , 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
         
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            int T = 1000;

            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                trainingData.loadData(indexs[0], latend, condInput, 0);
                
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);
                    
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:" + vb_loss);
                    	System.out.println("mse_loss:" + mse_loss);
                        this.currentError = mse_loss + vb_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
               
                if (i > 0 && i % 2 == 0) {
                    String save_model_path = weightPath + "/dit_xl2_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_pixart_iddpm(LatendDataset trainingData,IDDPM iddpm,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {

            PixArtDiT network = (PixArtDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize , 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
         
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            int T = 1000;

            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                trainingData.loadData(indexs[0], latend, condInput, 0);
                
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);
                    
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                        this.currentError = mse_loss + vb_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
               
                if (this.trainIndex % 1 == 0) {
                    String save_model_path = weightPath + "/pixart_dit_" + this.trainIndex + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_ORG_iddpm(SDImageDataLoaderEN trainingData, SD_VAE vae, ClipTextModel clip,IDDPM iddpm,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {
//            CUDAModules.initCUDAFunctions();
            DiT_ORG network = (DiT_ORG) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            String[] labels = new String[batchSize];
            int T = 1000;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);
            
            Tensor condInput = null;
            Tensor latend = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);

                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                        this.currentError = mse_loss + vb_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    labels[0] = "A young girl in cap and shorts with letter 'W' swing in the bule water, surrounded by a dynamic energy.";
                    labels[1] = "a vibrant anime mountain lands";
                    labels[2] = "A woman fly in the sky, wearing a red top with a sheer overlay and blue jeans.";
                    labels[3] = "a 3d close-up of stylized white flowers with intricate details, lush leaves, and foliage, bathed in dramatic chiaroscuro lighting against a dark background, high resolution, sharp focus.";
                    labels[4] = "a majestic tiger face in a lush, natural landscape, with intricate fur details and rich textures, bathed in soft golden hour light, high resolution, photorealistic.";
                    labels[5] = "A lovely corgi was walking on the bottom of the sea. There was a turtle swimming beside him. There were many colorful fish around";
                    trainingData.loadLabel_offset(label, 0, labels[0]);
                    trainingData.loadLabel_offset(label, 1, labels[1]);
                    trainingData.loadLabel_offset(label, 2, labels[2]);
                    trainingData.loadLabel_offset(label, 3, labels[3]);
                    trainingData.loadLabel_offset(label, 4, labels[4]);
                    trainingData.loadLabel_offset(label, 5, labels[5]);
                    condInput = clip.forward(label);
                    testDiT_IDDPM(i + "", latend, noise, t, condInput, cos, sin, mean, var, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = "/omega/models/anime_dit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_ORG_iddpm_no_kl(SDImageDataLoaderEN trainingData, SD_VAE vae, ClipTextModel clip,IDDPM iddpm,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {
//            CUDAModules.initCUDAFunctions();
            DiT_ORG2 network = (DiT_ORG2) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            String[] labels = new String[batchSize];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor score = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor condInput = null;
            Tensor latend = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniform(t);

                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);

                    /**
                     * back
                     */
                    network.back(this.lossDiff, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    labels[0] = "A young girl in cap and shorts with letter 'W' swing in the bule water, surrounded by a dynamic energy.";
                    labels[1] = "a vibrant anime mountain lands";
                    labels[2] = "A woman fly in the sky, wearing a red top with a sheer overlay and blue jeans.";
                    labels[3] = "a 3d close-up of stylized white flowers with intricate details, lush leaves, and foliage, bathed in dramatic chiaroscuro lighting against a dark background, high resolution, sharp focus.";
                    labels[4] = "a majestic tiger face in a lush, natural landscape, with intricate fur details and rich textures, bathed in soft golden hour light, high resolution, photorealistic.";
                    labels[5] = "A lovely corgi was walking on the bottom of the sea. There was a turtle swimming beside him. There were many colorful fish around";
                    trainingData.loadLabel_offset(label, 0, labels[0]);
                    trainingData.loadLabel_offset(label, 1, labels[1]);
                    trainingData.loadLabel_offset(label, 2, labels[2]);
                    trainingData.loadLabel_offset(label, 3, labels[3]);
                    trainingData.loadLabel_offset(label, 4, labels[4]);
                    trainingData.loadLabel_offset(label, 5, labels[5]);
                    condInput = clip.forward(label);
                    testDiT_IDDPM(i + "", latend, noise, t, condInput, cos, sin, score, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = "/omega/models/anime_dit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_iddpm(SDImageDataLoaderEN trainingData, SD_VAE vae, ClipTextModel clip,IDDPM iddpm,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {

        	MMDiT network = (MMDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            String[] labels = new String[batchSize];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor score = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor condInput = null;
            Tensor latend = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniform(t);

                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);

                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    labels[0] = "A young girl in cap and shorts with letter 'W' swing in the bule water, surrounded by a dynamic energy.";
                    labels[1] = "a vibrant anime mountain lands";
                    labels[2] = "A woman fly in the sky, wearing a red top with a sheer overlay and blue jeans.";
                    labels[3] = "a 3d close-up of stylized white flowers with intricate details, lush leaves, and foliage, bathed in dramatic chiaroscuro lighting against a dark background, high resolution, sharp focus.";
                    labels[4] = "a majestic tiger face in a lush, natural landscape, with intricate fur details and rich textures, bathed in soft golden hour light, high resolution, photorealistic.";
                    labels[5] = "A lovely corgi was walking on the bottom of the sea. There was a turtle swimming beside him. There were many colorful fish around";
                    trainingData.loadLabel_offset(label, 0, labels[0]);
                    trainingData.loadLabel_offset(label, 1, labels[1]);
                    trainingData.loadLabel_offset(label, 2, labels[2]);
                    trainingData.loadLabel_offset(label, 3, labels[3]);
                    trainingData.loadLabel_offset(label, 4, labels[4]);
                    trainingData.loadLabel_offset(label, 5, labels[5]);
                    condInput = clip.forward(label);
                    testDiT_IDDPM(i + "", latend, noise, t, condInput, score, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = "/omega/models/anime_dit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_iddpm2(SDImageDataLoaderEN trainingData, SD_VAE vae, ClipTextModel clip,IDDPM iddpm,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {

        	MMDiT network = (MMDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * trainingData.maxContextLen, 1, 1, 1, true);
            Tensor eosIds = new Tensor(batchSize, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            String[] labels = new String[batchSize];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor score = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor condInput = new Tensor(batchSize, 1, 1, network.textEmbedDim, true);
            Tensor latend = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniform(t);

                    trainingData.loadData(indexs[it], input, label, noise, labels, eosIds);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.get_clip_prompt_embeds(label, eosIds, condInput);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);

                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    labels[0] = "A young girl in cap and shorts with letter 'W' swing in the bule water, surrounded by a dynamic energy.";
                    labels[1] = "a vibrant anime mountain lands";
                    labels[2] = "A woman fly in the sky, wearing a red top with a sheer overlay and blue jeans.";
                    labels[3] = "a 3d close-up of stylized white flowers with intricate details, lush leaves, and foliage, bathed in dramatic chiaroscuro lighting against a dark background, high resolution, sharp focus.";
                    labels[4] = "a majestic tiger face in a lush, natural landscape, with intricate fur details and rich textures, bathed in soft golden hour light, high resolution, photorealistic.";
                    labels[5] = "A lovely corgi was walking on the bottom of the sea. There was a turtle swimming beside him. There were many colorful fish around";
                    trainingData.loadLabel_offset(label, 0, labels[0], eosIds);
                    trainingData.loadLabel_offset(label, 1, labels[1], eosIds);
                    trainingData.loadLabel_offset(label, 2, labels[2], eosIds);
                    trainingData.loadLabel_offset(label, 3, labels[3], eosIds);
                    trainingData.loadLabel_offset(label, 4, labels[4], eosIds);
                    trainingData.loadLabel_offset(label, 5, labels[5], eosIds);
                    condInput = clip.get_clip_prompt_embeds(label, eosIds, condInput);
                    testDiT_IDDPM(i + "", latend, noise, t, condInput, score, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = "/omega/models/anime_dit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_iddpm(LatendDataset trainingData,IDDPM iddpm,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {

        	MMDiT network = (MMDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize , 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                
                int[][] indexs = trainingData.shuffle();

                trainingData.loadData(indexs[0], latend, condInput, 0);
                
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < trainingData.count_it; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniform(t);

                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
//                    long startLoad = System.nanoTime();
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    
//                    System.out.println("load cost:"+(System.nanoTime() - startLoad)/1e6+"ms.");
                    
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);

                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput);

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);

                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + trainingData.count_it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                
                if (i > 0 && i % 10 == 0) {
                    String save_model_path = "/omega/models/anime_dit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / trainingData.count_it + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_rope_iddpm_kl_disp_loss(LatendDataset trainingData,IDDPM iddpm,String weightPath, float scale_factor, int depthIdx, float lamda) {
        // TODO Auto-generated method stub
        try {
        	MMDiT_RoPE network = (MMDiT_RoPE) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize , 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
         
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            int T = 1000;

            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                trainingData.loadData(indexs[0], latend, condInput, 0);
                
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);
                    
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    float dispLoss = network.disp_loss(depthIdx, lamda);
                    
                    network.disp_loss_back(depthIdx, lamda);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                    	System.out.println("disp_loss:"+dispLoss);
                        this.currentError = mse_loss + vb_loss + dispLoss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
               
                if (i > 0 && i % 10 == 0) {
                    String save_model_path = "/omega/models/anime_mmdit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_rope_iddpm_kl(LatendDataset trainingData,IDDPM iddpm,String weightPath, float scale_factor,Tensor latend_mean,Tensor latend_std) {
        // TODO Auto-generated method stub
        try {
        	MMDiT_RoPE network = (MMDiT_RoPE) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize , 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
         
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            int T = 1000;

            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                trainingData.loadData(indexs[0], latend, condInput, 0);
                
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);
                    
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    iddpm.latend_norm(latend, latend_mean, latend_std);
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                        this.currentError = mse_loss + vb_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
               
                if (i > 0 && i % 10 == 0) {
                    String save_model_path = weightPath + "vavae_mmdit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_rope_iddpm_kl_disp_loss(LatendDataset trainingData,IDDPM iddpm,String weightPath, float scale_factor, int depthIdx, float lamda,Tensor latend_mean,Tensor latend_std) {
        // TODO Auto-generated method stub
        try {
        	MMDiT_RoPE network = (MMDiT_RoPE) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize , 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
         
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            int T = 1000;

            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                trainingData.loadData(indexs[0], latend, condInput, 0);
                
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);
                    
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    iddpm.latend_norm(latend, latend_mean, latend_std);
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    float dispLoss = network.disp_loss(depthIdx, lamda);
                    
                    network.disp_loss_back(depthIdx, lamda);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                    	System.out.println("disp_loss:"+dispLoss);
                        this.currentError = mse_loss + vb_loss + dispLoss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
               
                if (i > 0 && i % 10 == 0) {
                    String save_model_path = "/omega/models/vavae_mmdit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_iddpm_disp_loss(LatendDataset trainingData,IDDPM iddpm,String weightPath, float scale_factor, int depthIdx, float lamda) {
        // TODO Auto-generated method stub
        try {

        	MMDiT network = (MMDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize , 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                
                int[][] indexs = trainingData.shuffle();

                trainingData.loadData(indexs[0], latend, condInput, 0);
                
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < trainingData.count_it; it++) {
                    long start = System.nanoTime();
//                    if (Math.abs(this.currentError) <= this.error) {
//                        break;
//                    }
                    
                    RandomUtils.uniform(t);

                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);

                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput);

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);

                    float dispLoss = network.disp_loss(depthIdx, lamda);
                   
                    network.disp_loss_back(depthIdx, lamda);
                    
                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("mse_loss:"+mse_loss);
                    	System.out.println("disp_loss:"+dispLoss);
                        this.currentError = mse_loss + dispLoss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + trainingData.count_it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = "/omega/models/dit/anime_mmdit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / trainingData.count_it + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_RoPE_iddpm(SDImageDataLoaderEN trainingData, SD_VAE vae, ClipTextModel clip,IDDPM iddpm,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {

        	MMDiT_RoPE network = (MMDiT_RoPE) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            String[] labels = new String[batchSize];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor score = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor condInput = null;
            Tensor latend = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniform(t);

                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);

                    /**
                     * back
                     */
                    network.back(this.lossDiff, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    labels[0] = "A young girl in cap and shorts with letter 'W' swing in the bule water, surrounded by a dynamic energy.";
                    labels[1] = "a vibrant anime mountain lands";
                    labels[2] = "A woman fly in the sky, wearing a red top with a sheer overlay and blue jeans.";
                    labels[3] = "a 3d close-up of stylized white flowers with intricate details, lush leaves, and foliage, bathed in dramatic chiaroscuro lighting against a dark background, high resolution, sharp focus.";
                    labels[4] = "a majestic tiger face in a lush, natural landscape, with intricate fur details and rich textures, bathed in soft golden hour light, high resolution, photorealistic.";
                    labels[5] = "A lovely corgi was walking on the bottom of the sea. There was a turtle swimming beside him. There were many colorful fish around";
                    trainingData.loadLabel_offset(label, 0, labels[0]);
                    trainingData.loadLabel_offset(label, 1, labels[1]);
                    trainingData.loadLabel_offset(label, 2, labels[2]);
                    trainingData.loadLabel_offset(label, 3, labels[3]);
                    trainingData.loadLabel_offset(label, 4, labels[4]);
                    trainingData.loadLabel_offset(label, 5, labels[5]);
                    condInput = clip.forward(label);
                    test_MMDiT_RoPE_IDDPM(i + "", latend, noise, t, condInput, cos, sin, score, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = "/omega/models/anime_mmdit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_RoPE_iddpm2(SDImageDataLoaderEN trainingData, SD_VAE vae, ClipTextModel clip,IDDPM iddpm,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {

        	MMDiT_RoPE network = (MMDiT_RoPE) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * trainingData.maxContextLen, 1, 1, 1, true);
            Tensor eosIds = new Tensor(batchSize, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            String[] labels = new String[batchSize];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor score = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor condInput = new Tensor(batchSize, 1, 1, network.textEmbedDim, true);
            Tensor latend = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniform(t);

                    trainingData.loadData(indexs[it], input, label, noise, labels, eosIds);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.get_clip_prompt_embeds(label, eosIds, condInput);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);

                    /**
                     * back
                     */
                    network.back(this.lossDiff, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    labels[0] = "A young girl in cap and shorts with letter 'W' swing in the bule water, surrounded by a dynamic energy.";
                    labels[1] = "a vibrant anime mountain lands";
                    labels[2] = "A woman stand on the cloud, wearing a red top with a sheer overlay and blue jeans.";
                    labels[3] = "a 3d close-up of stylized white flowers with intricate details, lush leaves, and foliage, bathed in dramatic chiaroscuro lighting against a dark background, high resolution, sharp focus.";
                    labels[4] = "a majestic tiger face in a lush, natural landscape, with intricate fur details and rich textures, bathed in soft golden hour light, high resolution, photorealistic.";
                    labels[5] = "A lovely dog was walking on the bottom of the sea. There was a turtle swimming beside him. There were many colorful fish around";
                    trainingData.loadLabel_offset(label, 0, labels[0], eosIds);
                    trainingData.loadLabel_offset(label, 1, labels[1], eosIds);
                    trainingData.loadLabel_offset(label, 2, labels[2], eosIds);
                    trainingData.loadLabel_offset(label, 3, labels[3], eosIds);
                    trainingData.loadLabel_offset(label, 4, labels[4], eosIds);
                    trainingData.loadLabel_offset(label, 5, labels[5], eosIds);
                    condInput = clip.get_clip_prompt_embeds(label, eosIds, condInput);
                    test_MMDiT_RoPE_IDDPM(i + "", latend, noise, t, condInput, cos, sin, score, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = "/omega/models/anime_mmdit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_RoPE_iddpm2(SDImageDataLoaderEN trainingData, SD_VAE vae, ClipTextModel clip,IDDPM iddpm,String testPath,String weightPath, float scale_factor, int depthIdx, float lamda) {
        // TODO Auto-generated method stub
        try {

        	MMDiT_RoPE network = (MMDiT_RoPE) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * trainingData.maxContextLen, 1, 1, 1, true);
            Tensor eosIds = new Tensor(batchSize, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            String[] labels = new String[batchSize];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor score = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor condInput = new Tensor(batchSize, 1, 1, network.textEmbedDim, true);
            Tensor latend = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniform(t);

                    trainingData.loadData(indexs[it], input, label, noise, labels, eosIds);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.get_clip_prompt_embeds(label, eosIds, condInput);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);
                    
                    float dispLoss = network.disp_loss(depthIdx, lamda);
                    network.disp_loss_back(depthIdx, lamda);
                    
                    /**
                     * back
                     */
                    network.back(this.lossDiff, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("mse_loss:"+mse_loss);
                    	System.out.println("dispLoss:"+dispLoss);
                        this.currentError = mse_loss + dispLoss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    labels[0] = "A young girl in cap and shorts with letter 'W' swing in the bule water, surrounded by a dynamic energy.";
                    labels[1] = "a vibrant anime mountain lands";
                    labels[2] = "A woman stand on the cloud, wearing a red top with a sheer overlay and blue jeans.";
                    labels[3] = "a 3d close-up of stylized white flowers with intricate details, lush leaves, and foliage, bathed in dramatic chiaroscuro lighting against a dark background, high resolution, sharp focus.";
                    labels[4] = "a majestic tiger face in a lush, natural landscape, with intricate fur details and rich textures, bathed in soft golden hour light, high resolution, photorealistic.";
                    labels[5] = "A lovely dog was walking on the bottom of the sea. There was a turtle swimming beside him. There were many colorful fish around";
                    trainingData.loadLabel_offset(label, 0, labels[0], eosIds);
                    trainingData.loadLabel_offset(label, 1, labels[1], eosIds);
                    trainingData.loadLabel_offset(label, 2, labels[2], eosIds);
                    trainingData.loadLabel_offset(label, 3, labels[3], eosIds);
                    trainingData.loadLabel_offset(label, 4, labels[4], eosIds);
                    trainingData.loadLabel_offset(label, 5, labels[5], eosIds);
                    condInput = clip.get_clip_prompt_embeds(label, eosIds, condInput);
                    test_MMDiT_RoPE_IDDPM(i + "", latend, noise, t, condInput, cos, sin, score, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = "/omega/models/anime_mmdit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_RoPE_iddpm(LatendDataset trainingData, IDDPM iddpm, String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {

        	MMDiT_RoPE network = (MMDiT_RoPE) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize, 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
    
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            Tensor mean = new Tensor(4, 1, 1, 1, new float[] {1.2692487f,0.53773075f,-0.30631456f,1.6842138f}, true);
            Tensor std = new Tensor(4, 1, 1, 1, new float[] {9.447528f,6.495828f,7.30328f,6.17809f}, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                
                int[][] indexs = trainingData.shuffle();
                
                trainingData.loadData(indexs[0], latend, condInput, 0);
                
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < trainingData.count_it; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniform(t);
                    
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    iddpm.latend_norm(latend, mean, std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);

                    /**
                     * back
                     */
                    network.back(this.lossDiff, cos, sin);
                    
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + trainingData.count_it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
              
                if (i > 0 && i % 1 == 0) {
                    String save_model_path = weightPath+"/anime_mmdit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / trainingData.count_it + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_RoPE_iddpm(LatendDataset trainingData, IDDPM iddpm, Tensor latend_mean, Tensor latend_std, String weightPath, float scale_factor,int weightCount) {
        // TODO Auto-generated method stub
        try {

        	MMDiT_RoPE network = (MMDiT_RoPE) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize, 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
    
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                
                int[][] indexs = trainingData.shuffle();
                
                trainingData.loadData(indexs[0], latend, condInput, 0);
                
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < trainingData.count_it; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniform(t);
                    
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    iddpm.latend_norm(latend, latend_mean, latend_std);    
                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);

                    /**
                     * back
                     */
                    network.back(this.lossDiff, cos, sin);
                    
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + trainingData.count_it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
              
                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath+"/anime_mmdit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / trainingData.count_it + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMDiT_RoPE_iddpm_disp_loss(LatendDataset trainingData, IDDPM iddpm, String weightPath, float scale_factor, int depthIdx, float lamda) {
        // TODO Auto-generated method stub
        try {

        	MMDiT_RoPE network = (MMDiT_RoPE) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize, 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
    
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                
                int[][] indexs = trainingData.shuffle();
                
                trainingData.loadData(indexs[0], latend, condInput, 0);
                
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < trainingData.count_it; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniform(t);
                    
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();

                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);
                    
                    float dispLoss = network.disp_loss(depthIdx, lamda);
                    
                    network.disp_loss_back(depthIdx, lamda);
                    
                    /**
                     * back
                     */
                    network.back(this.lossDiff, cos, sin);
                    
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("mse_loss:"+mse_loss);
                    	System.out.println("dispLoss:"+dispLoss);
                        this.currentError = mse_loss + dispLoss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + trainingData.count_it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
              
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = "/omega/models/anime_mmdit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / trainingData.count_it + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_ORG_iddpm(SDImageDataLoader trainingData, VQVAE2 vae, ClipText clip,IDDPM iddpm,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {

            DiT_ORG network = (DiT_ORG) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            Tensor mask = new Tensor(batchSize, 1, 1, network.maxContextLen, true);
//            Tensor context = null;
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            String[] labels = new String[batchSize];
            int T = 1000;

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);
            
            Tensor condInput = null;
            Tensor latend = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();

                    RandomUtils.uniformInt(T, t);

                    trainingData.loadData(indexs[it], input, label, mask, noise, labels);

                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label, mask);
//                    condInput.showDM();
//                    if (context == null) {
//                        context = condInput.createLike();
//                    }
//                    network.tensorOP.mul(condInput, condInput.norm(network.tensorOP), context);
//                    network.tensorOP.div(condInput, context, context);
//                    context.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                        this.currentError = mse_loss + vb_loss;
                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    testDiT_IDDPM(i + "", latend, noise, t, condInput, cos, sin, mean, var, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
//                if (i > 0 && i % 20 == 0) {
//                    String save_model_path = "/omega/models/anime_sd_" + i + ".model";
//                    ModelUtils.saveModel(network, save_model_path);
//                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");

            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_SRA_iddpm(SDImageDataLoaderEN trainingData, VQVAE2 vae, ClipTextModel clip,IDDPM iddpm,DiT_SRA teacher,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {
//            CUDAModules.initCUDAFunctions();
        	DiT_SRA network = (DiT_SRA) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor xteacher = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            String[] labels = new String[batchSize];
            int T = 1000;
//            float scale_factor = 0.18215f;
            int t_max = (int) (0.1f * T);
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor t_t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);
            
            Tensor condInput = null;
            Tensor latend = null;
            
            Tensor alignLoss = null;
            Tensor xrDelta = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);
                    RandomUtils.uniformInt(t_max, t_t);
                    network.tensorOP.sub(t, t_t, t_t);
                    network.tensorOP.clamp(t_t, 1, T - 1, t_t);

                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    iddpm.q_sample(latend, noise, xteacher, t_t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * snyc ema
                     */
                    if(i == 0 && it == 0) {
                    	teacher.copyParams(network);
                    }
                    
                    teacher.forward(xteacher, t_t, condInput, cos, sin);
                    Tensor txr = teacher.getXR();
                    Tensor xr = network.getXR();
                    
                    if(alignLoss == null || !alignLoss.checkShape(xr)) {
                    	alignLoss = Tensor.createGPUTensor(alignLoss, xr.shape(), true);
                    	xrDelta = Tensor.createGPUTensor(xrDelta, xr.shape(), true);
                    }
                    
                    network.smoothL1(xr, txr, alignLoss, 0.05f);
                    network.smoothL1Back(xr, txr, xrDelta, 0.05f);
                    float align_scale = 0.04f;
                    if(i > 149) {
                    	align_scale = (float) (0.4 * Math.pow(0.1, (i - 149) / 1000 + 1));
                    }
                    network.tensorOP.mul(xrDelta, align_scale, xrDelta);
                    network.setXRDelta(xrDelta);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * update ema
                     */
                    teacher.update_ema(network, 0.9999f);
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float align_loss = MatrixOperation.sum(alignLoss.syncHost()) / alignLoss.dataLength;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                    	System.out.println("align_loss:"+align_loss * align_scale);
                        this.currentError = mse_loss + vb_loss + align_loss * align_scale;
                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
//                    /**
//                     * update learning rate
//                     */
//                    this.updateLR(this.lr_step);
//                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    testDiT_SRA_IDDPM(i + "", latend, noise, t, condInput, cos, sin, mean, var, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
//                if (i > 0 && i % 20 == 0) {
//                    String save_model_path = "/omega/models/anime_sd_" + i + ".model";
//                    ModelUtils.saveModel(network, save_model_path);
//                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");

            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_ORG_SRA_iddpm(SDImageDataLoaderEN trainingData, VQVAE2 vae, ClipTextModel clip,IDDPM iddpm,DiT_ORG_SRA teacher,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {
//            CUDAModules.initCUDAFunctions();
        	DiT_ORG_SRA network = (DiT_ORG_SRA) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor xteacher = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            String[] labels = new String[batchSize];
            int T = 1000;
//            float scale_factor = 0.18215f;
            int t_max = (int) (0.1f * T);
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor t_t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);
            
            Tensor condInput = null;
            Tensor latend = null;
            
            Tensor alignLoss = null;
            Tensor xrDelta = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);
                    RandomUtils.uniformInt(t_max, t_t);
                    network.tensorOP.sub(t, t_t, t_t);
                    network.tensorOP.clamp(t_t, 1, T - 1, t_t);

                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    iddpm.q_sample(latend, noise, xteacher, t_t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * snyc ema
                     */
                    if(i == 0 && it == 0) {
                    	teacher.copyParams(network);
                    }
                    
                    teacher.forward(xteacher, t_t, condInput, cos, sin);
                    Tensor txr = teacher.getXR();
                    Tensor xr = network.getXR();
                    
                    if(alignLoss == null || !alignLoss.checkShape(xr)) {
                    	alignLoss = Tensor.createGPUTensor(alignLoss, xr.shape(), true);
                    	xrDelta = Tensor.createGPUTensor(xrDelta, xr.shape(), true);
                    }
                    
                    network.smoothL1(xr, txr, alignLoss, 0.05f);
                    network.smoothL1Back(xr, txr, xrDelta, 0.05f);
                    float align_scale = 0.04f;
                    if(i > 149) {
                    	align_scale = (float) (0.4 * Math.pow(0.1, (i - 149) / 1000 + 1));
                    }
                    network.tensorOP.mul(xrDelta, align_scale, xrDelta);
                    network.setXRDelta(xrDelta);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * update ema
                     */
                    teacher.update_ema(network, 0.9999f);
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float align_loss = MatrixOperation.sum(alignLoss.syncHost()) / alignLoss.dataLength;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                    	System.out.println("align_loss:"+align_loss * align_scale);
                        this.currentError = mse_loss + vb_loss + align_loss * align_scale;
                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    testDiT_ORG_SRA_IDDPM(i + "", latend, noise, t, condInput, cos, sin, mean, var, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = weightPath + "anime_dit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");

            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_ORG_SRA_iddpm(SDImageDataLoader trainingData, VQVAE2 vae, ClipText clip,IDDPM iddpm,DiT_ORG_SRA teacher,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {
//            CUDAModules.initCUDAFunctions();
        	DiT_ORG_SRA network = (DiT_ORG_SRA) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            Tensor mask = new Tensor(batchSize, 1, 1, network.maxContextLen, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor xteacher = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            String[] labels = new String[batchSize];
            int T = 1000;
//            float scale_factor = 0.18215f;
            int t_max = (int) (0.1f * T);
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor t_t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor mean = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor var = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor delta = new Tensor(batchSize, network.oChannel, network.height, network.width, true);
            
            Tensor condInput = null;
            Tensor latend = null;
            
            Tensor alignLoss = null;
            Tensor xrDelta = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);
                    RandomUtils.uniformInt(t_max, t_t);
                    network.tensorOP.sub(t, t_t, t_t);
                    network.tensorOP.clamp(t_t, 1, T - 1, t_t);

                    trainingData.loadData(indexs[it], input, label, mask, noise, labels);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label, mask);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    iddpm.q_sample(latend, noise, xteacher, t_t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * snyc ema
                     */
                    if(i == 0 && it == 0) {
                    	teacher.copyParams(network);
                    }
                    
                    teacher.forward(xteacher, t_t, condInput, cos, sin);
                    Tensor txr = teacher.getXR();
                    Tensor xr = network.getXR();
                    
                    if(alignLoss == null || !alignLoss.checkShape(xr)) {
                    	alignLoss = Tensor.createGPUTensor(alignLoss, xr.shape(), true);
                    	xrDelta = Tensor.createGPUTensor(xrDelta, xr.shape(), true);
                    }
                    
                    network.smoothL1(xr, txr, alignLoss, 0.05f);
                    network.smoothL1Back(xr, txr, xrDelta, 0.05f);
                    float align_scale = 0.04f;
                    if(i > 149) {
                    	align_scale = (float) (0.4 * Math.pow(0.1, (i - 149) / 1000 + 1));
                    }
                    network.tensorOP.mul(xrDelta, align_scale, xrDelta);
                    network.setXRDelta(xrDelta);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * update ema
                     */
                    teacher.update_ema(network, 0.9999f);
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float align_loss = MatrixOperation.sum(alignLoss.syncHost()) / alignLoss.dataLength;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                    	System.out.println("align_loss:"+align_loss * align_scale);
                        this.currentError = mse_loss + vb_loss + align_loss * align_scale;
                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);

                }
                if (i % 20 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    testDiT_ORG_SRA_IDDPM(i + "", latend, noise, t, condInput, cos, sin, mean, var, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }

                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");

            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_Anime2(SDImageDataLoaderEN trainingData, VQVAE2 vae, ClipTextModel clip) {
        // TODO Auto-generated method stub
        try {
//            CUDAModules.initCUDAFunctions();
            DiT network = (DiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            
            String[] labels = new String[batchSize];
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            float scale_factor = 0.18215f;
            //			float scale_factor = 0.143262f;
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor a = new Tensor(batchSize, 1, 1, 1, true);
            Tensor b = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor condInput = null;
            Tensor latend = null;
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    int[] t_data = RandomUtils.randomInt(0, T - 1, batchSize);
                    //					int[] t_data = new int[] {100, 902, 31, 698};
                    //					System.out.println(JsonUtils.toJson(t_data));
                    t.setData(t_data);
                    //					t.showDM();
                    float[] exsa1 = MatrixUtils.gather(sqrt_alphas_bar, t_data);
                    float[] exsa2 = MatrixUtils.gather(sqrt_one_minus_alphas_bar, t_data);
                    a.setData(exsa1);
                    b.setData(exsa2);
                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();
                    //					System.out.println("in");
                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    //					latend.showDMByOffset(0, 100, "before latend");
                    /**
                     * latend add noise
                     */
                    trainingData.addNoise(a, b, latend, noise, network.cudaManager);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(latend, t, condInput);
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, noise);
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, noise);
                    /**
                     * back
                     */
                    network.back(this.lossDiff);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    //					testGaussianDiffusion(i + "_" + it, 200, input, noise);
                    //String it,Tensor noiseInput,Tensor t,Tensor condInput,Tensor input,DiffusionUNetCond network,TinyVQVAE2 vae,SDImageDataLoader trainingData
                    testDiT(i + "", latend, t, condInput, network, vae, labels);
                    //					testSD_DDPM(i + "", latend, t, context, network, vae, trainingData, labels);
                    //					testSD(i + "", 200, latend, t, context, input, network, vae, labels);
                    System.out.println("finish create.");
                    //					testGaussianDiffusion(x_t, t, T, beta_1, beta_T, testParams, trainingData.mean, trainingData.std);
                    network.RUN_MODEL = RunModel.TRAIN;
                    //					this.network.learnRate = this.network.learnRate * 0.1f;
                }
//                if (i > 0 && i % 20 == 0) {
//                    String save_model_path = "/omega/models/anime_sd_" + i + ".model";
//                    ModelUtils.saveModel(network, save_model_path);
//                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
                /**
                 * update learning rate

                 */
                //				this.updateLR(this.lr_step);
            }
            /**
             * 停止训练

             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_DiT_ORG_SRA_iddpm(SDImageDataLoaderEN trainingData, SD_VAE vae, ClipTextModel clip,IDDPM iddpm,DiT_ORG2 teacher,String testPath,String weightPath, float scale_factor) {
        // TODO Auto-generated method stub
        try {

        	DiT_ORG2 network = (DiT_ORG2) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor input = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor xteacher = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];
            
            String[] labels = new String[batchSize];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor t_t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor score = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor condInput = null;
            Tensor latend = null;
            
            Tensor alignLoss = null;
            Tensor xrDelta = null;

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                //				int[][] indexs = trainingData.order();
                this.network.RUN_MODEL = RunModel.TRAIN;
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniform(t);
                    RandomUtils.uniform(t_t);
                    network.tensorOP.sub(t, t_t, t_t);
                    network.tensorOP.clamp(t_t, 0.001f, 0.999f, t_t);
                    
                    trainingData.loadData(indexs[it], input, label, noise, labels);
                    JCudaDriver.cuCtxSynchronize();

                    /**
                     * get latend
                     */
                    latend = vae.encode(input);
                    JCudaDriver.cuCtxSynchronize();
//                    latend.showShape();
                    network.tensorOP.mul(latend, scale_factor, latend);
                    /**
                     * get context embd
                     */
                    condInput = clip.forward(label);
//                    condInput.showShape();
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, t, xt, target);
                    iddpm.q_sample_no_target(latend, noise, t_t, xteacher);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, target);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, target);

                    /**
                     * snyc ema
                     */
                    if(i == 0 && it == 0) {
                    	teacher.copyParams(network);
                    }
                    
                    teacher.forward(xteacher, t_t, condInput, cos, sin);
                    Tensor txr = teacher.getXR();
                    Tensor xr = network.getXR();
                    
                    if(alignLoss == null || !alignLoss.checkShape(xr)) {
                    	alignLoss = Tensor.createGPUTensor(alignLoss, xr.shape(), true);
                    	xrDelta = Tensor.createGPUTensor(xrDelta, xr.shape(), true);
                    }
                    
                    network.smoothL1(xr, txr, alignLoss, 0.05f);
                    network.smoothL1Back(xr, txr, xrDelta, 0.05f);
                    float align_scale = 0.04f;
                    if(i > 149) {
                    	align_scale = (float) (0.4 * Math.pow(0.1, (i - 149) / 1000 + 1));
                    }
                    network.tensorOP.mul(xrDelta, align_scale, xrDelta);
                    network.setXRDelta(xrDelta);
                    
                    System.out.println("alignLoss:" + MatrixUtils.sum(alignLoss.syncHost()) / alignLoss.dataLength * align_scale);
                    
                    /**
                     * back
                     */
                    network.back(this.lossDiff, cos, sin);
                    /**
                     * update
                     */
                    network.update();
                    /**
                     * update ema
                     */
                    teacher.update_ema(network, 0.9999f);
                    
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
                if (i % 10 == 0) {
                    network.RUN_MODEL = RunModel.TEST;
                    System.out.println("start create test images.");
                    labels[0] = "A young girl in cap and shorts with letter 'W' swing in the bule water, surrounded by a dynamic energy.";
                    labels[1] = "a vibrant anime mountain lands";
                    labels[2] = "A woman fly in the sky, wearing a red top with a sheer overlay and blue jeans.";
                    labels[3] = "a 3d close-up of stylized white flowers with intricate details, lush leaves, and foliage, bathed in dramatic chiaroscuro lighting against a dark background, high resolution, sharp focus.";
                    labels[4] = "a majestic tiger face in a lush, natural landscape, with intricate fur details and rich textures, bathed in soft golden hour light, high resolution, photorealistic.";
                    labels[5] = "A lovely corgi was walking on the bottom of the sea. There was a turtle swimming beside him. There were many colorful fish around";
                    trainingData.loadLabel_offset(label, 0, labels[0]);
                    trainingData.loadLabel_offset(label, 1, labels[1]);
                    trainingData.loadLabel_offset(label, 2, labels[2]);
                    trainingData.loadLabel_offset(label, 3, labels[3]);
                    trainingData.loadLabel_offset(label, 4, labels[4]);
                    trainingData.loadLabel_offset(label, 5, labels[5]);
                    condInput = clip.forward(label);
                    testDiT_IDDPM(i + "", latend, noise, t, condInput, cos, sin, score, network, vae, iddpm, labels, testPath, scale_factor);
                    System.out.println("finish create.");
                    network.RUN_MODEL = RunModel.TRAIN;
                }
                if (i > 0 && i % 100 == 0) {
                    String save_model_path = "/omega/models/anime_dit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_JiT_ICPlan(ImageClipDataLoader trainingData,ICPlan icplan,String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	JiT network = (JiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor x = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);

            Tensor condInput = new Tensor(batchSize * trainingData.maxContextLen, 1, 1, trainingData.yDim, true);

            Tensor x_t = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor v_pred = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor dx = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.sample_t(t, 0.8f, 0.8f);
                  
                    GPUOP.getInstance().cudaRandn(noise);

                    trainingData.loadData(indexs[it], x, condInput);
//                    x.showDM("x");
                    network.tensorOP.mul(x, 2, x);
                    network.tensorOP.sub(x, 1, x);
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_z(x, t, noise, x_t);
                    icplan.compute_v(x, t, x_t, target, 5e-2f);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(x_t, t, condInput, cos, sin);
                  
                    icplan.compute_v(output, t, x_t, v_pred, 5e-2f);

                    /**
                     * loss
                     */
                    this.loss = network.loss(v_pred, target);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(v_pred, target);

                    /**
                     * dx_pred = delta / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_dv(lossDiff, t, dx, 5e-2f);
                    
                    /**
                     * back
                     */
                    network.back(dx, cos, sin);

                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                        }
                        String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                        System.out.println(msg);
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/jit_b16_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_JiT_REPA_ICPlan(Dinov2 repa, ImageClip_REAP_DataLoader trainingData,ICPlan icplan,String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	JiT_REPA network = (JiT_REPA) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor x = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);

            Tensor condInput = new Tensor(batchSize * trainingData.maxContextLen, 1, 1, trainingData.yDim, true);

            Tensor img = new Tensor(batchSize, 3, trainingData.img2_h, trainingData.img2_w, true);
            
            Tensor z = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor v = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor v_pred = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor dx = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.sample_t(t, 0.8f, 0.8f);
                  
                    GPUOP.getInstance().cudaRandn(noise);

                    trainingData.loadData(indexs[it], x, img, condInput);
 
//                    x.showDM("x");
                    network.tensorOP.mul(x, 2, x);
                    network.tensorOP.sub(x, 1, x);
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_z(x, t, noise, z);
                    icplan.compute_v(x, t, z, v, 5e-2f);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(z, t, condInput, cos, sin);
                    /**
                     * v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_v(output, t, z, v_pred, 5e-2f);

                    /**
                     * loss
                     */
                    this.loss = network.loss(v_pred, v);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(v_pred, v);
                    
                    /**
                     * dx_pred = delta / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_dv(lossDiff, t, dx, 5e-2f);
                    
                    /**
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(dx, cos, sin);

                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength;
//                    	System.err.println(mse_loss);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                        }

                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/jit_b16_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMJiT_ICPlan(ImageClipDataLoader trainingData,ICPlan icplan,String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	MMJiT network = (MMJiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor x = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);

            Tensor condInput = new Tensor(batchSize * trainingData.maxContextLen, 1, 1, trainingData.yDim, true);

            Tensor x_t = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor v_pred = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            int theta = 10000;

            Tensor[] cs1d = RoPEKernel.create1DRope(network.maxContextLen, network.headDims, 0, theta);
            Tensor cos1d = cs1d[0];
            Tensor sin1d = cs1d[1];

            Tensor[] cs2d = RoPEKernel.create2DRope(network.headNum, network.time, network.headDims, network.grid, theta);
            Tensor cos2d = cs2d[0];
            Tensor sin2d = cs2d[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.sample_t(t, -0.8f, 0.8f);
                  
                    GPUOP.getInstance().cudaRandn(noise);
//                    network.tensorOP.mul(noise, 2.0f, noise);
                    
                	int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, x, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_z(x, t, noise, x_t);
                    icplan.compute_v(x, t, x_t, target, 5e-2f);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(x_t, condInput, cos1d, sin1d, cos2d, sin2d);
                  
                    icplan.compute_v(output, t, x_t, v_pred, 5e-2f);

                    /**
                     * loss
                     */
                    this.loss = network.loss(v_pred, target);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(v_pred, target);

                    /**
                     * dx_pred = delta / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_dv(lossDiff, t, lossDiff, 5e-2f);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos1d, sin1d, cos2d, sin2d);

                    /**
                     * clipGradNorm
                     * update
                     */
                    network.gradNormFast();
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
//                    	jax_warmup_constant_lr(i * trainingData.count_it + it, 5000, 4e-4f);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {

                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                        }
                        String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                        System.out.println(msg);
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/jit_b16_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_MMJiT_ICPlan(Dinov2 repa, ImageClipDataLoader trainingData, SDImageLoader dataLoader, ICPlan icplan, String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	MMJiT_REPA network = (MMJiT_REPA) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor x = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);
            
            Tensor condInput = new Tensor(batchSize * trainingData.maxContextLen, 1, 1, trainingData.yDim, true);
            
            Tensor x_t = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor v_pred = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            int theta = 10000;

            Tensor[] cs1d = RoPEKernel.create1DRope(network.maxContextLen, network.headDims, 0, theta);
            Tensor cos1d = cs1d[0];
            Tensor sin1d = cs1d[1];

            Tensor[] cs2d = RoPEKernel.create2DRope(network.headNum, network.time, network.headDims, network.grid, theta);
            Tensor cos2d = cs2d[0];
            Tensor sin2d = cs2d[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.sample_t(t, -0.8f, 0.8f);
                  
                    GPUOP.getInstance().cudaRandn(noise);
//                    network.tensorOP.mul(noise, 2.0f, noise);
                    
                	int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, x, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_z(x, t, noise, x_t);
                    icplan.compute_v(x, t, x_t, target, 5e-2f);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(x_t, condInput, cos1d, sin1d, cos2d, sin2d);
                  
                    icplan.compute_v(output, t, x_t, v_pred, 5e-2f);

                    /**
                     * loss
                     */
                    this.loss = network.loss(v_pred, target);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(v_pred, target);

                    /**
                     * dx_pred = delta / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_dv(lossDiff, t, lossDiff, 5e-2f);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos1d, sin1d, cos2d, sin2d);

                    /**
                     * update
                     */
//                    network.gradNormFast();
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
//                    	jax_warmup_constant_lr(i * trainingData.count_it + it, 5000, 4e-4f);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                        }
                        String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                        System.out.println(msg);
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/mmjit_b16_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    /**
     * RG-B training with x-prediction, DINO REPA and an EMA stop-gradient
     * representation-guidance target. The EMA target is enabled after warmup
     * and only for samples with t > rgThreshold.
     */


    public void train_Flux_Sprint_ICPlan_V_T5(T5Encoder t5, Dinov2 repa, SDImageLoader dataLoader, LatendDataset trainingData, ICPlan icplan, String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaDiT_T5 network = (OmegaDiT_T5) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);
            
        	Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
         	Tensor mask = new Tensor(batchSize, 1, 1, network.maxContextLen, true);
         	Tensor attnMask = new Tensor(batchSize, 1, 1, network.maxContextLen, true);
            
            Tensor x_t = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor u_t = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            int theta = 10000;

            Tensor[] cs1d = RoPEKernel.create1DRope(network.maxContextLen, network.headDims, 0, theta);
            Tensor cos1d = cs1d[0];
            Tensor sin1d = cs1d[1];
            
            Tensor[] cs2d = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos2d = cs2d[0];
            Tensor sin2d = cs2d[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t_new(t, -0.8f, 0.8f);
                  
                    GPUOP.getInstance().cudaRandn(noise);
//                    network.tensorOP.mul(noise, 2.0f, noise);
                    
                	int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, it);
                    dataLoader.loadData(indexs[it], next, img, label, mask, attnMask, it);
                    JCudaDriver.cuCtxSynchronize();
                    
                    Tensor t5Label = t5.forward(label, mask);
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, x_t);
                    icplan.compute_ut(t, noise, latend, u_t);
                    
                    /**
                     * forward
                     */
                    Tensor output = network.forward(x_t, t, t5Label, attnMask, cos1d, sin1d, cos2d, sin2d);
                  
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, u_t);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, u_t);
                    
                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(u_t, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);

                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos1d, sin1d, cos2d, sin2d);

                    /**
                     * update
                     */
//                    network.clipGradNormFast(1.0f);
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if((it + 1) % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + (it + 1) + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
//                        String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                        System.out.println(msg);
                        
                        if ((it + 1) % 10000 == 0) {
                            String save_model_path = weightPath + "/flux_sprint_b1_t5_" + i + "_" + it + ".model";
                            ModelUtils.saveModel(network, save_model_path);
                        }
                        
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_t5_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_Flux_Sprint_ICPlan_V_T5_REPA2(T5Encoder t5, Dinov2 repa, SDImageLoader dataLoader, LatendDataset trainingData, ICPlan icplan, String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaDiT_T5_VAE_REPA network = (OmegaDiT_T5_VAE_REPA) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);
            
        	Tensor label = new Tensor(batchSize * network.maxContextLen, 1, 1, 1, true);
         	Tensor mask = new Tensor(batchSize, 1, 1, network.maxContextLen, true);
         	Tensor attnMask = new Tensor(batchSize, 1, 1, network.maxContextLen, true);
            
            Tensor x_t = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor u_t = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            int theta = 10000;

            Tensor[] cs1d = RoPEKernel.create1DRope(network.maxContextLen, network.headDims, 0, theta);
            Tensor cos1d = cs1d[0];
            Tensor sin1d = cs1d[1];
            
            Tensor[] cs2d = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos2d = cs2d[0];
            Tensor sin2d = cs2d[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float vae_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t_new(t, -0.8f, 0.8f);
                  
                    GPUOP.getInstance().cudaRandn(noise);
//                    network.tensorOP.mul(noise, 2.0f, noise);
                    
                	int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, it);
                    dataLoader.loadData(indexs[it], next, img, label, mask, attnMask, it);
                    JCudaDriver.cuCtxSynchronize();
                    
                    Tensor t5Label = t5.forward(label, mask);
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, x_t);
                    icplan.compute_ut(t, noise, latend, u_t);
                    
                    /**
                     * forward
                     */
                    Tensor output = network.forward(x_t, t, t5Label, attnMask, cos1d, sin1d, cos2d, sin2d);
                  
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, u_t);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, u_t);
                    
                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(u_t, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);

                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * vae repa
                     */
                    Tensor vaeLoss = network.vaeRepaLoss(latend, 0.05f);
                    network.vaeRepaLossDiff(latend, 0.05f, 0.1f);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos1d, sin1d, cos2d, sin2d);

                    /**
                     * update
                     */
                    //network.clipGradNormFast(1.0f);
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float vae_loss_mean = MatrixOperation.sum(vaeLoss.syncHost()) / vaeLoss.dataLength;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        vae_loss_100 += vae_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if((it + 1) % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	vae_loss_100 = vae_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + (it + 1) + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " vae_loss:" + vae_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            vae_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
//                        String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                        System.out.println(msg);
                        
                        if ((it + 1) % 10000 == 0) {
                            String save_model_path = weightPath + "/flux_sprint_b1_t5_" + i + "_" + (it + 1) + ".model";
                            ModelUtils.saveModel(network, save_model_path);
                        }
                        
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_t5_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_JiT_Sprint(Dinov2 repa, ImageClipDataLoader trainingData, SDImageLoader dataLoader, ICPlan icplan, String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	JiT_Sprint network = (JiT_Sprint) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor x = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);
            
            Tensor condInput = new Tensor(batchSize * trainingData.maxContextLen, 1, 1, trainingData.yDim, true);
            
            Tensor x_t = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor v_pred = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            int theta = 10000;

            Tensor[] cs1d = RoPEKernel.create1DRope(network.maxContextLen, network.headDims, 0, theta);
            Tensor cos1d = cs1d[0];
            Tensor sin1d = cs1d[1];

            Tensor[] cs2d = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos2d = cs2d[0];
            Tensor sin2d = cs2d[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.sample_t(t, -0.8f, 0.8f);
                  
                    GPUOP.getInstance().cudaRandn(noise);
//                    network.tensorOP.mul(noise, 2.0f, noise);
                    
                	int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, x, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_z(x, t, noise, x_t);
                    icplan.compute_v(x, t, x_t, target, 5e-2f);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(x_t, condInput, cos1d, sin1d, cos2d, sin2d);
                  
                    icplan.compute_v(output, t, x_t, v_pred, 5e-2f);

                    /**
                     * loss
                     */
                    this.loss = network.loss(v_pred, target);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(v_pred, target);
                    
                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(target, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(v_pred, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(v_pred, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * dx_pred = delta / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_dv(lossDiff, t, lossDiff, 5e-2f);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos1d, sin1d, cos2d, sin2d);

                    /**
                     * update
                     */
                    network.clipGradNormFast(1.0f);
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
//                    	jax_warmup_constant_lr(i * trainingData.count_it + it, 5000, 4e-4f);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
//                        String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                        System.out.println(msg);
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/jit_b16_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_JiT_Sprint2(Dinov2 repa, ImageClipDataLoader trainingData, SDImageLoader dataLoader, ICPlan icplan, String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	JiT_Sprint2 network = (JiT_Sprint2) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor x = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);
            
            Tensor condInput = new Tensor(batchSize * trainingData.maxContextLen, 1, 1, trainingData.yDim, true);
            
            Tensor x_t = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor v_pred = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.sample_t(t, -0.8f, 0.8f);
                  
                    GPUOP.getInstance().cudaRandn(noise);
//                    network.tensorOP.mul(noise, 2.0f, noise);
                    
                	int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, x, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_z(x, t, noise, x_t);
                    icplan.compute_v(x, t, x_t, target, 5e-2f);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(x_t, t, condInput, cos, sin);
                  
                    icplan.compute_v(output, t, x_t, v_pred, 5e-2f);

                    /**
                     * loss
                     */
                    this.loss = network.loss(v_pred, target);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(v_pred, target);
                    
                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(target, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(v_pred, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(v_pred, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * dx_pred = delta / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_dv(lossDiff, t, lossDiff, 5e-2f);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);

                    /**
                     * update
                     */
                    network.clipGradNormFast(1.0f);
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
//                    	jax_warmup_constant_lr(i * trainingData.count_it + it, 5000, 4e-4f);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
//                        String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
//                        System.out.println(msg);
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/jit_b16_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_opensora_dit_iddpm_kl(LatendDataset trainingData,IDDPM iddpm,String weightPath) {
        // TODO Auto-generated method stub
        try {
        	OpenSoraDIT network = (OpenSoraDIT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize , 1, 1, trainingData.clipEmbd, true);
            
            Tensor xt = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
         
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            int T = 1000;

            Tensor mean = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor var = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            
            Tensor delta = new Tensor(batchSize, trainingData.channel * 2, trainingData.height, trainingData.width, true);

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                trainingData.loadData(indexs[0], latend, condInput, 0);
                
                float train_loss = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    RandomUtils.uniformInt(T, t);
                    
                    RandomUtils.gaussianRandom(noise, 0, 1);
                    
                    trainingData.loadData(indexs[it], latend, condInput, it);
                    JCudaDriver.cuCtxSynchronize();
//                    network.tensorOP.mul(latend, scale_factor, latend);
                   
                    /**
                     * latend add noise
                     */
                    iddpm.q_sample(latend, noise, xt, t);
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput);
                    
                    network.tensorOP.getByChannel(output, mean, 0, 4);
                    network.tensorOP.getByChannel(output, var, 4, 4);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(mean, noise);
                    
                    Tensor vb = iddpm.vb_terms_bpd(mean, var, t, latend, xt);
                    
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(mean, noise);
                    
                    Tensor dvar = iddpm.vb_terms_bpd_back(latend, t);
//                    network.tensorOP.mul(dvar, 0.0001f, dvar);
                    network.tensorOP.cat(this.lossDiff, dvar, delta);
                    
                    /**
                     * back
                     */
                    network.back(delta);
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float vb_loss = MatrixOperation.sum(vb.syncHost()) / this.batchSize;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	System.out.println("vb_loss:"+vb_loss);
                    	System.out.println("mse_loss:"+mse_loss);
                        this.currentError = mse_loss + vb_loss;
//                        t.showDM("t:");
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    train_loss += this.currentError;
                    String msg = "training[" + this.trainIndex + "]{" + it + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                    System.out.println(msg);
                    this.batchIndex++;
                    /**
                     * update learning rate
                     */
                    this.updateLR(this.lr_step);
                    updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it, 1e-6f);
                }
               
                if (i > 0 && i % 5 == 0) {
                    String save_model_path = weightPath + "opensora_dit_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    /**
     * MiniSora flow-matching training on pre-encoded LTX latents. T5 token
     * encoding and the frozen T5 encoder forward are executed for every
     * batch. The latent tensor keeps the framework's flattened [B,C*T,H,W]
     * representation while normalization broadcasts over the original LTX
     * channel dimension.
     */
    public void train_mini_sora_flow(T5Encoder t5,
            MiniSoraDataset trainingData, MiniSoraFlow flow, ICPlan icplan,
            String weightPath, Tensor mean, Tensor std,
            float latentScalingFactor, float timestepShift,
            float captionDropProbability, int weightCount) {
        try {
            MiniSora network = (MiniSora) this.network;

            int latentChannels = network.config.inChannels
                    * network.config.maxFrames;
            if (trainingData.channel != latentChannels
                    || trainingData.height != network.config.latentHeight
                    || trainingData.width != network.config.latentWidth) {
                throw new IllegalArgumentException(
                        "MiniSora latent dataset shape must be ["
                        + latentChannels + ","
                        + network.config.latentHeight + ","
                        + network.config.latentWidth + "].");
            }
            if (trainingData.maxContext != network.config.textTokens) {
                throw new IllegalArgumentException(
                        "MiniSora text token count must be "
                        + network.config.textTokens + ".");
            }
            if (mean.dataLength != network.config.inChannels
                    || std.dataLength != network.config.inChannels) {
                throw new IllegalArgumentException(
                        "MiniSora latent mean/std must contain "
                        + network.config.inChannels + " values.");
            }
            if (timestepShift <= 0.0f) {
                throw new IllegalArgumentException(
                        "MiniSora timestep shift must be positive.");
            }
            if (!Float.isFinite(latentScalingFactor)
                    || latentScalingFactor <= 0.0f) {
                throw new IllegalArgumentException(
                        "LTX VAE scaling factor must be positive.");
            }
            if (captionDropProbability < 0.0f
                    || captionDropProbability > 1.0f) {
                throw new IllegalArgumentException(
                        "MiniSora caption drop probability must be in [0,1].");
            }

            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr
                        * Math.pow(batchIndex * 1.0f / burnIn, power));
            }

            int thw = network.config.maxFrames
                    * network.config.latentHeight
                    * network.config.latentWidth;
            Tensor latent = new Tensor(batchSize, latentChannels,
                    network.config.latentHeight,
                    network.config.latentWidth, true);
            Tensor label = new Tensor(
                    batchSize * trainingData.maxContext, 1, 1, 1, true);
            Tensor t5Mask = new Tensor(
                    batchSize, 1, 1, trainingData.maxContext, true);
            Tensor attentionMask = new Tensor(
                    batchSize, 1, 1, trainingData.maxContext, true);
            Tensor trainingMask = new Tensor(
                    batchSize, 1, 1, trainingData.maxContext, true);
            Tensor captionDropMask = new Tensor(
                    batchSize, 1, 1, 1, true);
            ContextMaskKernel contextMaskKernel = new ContextMaskKernel(
                    network.cudaManager);
            Tensor time = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, latentChannels,
                    network.config.latentHeight,
                    network.config.latentWidth, true);
            Tensor noisyLatent = new Tensor(batchSize, latentChannels,
                    network.config.latentHeight,
                    network.config.latentWidth, true);
            Tensor velocityTarget = new Tensor(batchSize, latentChannels,
                    network.config.latentHeight,
                    network.config.latentWidth, true);

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;

                float trainLoss = 0.0f;
                float loss100 = 0.0f;
                int completedSteps = 0;
                int lossWindowSteps = 0;

                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }

                    RandomUtils.gaussianRandomLogitNormalNew(
                            time, 0.0f, 1.0f);
                    for (int b = 0; b < time.dataLength; b++) {
                        time.data[b] = MiniSoraFlow.shiftTime(
                                time.data[b], timestepShift);
                    }
                    time.hostToDevice();
                    GPUOP.getInstance().cudaRandn(noise);

                    int[] next = indexs[0];
                    if (it < indexs.length - 1) {
                        next = indexs[it + 1];
                    }
                    trainingData.loadData(indexs[it], next, latent, label,
                            t5Mask, attentionMask, it);
                    JCudaDriver.cuCtxSynchronize();

                    Tensor context = t5.forward(label, t5Mask);

                    GPUOP.getInstance().cudaRandom(captionDropMask);
                    contextMaskKernel.fuseAttnMask(attentionMask,
                            captionDropMask,
                            trainingMask, trainingData.maxContext,
                            captionDropProbability);

                    icplan.latend_norm(latent, mean, std, thw);
                    if (latentScalingFactor != 1.0f) {
                        network.tensorOP.mul(latent, latentScalingFactor,
                                latent);
                    }
                    flow.prepare(latent, noise, time, noisyLatent,
                            velocityTarget);

                    Tensor output = network.forward(noisyLatent, time,
                            context, trainingMask);
                    this.loss = network.loss(output, velocityTarget);
                    this.lossDiff = network.lossDiff(output,
                            velocityTarget);

                    network.back(this.lossDiff);
//                    network.clipGradNormFast(1.0f);
                    network.update();
                    JCudaDriver.cuCtxSynchronize();

                    if (learnRateUpdate != LearnRateUpdate.CONSTANT) {
                        updateLRDynamic(i * trainingData.count_it + it,
                                this.trainTime * trainingData.count_it);
                    }

                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(
                                this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(
                                this.loss.data) / this.batchSize;
                    }
                    trainLoss += this.currentError;
                    loss100 += this.currentError;
                    completedSteps++;
                    lossWindowSteps++;

                    if ((it + 1) % 100 == 0) {
                        String msg = "training[" + this.trainIndex + "]{"
                                + (it + 1) + "/" + indexs.length
                                + "} (lr:" + this.network.learnRate
                                + ") train_loss:"
                                + (loss100 / lossWindowSteps)
                                + " [costTime:"
                                + (System.nanoTime() - start) / 1e6
                                + "ms.]";
                        System.out.println(msg);
                        loss100 = 0.0f;
                        lossWindowSteps = 0;
                    }
                    this.batchIndex++;
                }

                if (weightCount > 0 && (i + 1) % weightCount == 0) {
                    String saveModelPath = weightPath + (i + 1)
                            + ".model";
                    ModelUtils.saveModel(network, saveModelPath);
                }
                float epochLoss = completedSteps > 0
                        ? trainLoss / completedSteps : 0.0f;
                System.out.println("training[" + this.trainIndex
                        + "] train loss:{" + epochLoss + "} ");
            }
            System.out.println("training finish. [" + this.trainIndex
                    + "] finalError:" + this.currentError);
        } catch (Exception e) {
            throw new IllegalStateException("MiniSora training failed.", e);
        }
    }

    public void train_mini_sora_flow(T5Encoder t5,
            MiniSoraDataset trainingData, MiniSoraFlow flow, ICPlan icplan,
            String weightPath, Tensor mean, Tensor std,
            float latentScalingFactor, float timestepShift,
            float captionDropProbability, int weightCount, int completedEpochs) {
        try {
            MiniSora network = (MiniSora) this.network;
            if (completedEpochs < 0 || completedEpochs >= this.trainTime) {
                throw new IllegalArgumentException("Invalid completed MiniSora epochs.");
            }

            int latentChannels = network.config.inChannels
                    * network.config.maxFrames;
            if (trainingData.channel != latentChannels
                    || trainingData.height != network.config.latentHeight
                    || trainingData.width != network.config.latentWidth) {
                throw new IllegalArgumentException(
                        "MiniSora latent dataset shape must be ["
                        + latentChannels + ","
                        + network.config.latentHeight + ","
                        + network.config.latentWidth + "].");
            }
            if (trainingData.maxContext != network.config.textTokens) {
                throw new IllegalArgumentException(
                        "MiniSora text token count must be "
                        + network.config.textTokens + ".");
            }
            if (mean.dataLength != network.config.inChannels
                    || std.dataLength != network.config.inChannels) {
                throw new IllegalArgumentException(
                        "MiniSora latent mean/std must contain "
                        + network.config.inChannels + " values.");
            }
            if (timestepShift <= 0.0f) {
                throw new IllegalArgumentException(
                        "MiniSora timestep shift must be positive.");
            }
            if (!Float.isFinite(latentScalingFactor)
                    || latentScalingFactor <= 0.0f) {
                throw new IllegalArgumentException(
                        "LTX VAE scaling factor must be positive.");
            }
            if (captionDropProbability < 0.0f
                    || captionDropProbability > 1.0f) {
                throw new IllegalArgumentException(
                        "MiniSora caption drop probability must be in [0,1].");
            }

            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr
                        * Math.pow(batchIndex * 1.0f / burnIn, power));
            }

            int thw = network.config.maxFrames
                    * network.config.latentHeight
                    * network.config.latentWidth;
            Tensor latent = new Tensor(batchSize, latentChannels,
                    network.config.latentHeight,
                    network.config.latentWidth, true);
            Tensor label = new Tensor(
                    batchSize * trainingData.maxContext, 1, 1, 1, true);
            Tensor t5Mask = new Tensor(
                    batchSize, 1, 1, trainingData.maxContext, true);
            Tensor attentionMask = new Tensor(
                    batchSize, 1, 1, trainingData.maxContext, true);
            Tensor trainingMask = new Tensor(
                    batchSize, 1, 1, trainingData.maxContext, true);
            Tensor captionDropMask = new Tensor(
                    batchSize, 1, 1, 1, true);
            ContextMaskKernel contextMaskKernel = new ContextMaskKernel(
                    network.cudaManager);
            Tensor time = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, latentChannels,
                    network.config.latentHeight,
                    network.config.latentWidth, true);
            Tensor noisyLatent = new Tensor(batchSize, latentChannels,
                    network.config.latentHeight,
                    network.config.latentWidth, true);
            Tensor velocityTarget = new Tensor(batchSize, latentChannels,
                    network.config.latentHeight,
                    network.config.latentWidth, true);

            this.trainIndex = completedEpochs;
            if (completedEpochs > 0 && learnRateUpdate != LearnRateUpdate.CONSTANT) {
                updateLRDynamic(completedEpochs * trainingData.count_it,
                        this.trainTime * trainingData.count_it);
            }
            for (int i = completedEpochs; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;

                float trainLoss = 0.0f;
                float loss100 = 0.0f;
                int completedSteps = 0;
                int lossWindowSteps = 0;

                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }

                    RandomUtils.gaussianRandomLogitNormalNew(
                            time, 0.0f, 1.0f);
                    for (int b = 0; b < time.dataLength; b++) {
                        time.data[b] = MiniSoraFlow.shiftTime(
                                time.data[b], timestepShift);
                    }
                    time.hostToDevice();
                    GPUOP.getInstance().cudaRandn(noise);

                    int[] next = indexs[0];
                    if (it < indexs.length - 1) {
                        next = indexs[it + 1];
                    }
                    trainingData.loadData(indexs[it], next, latent, label,
                            t5Mask, attentionMask, it);
                    JCudaDriver.cuCtxSynchronize();

                    Tensor context = t5.forward(label, t5Mask);

                    GPUOP.getInstance().cudaRandom(captionDropMask);
                    contextMaskKernel.fuseAttnMask(attentionMask,
                            captionDropMask,
                            trainingMask, trainingData.maxContext,
                            captionDropProbability);

                    icplan.latend_norm(latent, mean, std, thw);
                    if (latentScalingFactor != 1.0f) {
                        network.tensorOP.mul(latent, latentScalingFactor,
                                latent);
                    }
                    flow.prepare(latent, noise, time, noisyLatent,
                            velocityTarget);

                    Tensor output = network.forward(noisyLatent, time,
                            context, trainingMask);
                    this.loss = network.loss(output, velocityTarget);
                    this.lossDiff = network.lossDiff(output,
                            velocityTarget);

                    network.back(this.lossDiff);
//                    network.clipGradNormFast(1.0f);
                    network.update();
                    JCudaDriver.cuCtxSynchronize();

                    if (learnRateUpdate != LearnRateUpdate.CONSTANT) {
                        updateLRDynamic(i * trainingData.count_it + it,
                                this.trainTime * trainingData.count_it);
                    }

                    if (this.loss.isHasGPU()) {
                        this.currentError = MatrixOperation.sum(
                                this.loss.syncHost()) / this.batchSize;
                    } else {
                        this.currentError = MatrixOperation.sum(
                                this.loss.data) / this.batchSize;
                    }
                    trainLoss += this.currentError;
                    loss100 += this.currentError;
                    completedSteps++;
                    lossWindowSteps++;

                    if ((it + 1) % 100 == 0) {
                        String msg = "training[" + this.trainIndex + "]{"
                                + (it + 1) + "/" + indexs.length
                                + "} (lr:" + this.network.learnRate
                                + ") train_loss:"
                                + (loss100 / lossWindowSteps)
                                + " [costTime:"
                                + (System.nanoTime() - start) / 1e6
                                + "ms.]";
                        System.out.println(msg);
                        loss100 = 0.0f;
                        lossWindowSteps = 0;
                    }
                    this.batchIndex++;
                }

                if (weightCount > 0 && (i + 1) % weightCount == 0) {
                    String saveModelPath = weightPath + (i + 1)
                            + ".model";
                    ModelUtils.saveModel(network, saveModelPath);
                }
                float epochLoss = completedSteps > 0
                        ? trainLoss / completedSteps : 0.0f;
                System.out.println("training[" + this.trainIndex
                        + "] train loss:{" + epochLoss + "} ");
            }
            System.out.println("training finish. [" + this.trainIndex
                    + "] finalError:" + this.currentError);
        } catch (Exception e) {
            throw new IllegalStateException("MiniSora training failed.", e);
        }
    }
    
    public void train_video_dit_ICPlan(LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaVideo network = (OmegaVideo) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            
            int thw = network.num_frames * network.height * network.width;
            
            Tensor latend = new Tensor(batchSize, network.inChannel * network.num_frames, network.height, network.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor xt = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);
            Tensor ut = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);
            Tensor cfm_ut = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);

            Tensor[][] cs = RoPE3DKernel.init3DRoPE(network.num_frames, network.height, network.width, network.hiddenSize, network.headNum, 1.0f, 1.4375f, 2.5f);
            Tensor[] cos = cs[0];
            Tensor[] sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, latend.channel, network.height, network.width, true);

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
//                    latend.showDM();
                    icplan.latend_norm(latend, mean, std, thw);    
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = icplan.cfm_loss(network.cudaManager, output, cfm_ut);
                    Tensor cfm_delta = icplan.cfm_loss_back(network.cudaManager, output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);

                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    	
                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_video_dit_ICPlan2(LatendDataset trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaVideo2 network = (OmegaVideo2) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            
            int thw = network.num_frames * network.height * network.width;
            
            Tensor latend = new Tensor(batchSize, network.inChannel * network.num_frames, network.height, network.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor xt = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);
            Tensor ut = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);
            Tensor cfm_ut = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);

            Tensor[][] cs = RoPE3DKernel.init3DRoPE(network.num_frames, network.height, network.width, network.hiddenSize, network.headNum, 1.0f, 1.4375f, 2.5f);
            Tensor[] cos = cs[0];
            Tensor[] sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, latend.channel, network.height, network.width, true);

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
//                    icplan.t(t);
                    icplan.sample_t(t, -0.8f, 0.8f);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
//                    latend.showDM();
                    icplan.latend_norm(latend, mean, std, thw);    
                   
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = icplan.cfm_loss(network.cudaManager, output, cfm_ut);
                    Tensor cfm_delta = icplan.cfm_loss_back(network.cudaManager, output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);

                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    	
                    /**
                     * update
                     */
                    network.clipGradNormFast(1.0f);
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 10 == 0) {
                        	loss_100 = loss_100 / 10;
                        	cfm_loss_100 = cfm_loss_100 / 10;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " cfm_loss:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_video_dit_ICPlan(LatendDatasetI2V trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaVideoI2V network = (OmegaVideoI2V) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            
            int thw = network.num_frames * network.height * network.width;
            
            Tensor latend = new Tensor(batchSize, network.inChannel * network.num_frames, network.height, network.width, true);
            Tensor img_latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor xt = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);
            Tensor ut = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);
            Tensor cfm_ut = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);

            Tensor[][] cs = RoPE3DKernel.init3DRoPE(network.num_frames, network.height, network.width, network.hiddenSize, network.headNum, 1.0f, 1.4375f, 2.5f);
            Tensor[] cos = cs[0];
            Tensor[] sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, latend.channel, network.height, network.width, true);

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, img_latend, condInput, it);
//                    latend.showDM();
                    icplan.latend_norm(latend, mean, std, thw);    
                    icplan.latend_norm(img_latend, mean, std, network.height * network.width);    
  
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    //set img
                    network.tensorOP.getByChannel_back(xt, img_latend, new int[] {batchSize * network.inChannel, network.num_frames, network.height, network.width}, 0, 1);
                    
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, cos, sin);

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = icplan.cfm_loss(network.cudaManager, output, cfm_ut);
                    Tensor cfm_delta = icplan.cfm_loss_back(network.cudaManager, output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);

                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    	
                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void train_video_dit_ICPlan2(LatendDatasetI2V trainingData,ICPlan icplan,String weightPath, Tensor mean, Tensor std, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaVideoI2V2 network = (OmegaVideoI2V2) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            
            int thw = network.num_frames * network.height * network.width;
            
            Tensor latend = new Tensor(batchSize, network.inChannel * network.num_frames, network.height, network.width, true);
            Tensor img_latend = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor img_full_latend = new Tensor(batchSize, network.inChannel * network.num_frames, network.height, network.width, true);
            
            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);

            Tensor xt = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);
            Tensor ut = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);
            Tensor cfm_ut = new Tensor(batchSize, latend.channel, latend.height, latend.width, true);

            Tensor[][] cs = RoPE3DKernel.init3DRoPE(network.num_frames, network.height, network.width, network.hiddenSize, network.headNum, 1.0f, 1.4375f, 2.5f);
            Tensor[] cos = cs[0];
            Tensor[] sin = cs[1];
            
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, latend.channel, network.height, network.width, true);

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, img_latend, condInput, it);
//                    latend.showDM();
                    icplan.latend_norm(latend, mean, std, thw);    
                    icplan.latend_norm(img_latend, mean, std, network.height * network.width);    
  
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);
                    
                    /**
                     * expand img_latend => img_full_latend
                     */
                    network.tensorOP.expand_as(img_latend, img_full_latend, batchSize * network.inChannel, network.num_frames, 1, network.height * network.width, 1);
                    
                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, img_full_latend, t, cos, sin);

                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);

                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = icplan.cfm_loss(network.cudaManager, output, cfm_ut);
                    Tensor cfm_delta = icplan.cfm_loss_back(network.cudaManager, output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);

                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    	
                    /**
                     * update
                     */
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    
    public void train_Flux_Sprint_ICPlan_V(Dinov2 repa, SDImageLoader dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaDiT network = (OmegaDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);

            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t, 0.8f, 0.8f);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);
                    
                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    	
                    /**
                     * update
                     */
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
//                    	System.err.println("mse_loss:"+mse_loss+",z_loss_mean:"+z_loss_mean+",cfm_loss_mean:"+cfm_loss_mean);
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if((it + 1) % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + (it + 1) + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    if ((it + 1) % 10000 == 0) {
                        String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                        ModelUtils.saveModel(network, save_model_path);
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void train_Flux_Sprint_ICPlan_V_DINO_FORCING(Dinov2 repa, SDImageLoader dataLoader,
            LatendDataset trainingData, ICPlan icplan, String weightPath, int weightCount) {
        try {
            OmegaDiT_DINO_FORCING network = (OmegaDiT_DINO_FORCING) this.network;

            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn, power));
            }

            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            Tensor condInput = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, trainingData.clipEmbd, true);
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);
            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfmUt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            int dinoTokens = network.time;
            Tensor zeroDinoCondition = new Tensor(batchSize * dinoTokens, 1, 1, 768, true);
            Tensor mixedDinoCondition = new Tensor(batchSize * dinoTokens, 1, 1, 768, true);
            Tensor teacherConditionMask = new Tensor(batchSize, 1, 1, 1, true);
            zeroDinoCondition.clearGPU();

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;

                float trainLoss = 0.0f;
                float loss100 = 0.0f;
                float dinoLoss100 = 0.0f;
                float cfmLoss100 = 0.0f;

                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }

                    icplan.t_new(t, -0.8f, 0.8f);
//                    icplan.t_new(t, 0.0f, 1.0f);
                    GPUOP.getInstance().cudaRandn(noise);

                    int[] next = indexs[0];
                    if (it < indexs.length - 1) {
                        next = indexs[it + 1];
                    }
                    trainingData.loadData(indexs[it], next, latend, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);

                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    // The frozen teacher is evaluated once and reused as both the alignment target
                    // and the occasional ground-truth self-condition.
                    Tensor dinoTarget = repa.forward_features(img);

                    // Pass 1: zero-conditioned representation look-ahead. No backward call is made,
                    // and its output is copied before Pass 2 overwrites the module buffers.
                    Tensor predictedDinoCondition = network.forwardDinoForcingLookahead(xt, t, condInput, zeroDinoCondition, cos, sin);

                    // Official DINO Forcing replaces the prediction independently for 5% of
                    // samples. The independent 10% zeroing is applied inside DF.
                    GPUOP.getInstance().cudaRandom(teacherConditionMask);
                    network.dfMain.mixTeacherCondition(predictedDinoCondition, dinoTarget,
                            teacherConditionMask, mixedDinoCondition, 0.05f);

                    // Pass 2: the only pass that participates in backpropagation.
                    Tensor output = network.forwardDinoForcing(xt, t, condInput,
                            mixedDinoCondition, cos, sin);

                    this.loss = network.loss(output, ut);
                    this.lossDiff = network.lossDiff(output, ut);

                    network.tensorOP.roll(ut, cfmUt, 1, 0);
                    Tensor cfmLoss = repa.cfm_loss(output, cfmUt);
                    Tensor cfmDelta = repa.cfm_loss_back(output, cfmUt);
                    network.tensorOP.mul(cfmDelta, -0.05f, cfmDelta);
                    network.tensorOP.add(lossDiff, cfmDelta, lossDiff);

                    Tensor dinoLoss = repa.projection_z_loss(network.dfMain.getZ(), dinoTarget);
                    Tensor dinoDiff = repa.projection_loss_back(network.dfMain.getZ());
                    network.tensorOP.mul(dinoDiff, 0.5f, dinoDiff);
                    network.dfMain.setZGrad(dinoDiff);

                    network.back(lossDiff, cos, sin);
                    network.update();
                    JCudaDriver.cuCtxSynchronize();

                    if (learnRateUpdate != LearnRateUpdate.CONSTANT) {
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }

                    float mseLoss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    float dinoLossMean = MatrixOperation.sum(dinoLoss.syncHost()) / dinoLoss.dataLength * 0.5f;
                    float cfmLossMean = MatrixOperation.sum(cfmLoss.syncHost()) / this.batchSize * -0.05f;
                    this.currentError = mseLoss;
                    trainLoss += mseLoss;
                    loss100 += mseLoss;
                    dinoLoss100 += dinoLossMean;
                    cfmLoss100 += cfmLossMean;

                    if ((it + 1) % 100 == 0) {
                        String msg = "training[" + this.trainIndex + "]{" + (it + 1) + "/" + indexs.length
                                + "} (lr:" + this.network.learnRate + ") train_loss:" + loss100 / 100
                                + " dino_forcing_loss:" + dinoLoss100 / 100
                                + " cfm_loss:" + cfmLoss100 / 100
                                + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                        System.out.println(msg);
                        loss100 = 0.0f;
                        dinoLoss100 = 0.0f;
                        cfmLoss100 = 0.0f;
                    }

                    if ((it + 1) % 10000 == 0) {
                        ModelUtils.saveModel(network, weightPath + "/flux_sprint_b1_dino_forcing_" + i + "_" + (it + 1) + ".model");
                    }
                    this.batchIndex++;
                }

                if (i % weightCount == 0) {
                    ModelUtils.saveModel(network, weightPath + "/flux_sprint_b1_dino_forcing_" + i + ".model");
                }
                System.out.println("training[" + this.trainIndex + "] train loss:{" + trainLoss / indexs.length + "} ");
            }
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    public void train_Flux_Sprint_ICPlan_V(ClipTextModel clip, Dinov2 repa, SDImageLoader dataLoader,LatendDataset trainingData,ICPlan icplan,String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	OmegaDiT network = (OmegaDiT) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor latend = new Tensor(batchSize, trainingData.channel, trainingData.height, trainingData.width, true);
            
            Tensor label = new Tensor(batchSize * trainingData.clipMaxTime, 1, 1, 1, true);
            
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);

            Tensor xt = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor[] cs = RoPEKernel.getCosAndSin2D(network.time, network.hiddenSize, network.headNum);
            Tensor cos = cs[0];
            Tensor sin = cs[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            Tensor tmp_loss = new Tensor(1, 1, 1, 1, true);
            Tensor total_loss = new Tensor(1, 1, 1, 1, true);
            Tensor total_z_loss = new Tensor(1, 1, 1, 1, true);
            Tensor total_cfm_loss = new Tensor(1, 1, 1, 1, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = dataLoader.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
//                float train_loss = 0.0f;
  
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.t(t, 0.8f, 0.8f);
                    
                    GPUOP.getInstance().cudaRandn(noise);
                    
                    int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, latend, it);
                    dataLoader.loadData(indexs[it], next, img, label, it);
                    
                    /**
                     * clip forward
                     */
               	 	Tensor condInput = clip.get_full_clip_prompt_embeds(label);
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_xt(t, noise, latend, xt);
                    icplan.compute_ut(t, noise, latend, ut);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(xt, t, condInput, cos, sin);
                    
                    /**
                     * loss
                     */
                    this.loss = network.loss(output, ut);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(output, ut);
                    
                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(ut, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(output, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(output, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos, sin);
                    	
                    /**
                     * update
                     */
                    //network.clipGradNormFast(1.0f);
                    network.update();
                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
                    }
                    
                    /**
                     * current time error
                     */
                    // mse loss
                    network.tensorOP.sum(this.loss, tmp_loss);
                    network.tensorOP.div(tmp_loss, this.batchSize, tmp_loss);
                    network.tensorOP.add(total_loss, tmp_loss, total_loss);
                    // repa z loss
                    network.tensorOP.sum(z_loss, tmp_loss);
                    network.tensorOP.div(tmp_loss, z_loss.dataLength / 0.5f, tmp_loss);
                    network.tensorOP.add(total_z_loss, tmp_loss, total_z_loss);
                    // cfm loss
                    network.tensorOP.sum(cfm_loss, tmp_loss);
                    network.tensorOP.div(tmp_loss, this.batchSize / -0.05f, tmp_loss);
                    network.tensorOP.add(total_cfm_loss, tmp_loss, total_cfm_loss);
                    
                    if((it + 1) % 100 == 0) {
                    	float mse_loss = MatrixOperation.sum(total_loss.syncHost()) / 100;
                    	float z_loss_mean = MatrixOperation.sum(total_z_loss.syncHost()) / 100;
                    	float cfm_loss_mean = MatrixOperation.sum(total_cfm_loss.syncHost()) / 100;
                    	String msg = "training[" + this.trainIndex+"]{" + (it + 1) + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + mse_loss + " z_loss:" + z_loss_mean + " cfm_loss_100:" + cfm_loss_mean +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                        System.out.println(msg);
                        total_loss.clearGPU();
                        total_z_loss.clearGPU();
                        total_cfm_loss.clearGPU();
                        this.currentError = mse_loss;
                    }else if(it == indexs.length-1) {
                    	 total_loss.clearGPU();
                         total_z_loss.clearGPU();
                         total_cfm_loss.clearGPU();
                    }
                    
                    if ((it + 1) % 10000 == 0) {
                        String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                        ModelUtils.saveModel(network, save_model_path);
                    }
                    
                    this.batchIndex++;
                    
                }

                if (i % weightCount == 0) {
                    String save_model_path = weightPath + "/flux_sprint_b1_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }

            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void testSD(String it, int ddim_timesteps, Tensor noiseInput, Tensor t, Tensor context, Tensor input, DiffusionUNetCond network, TinyVQVAE2 vae, String[] labels) {
        try {
            float beta_1 = 1e-4f;
            float beta_T = 0.02f;
            int T = 1000;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            //			Tensor noiseInput = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            //
            //			Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            //			RandomUtils.gaussianRandom2(noiseInput, 0, 1);
            //			noiseInput.showShape();
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            int step = T / ddim_timesteps;
            float[] ddim_timestep_seq = MatrixUtils.range(0, T, step, 1);
            float[] ddim_timestep_prev_seq = new float[ddim_timestep_seq.length];
            for (int i = 1; i < ddim_timestep_seq.length; i++) {
                ddim_timestep_prev_seq[i] = ddim_timestep_seq[i - 1];
            }
            int[] t_data = new int[batchSize];
            int[] prev_t_data = new int[batchSize];
            for (int timestep = ddim_timesteps - 1; timestep >= 0; timestep--) {
                for (int i = 0; i < batchSize; i++) {
                    t.data[i] = ddim_timestep_seq[timestep];
                    t_data[i] = (int) ddim_timestep_seq[timestep];
                    prev_t_data[i] = (int) ddim_timestep_prev_seq[timestep];
                }
                t.hostToDevice();
                float[] exsa1 = MatrixUtils.gather(alphas_bar, t_data);
                float[] exsa2 = MatrixUtils.gather(alphas_bar, prev_t_data);
                prev_mean_from_eps(network, noiseInput, t, context, exsa1, exsa2, 1, timestep);
            }
            Tensor result = vae.decode(noiseInput);
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            /**
             * print image

             */
            showImgs("H://vae_dataset//pokemon-blip//vqvae2//sd//", result, it, mean, std, labels);
            Tensor label = vae.encode(input);
            Tensor labelResult = vae.decode(label);
            labelResult.data = MatrixOperation.clampSelf(labelResult.syncHost(), -1, 1);
            showImgsLabel("H://vae_dataset//pokemon-blip//vqvae2//sd//", labelResult, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void testSD(String it, Tensor noiseInput, Tensor t, Tensor input, TinyVQVAE2 vae, SDImageDataLoader trainingData) {
        try {
            float beta_1 = 1e-4f;
            float beta_T = 0.02f;
            int T = 1000;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            //			Tensor noiseInput = new Tensor(batchSize, this.network.getChannel(), this.network.getHeight(), this.network.getWidth(), true);
            //
            //			Tensor t = new Tensor(batchSize, 1, 1, 1, true);
            //			RandomUtils.gaussianRandom2(noiseInput, 0, 1);
            //			noiseInput.showShape();
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            Tensor xt = noiseInput;
            for (int ts = T - 1; ts >= 0; ts--) {
                sample_prev_timestep(trainingData, vae, xt, t, null, ts, sqrt_alphas_bar, sqrt_one_minus_alphas_bar, betas, alphas, alphas_bar);
            }
            Tensor result = vae.decodeCode(xt);
            //			Tensor result = vae.decode(xt);
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            System.err.println("in");
            /**
             * print image

             */
            showImgs("H://vae_dataset//pokemon-blip//vqvae2//sd//", result, it, mean, std);
            //			input.data = MatrixOperation.clampSelf(input.syncHost(), -1, 1);
            //
            //			/**
            //			 * print image
            //			 */
            //			showImgs("H://vae_dataset//pokemon-blip//vqvae2//sd_test//", input, it, mean, std);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void testSD(String it, Tensor noiseInput, Tensor t, Tensor condInput, DiffusionUNetCond network, TinyVQVAE2 vae, SDImageDataLoader trainingData, String[] labels) {
        try {
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int T = 1000;
            //			float scale_factor = 0.143262f;
            float scale_factor = 0.18215f;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            float[] sqrt_alphas_bar = MatrixOperation.sqrt(alphas_bar);
            float[] sqrt_one_minus_alphas_bar = MatrixOperation.sqrt(MatrixOperation.subtraction(1, alphas_bar));
            Tensor xt = noiseInput;
            for (int ts = T - 1; ts >= 0; ts--) {
                sample_prev_timestep(network, trainingData, vae, condInput, xt, t, null, ts, sqrt_alphas_bar, sqrt_one_minus_alphas_bar, betas, alphas, alphas_bar);
            }
            JCuda.cudaDeviceSynchronize();
            network.tensorOP.mul(xt, 1 / scale_factor, xt);
            //			Tensor result = vae.decodeCode(xt);
            Tensor result = vae.decode(xt);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            System.err.println("in");
            /**
             * print image

             */
            showImgs("H://vae_dataset//pokemon-blip//vqvae2//sd//", result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void testSD_DDPM(String it, Tensor noiseInput, Tensor t, Tensor condInput, DiffusionUNetCond network, TinyVQVAE2 vae, SDImageDataLoader trainingData, String[] labels) {
        try {
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int ddim_timesteps = 200;
            int T = 1000;
            //			float scale_factor = 0.143262f;
            float scale_factor = 0.18215f;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            int step = T / ddim_timesteps;
            float[] ddim_timestep_seq = MatrixUtils.range(0, T, step, 1);
            float[] ddim_timestep_prev_seq = new float[ddim_timestep_seq.length];
            for (int i = 1; i < ddim_timestep_seq.length; i++) {
                ddim_timestep_prev_seq[i] = ddim_timestep_seq[i - 1];
            }
            int[] t_data = new int[batchSize];
            int[] prev_t_data = new int[batchSize];
            for (int timestep = ddim_timesteps - 1; timestep >= 0; timestep--) {
                for (int i = 0; i < batchSize; i++) {
                    t.data[i] = ddim_timestep_seq[timestep];
                    t_data[i] = (int) ddim_timestep_seq[timestep];
                    prev_t_data[i] = (int) ddim_timestep_prev_seq[timestep];
                }
                t.hostToDevice();
                float[] exsa1 = MatrixUtils.gather(alphas_bar, t_data);
                float[] exsa2 = MatrixUtils.gather(alphas_bar, prev_t_data);
                prev_mean_from_eps(network, noiseInput, t, condInput, exsa1, exsa2, 1, timestep);
            }
            JCuda.cudaDeviceSynchronize();
            network.tensorOP.mul(noiseInput, 1.0f / scale_factor, noiseInput);
            //			Tensor result = vae.decodeCode(xt);
            Tensor result = vae.decode(noiseInput);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            System.err.println("in");
            /**
             * print image

             */
            showImgs("H://vae_dataset//pokemon-blip//vqvae2//sd//", result, it, mean, std, labels);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void testSD_DDPM(String it, Tensor noiseInput, Tensor t, DiffusionUNetCond network, TinyVQVAE2 vae, SDImageDataLoader trainingData) {
        try {
            float beta_1 = 0.00085f;
            float beta_T = 0.012f;
            int ddim_timesteps = 200;
            int T = 1000;
            float scale_factor = 0.143262f;
            float[] mean = new float[]{0.5f, 0.5f, 0.5f};
            float[] std = new float[]{0.5f, 0.5f, 0.5f};
            RandomUtils.gaussianRandom(noiseInput, 0, 1);
            float[] betas = MatrixUtils.linspace(beta_1, beta_T, T);
            float[] alphas = MatrixOperation.subtraction(1, betas);
            float[] alphas_bar = MatrixUtils.cumprod(alphas);
            int step = T / ddim_timesteps;
            float[] ddim_timestep_seq = MatrixUtils.range(0, T, step, 1);
            float[] ddim_timestep_prev_seq = new float[ddim_timestep_seq.length];
            for (int i = 1; i < ddim_timestep_seq.length; i++) {
                ddim_timestep_prev_seq[i] = ddim_timestep_seq[i - 1];
            }
            int[] t_data = new int[batchSize];
            int[] prev_t_data = new int[batchSize];
            for (int timestep = ddim_timesteps - 1; timestep >= 0; timestep--) {
                for (int i = 0; i < batchSize; i++) {
                    t.data[i] = ddim_timestep_seq[timestep];
                    t_data[i] = (int) ddim_timestep_seq[timestep];
                    prev_t_data[i] = (int) ddim_timestep_prev_seq[timestep];
                }
                t.hostToDevice();
                float[] exsa1 = MatrixUtils.gather(alphas_bar, t_data);
                float[] exsa2 = MatrixUtils.gather(alphas_bar, prev_t_data);
                prev_mean_from_eps(network, noiseInput, t, exsa1, exsa2, 1, timestep);
            }
            JCuda.cudaDeviceSynchronize();
            network.tensorOP.mul(noiseInput, 1.0f / scale_factor, noiseInput);
            //			Tensor result = vae.decodeCode(xt);
            Tensor result = vae.decode(noiseInput);
            JCuda.cudaDeviceSynchronize();
            result.data = MatrixOperation.clampSelf(result.syncHost(), -1, 1);
            System.err.println("in");
            /**
             * print image

             */
            showImgs("H://vae_dataset//pokemon-blip//vqvae2//sd//", result, it, mean, std);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }

    public void train_MMJiT_Sprint(Dinov2 repa, ImageClipDataLoader trainingData, SDImageLoader dataLoader, ICPlan icplan, String weightPath, int weightCount) {
        // TODO Auto-generated method stub
        try {

        	MMJiT_Sprint network = (MMJiT_Sprint) this.network;
            
            this.dataSize = trainingData.number;
            if (isWarmUp()) {
                this.network.learnRate = (float) (this.lr * Math.pow(batchIndex * 1.0f / burnIn * 1.0f, power));
            }
            Tensor x = new Tensor(batchSize, 3, trainingData.img_h, trainingData.img_w, true);
            Tensor img = new Tensor(batchSize, 3, dataLoader.img_h, dataLoader.img_w, true);
            
            Tensor condInput = new Tensor(batchSize * trainingData.maxContextLen, 1, 1, trainingData.yDim, true);
            
            Tensor x_t = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor target = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            Tensor v_pred = new Tensor(batchSize, network.inChannel, network.height, network.width, true);

            Tensor cfm_ut = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            int theta = 10000;

            Tensor[] cs1d = RoPEKernel.create1DRope(network.maxContextLen, network.headDims, 0, theta);
            Tensor cos1d = cs1d[0];
            Tensor sin1d = cs1d[1];

            Tensor[] cs2d = RoPEKernel.create2DRope(network.headNum, network.time, network.headDims, network.grid, theta);
            Tensor cos2d = cs2d[0];
            Tensor sin2d = cs2d[1];

            Tensor t = new Tensor(batchSize, 1, 1, 1, true);

            Tensor noise = new Tensor(batchSize, network.inChannel, network.height, network.width, true);
            
            for (int i = 0; i < this.trainTime; i++) {
                if (this.trainIndex >= this.minTrainTime) {
                    break;
                }
                this.trainIndex = i + 1;
                int[][] indexs = trainingData.shuffle();
                this.network.RUN_MODEL = RunModel.TRAIN;
                
                float train_loss = 0.0f;
                float loss_100 = 0.0f;
                float z_loss_100 = 0.0f;
                float cfm_loss_100 = 0.0f;
                /**
                 * 遍历整个训练集
                 */
                for (int it = 0; it < indexs.length; it++) {
                    long start = System.nanoTime();
                   
                    if (Math.abs(this.currentError) <= this.error) {
                        break;
                    }
                    
                    icplan.sample_t(t, -0.8f, 0.8f);
                  
                    GPUOP.getInstance().cudaRandn(noise);
//                    network.tensorOP.mul(noise, 2.0f, noise);
                    
                	int[] next = indexs[0];
                    if(it < indexs.length - 1) {
                    	next = indexs[it+1];
                    }
                    trainingData.loadData(indexs[it], next, x, condInput, it);
                    dataLoader.loadData(indexs[it], next, img, it);
                    JCudaDriver.cuCtxSynchronize();
                    
                    /**
                     * latend add noise
                     */
                    icplan.compute_z(x, t, noise, x_t);
                    icplan.compute_v(x, t, x_t, target, 5e-2f);

                    /**
                     * forward
                     */
                    Tensor output = network.forward(x_t, condInput, cos1d, sin1d, cos2d, sin2d);
                  
                    icplan.compute_v(output, t, x_t, v_pred, 5e-2f);

                    /**
                     * loss
                     */
                    this.loss = network.loss(v_pred, target);
                 
                    /**
                     * loss diff
                     */
                    this.lossDiff = network.lossDiff(v_pred, target);
                    
                    /**
                     * cfm loss
                     * Contrastive Flow Matching
                     */
                    network.tensorOP.roll(target, cfm_ut, 1, 0);
                    Tensor cfm_loss = repa.cfm_loss(v_pred, cfm_ut);
                    Tensor cfm_delta = repa.cfm_loss_back(v_pred, cfm_ut);
                    network.tensorOP.mul(cfm_delta, -0.05f, cfm_delta);
                    network.tensorOP.add(lossDiff, cfm_delta, lossDiff);
                    
                    /**
                     * dx_pred = delta / (1 - t).clamp_min(self.t_eps)
                     */
                    icplan.compute_dv(lossDiff, t, lossDiff, 5e-2f);
                    
                    /**
                     * repa
                     * projection loss
                     */
                    Tensor z_loss = repa.projection_loss(network.main.getZ(), img);
                    Tensor z_diff = repa.projection_loss_back(network.main.getZ());
                    network.tensorOP.mul(z_diff, 0.5f, z_diff);
                    network.main.setZGrad(z_diff);
                    
                    /**
                     * back
                     */
                    network.back(lossDiff, cos1d, sin1d, cos2d, sin2d);

                    /**
                     * update
                     */
                    network.clipGradNormFast(1.0f);
                    network.update();

                    JCudaDriver.cuCtxSynchronize();
                    
                    if(learnRateUpdate != LearnRateUpdate.CONSTANT) {
                    	/**
                         * dynamic update learnRate
                         */
                        updateLRDynamic(i * trainingData.count_it + it, this.trainTime * trainingData.count_it);
//                    	jax_warmup_constant_lr(i * trainingData.count_it + it, 5000, 4e-4f);
                    }
                    
                    /**
                     * current time error
                     */
                    if (this.loss.isHasGPU()) {
                    	float z_loss_mean = MatrixOperation.sum(z_loss.syncHost()) / z_loss.dataLength * 0.5f;
                    	float mse_loss = MatrixOperation.sum(this.loss.syncHost()) / this.batchSize;
                    	float cfm_loss_mean = MatrixOperation.sum(cfm_loss.syncHost()) / this.batchSize * -0.05f;
                        this.currentError = mse_loss;
                        loss_100 += mse_loss;
                        z_loss_100 += z_loss_mean;
                        cfm_loss_100 += cfm_loss_mean;
                        if(it > 0 && it % 100 == 0) {
                        	loss_100 = loss_100 / 100;
                        	z_loss_100 = z_loss_100 / 100;
                        	cfm_loss_100 = cfm_loss_100 / 100;
                        	String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + loss_100 + " z_loss:" + z_loss_100 + " cfm_loss_100:" + cfm_loss_100 +  " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                            System.out.println(msg);
                            loss_100 = 0.0f;
                            z_loss_100 = 0.0f;
                            cfm_loss_100 = 0.0f;
                        }
                        String msg = "training[" + this.trainIndex+"]{" + it + "/" + indexs.length + "} (lr:" + this.network.learnRate + ") train_loss:" + this.currentError + " [costTime:" + (System.nanoTime() - start) / 1e6 + "ms.]";
                        System.out.println(msg);
                    } else {
                        this.currentError = MatrixOperation.sum(this.loss.data) / this.batchSize;
                    }
                    
                    train_loss += this.currentError;

                    this.batchIndex++;
                    
                }

                if (i > 0 && i % weightCount == 0) {
                    String save_model_path = weightPath + "/mmjit_b16_" + i + ".model";
                    ModelUtils.saveModel(network, save_model_path);
                }
                
                System.out.println("training[" + this.trainIndex + "] train loss:{" + train_loss / indexs.length + "} ");
            }
            /**
             * 停止训练
             */
            System.out.println("training finish. [" + this.trainIndex + "] finalError:" + this.currentError);
        } catch (Exception e) {
            // TODO: handle exception
            e.printStackTrace();
        }
    }
    
    public void updateLRDynamic(int it, int count, float min) {
        int warmup_iters = 0;
        int lr_decay_iters = count;
        //		System.out.println(this.lr);
        //		System.out.println(lr_decay_iters);
        double min_lr = min;
        if (it < warmup_iters) {
            network.learnRate = this.lr * it / warmup_iters;
            return;
        }
        if (it > lr_decay_iters) {
            network.learnRate = (float) min_lr;
            return;
        }
        BigDecimal decay_ratio = new BigDecimal(0);
        if (it > 0) {
            decay_ratio = new BigDecimal(it - warmup_iters).divide(new BigDecimal(lr_decay_iters - warmup_iters), 24, BigDecimal.ROUND_HALF_DOWN);
        }
        //	    System.out.println(decay_ratio.doubleValue());
        BigDecimal coeff = new BigDecimal(0.5d).multiply(new BigDecimal(1).add(new BigDecimal(Math.cos(new BigDecimal(Math.PI).multiply(decay_ratio).doubleValue()))));
        BigDecimal tlr = new BigDecimal(min_lr).add(coeff.multiply(new BigDecimal((this.lr - min_lr))));
        tlr = tlr.setScale(24, BigDecimal.ROUND_HALF_DOWN);
        network.learnRate = (float) tlr.doubleValue();
    }

    public void gradClipping(Network network) {
        for (Layer layer : network.layerList) {
            if (layer.diffW != null) {
                //				System.out.println(layer.getLayerType()+"-diffW");
                GradClipping.gradClipping(layer.diffW, 1e-7f);
            }
            if (layer.diffB != null) {
                //				System.out.println("diffB");
                GradClipping.gradClipping(layer.diffB, 1e-7f);
            }
        }
    }

    public void transforms(Tensor trainData, Tensor transData, float[] mean, float[] std) {
        /**
         * 随机裁剪

         */
        DataTransforms.randomCrop(trainData, transData, 32, 32, 4);
        /**
         * 随机翻转

         */
        DataTransforms.randomHorizontalFilp(transData, transData);
        /**
         * normalize

         */
        DataTransforms.normalize(transData, transData, mean, std);
        /**
         * cutcout

         */
        DataTransforms.cutout(transData, transData, 16, 1);
        System.out.println("data transform finish.");
    }

    public void updateLRDynamic(int it, int count) {
//    	System.err.println(it);
//    	System.err.println(count);
        int warmup_iters = 0;
        int lr_decay_iters = count;
//         System.out.println(this.lr);
        // System.out.println(lr_decay_iters);
        double min_lr = this.lr / 10.0d;
        if (it < warmup_iters) {
            network.learnRate = this.lr * it / warmup_iters;
            return;
        }
        if (it > lr_decay_iters) {
            network.learnRate = (float) min_lr;
            return;
        }
        BigDecimal decay_ratio = new BigDecimal(0);
        if (it > 0) {
            decay_ratio = new BigDecimal(it - warmup_iters).divide(new BigDecimal(lr_decay_iters - warmup_iters), 24, BigDecimal.ROUND_HALF_DOWN);
        }
        // System.out.println(decay_ratio.doubleValue());
        BigDecimal coeff = new BigDecimal(0.5d).multiply(new BigDecimal(1).add(new BigDecimal(Math.cos(new BigDecimal(Math.PI).multiply(decay_ratio).doubleValue()))));
        BigDecimal tlr = new BigDecimal(min_lr).add(coeff.multiply(new BigDecimal((this.lr - min_lr))));
        tlr = tlr.setScale(24, BigDecimal.ROUND_HALF_DOWN);
        network.learnRate = (float) tlr.doubleValue();
    }
    
    public void jax_warmup_constant_lr(int step, int warmup_steps, float base_lr) {
    	if(step < warmup_steps) {
    		float start_lr = 1e-6f;
    		float alpha = (step + 1) * 1.0f / Math.max(warmup_steps, 1);
    		network.learnRate = start_lr + alpha * (base_lr - start_lr);
    		return;
    	}
    	network.learnRate = base_lr;
    }
    
    public void transforms2(Tensor trainData, Tensor transData, float[] mean, float[] std) {
        /**
         * normalize
         */
        DataTransforms.normalize(trainData, transData, mean, std);
        System.out.println("data transform finish.");
    }
}

