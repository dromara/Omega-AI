package com.omega.engine.nn.network.dit;

import java.io.IOException;
import java.io.RandomAccessFile;

import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.loss.LossFactory;
import com.omega.engine.loss.LossType;
import com.omega.engine.loss.gpu.VAERepaSmoothL1Kernel;
import com.omega.engine.nn.layer.InputLayer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.SoftmaxWithCrossEntropyLayer;
import com.omega.engine.nn.layer.dit.sprint.OmegaDiTMainMoudue_Sprint_T5_VAE_REPA;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.NetworkType;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;
import com.omega.example.dit.models.ICPlan;

import jcuda.Sizeof;
import jcuda.runtime.JCuda;

/**
 * Omega Duffsion Transformer
 *
 * @author Administrator
 */
public class OmegaDiT_T5_VAE_REPA extends Network {
	
    public int inChannel;
    public int width;
    public int height;
    public int patchSize;
    public int t5EmbedDim;
    public int maxContextLen;
    public int hiddenSize;
    public int txt_depth = 2;
    private int depth;
    private int num_f = 2;
    private int num_h = 2;
    private int timeSteps;
    public int headNum;
    public int headDims;
    private int mlpRatio = 4;
    private int zDim = 768;
    private int vaeLatentDim = 128;
    private int vaeRepaLayer = 2;
    
    private float y_drop_prob = 0.0f;

    private float path_drop_prob = 0.0f;
    
    private InputLayer inputLayer;
    public OmegaDiTMainMoudue_Sprint_T5_VAE_REPA main;

    private VAERepaSmoothL1Kernel vaeRepaLossKernel;
    private Tensor vaeRepaTarget;
    private Tensor vaeRepaLoss;
    private Tensor vaeRepaDiff;
    
    private Tensor input_null;
    private Tensor eps;
    private Tensor uncond_eps;
    private Tensor head;
    private Tensor tail;
    
    public OmegaDiT_T5_VAE_REPA(LossType lossType, UpdaterType updater, int inChannel, int width, int height, int patchSize, int hiddenSize, int headNum, int txt_depth, int depth, int num_f, int num_h, int timeSteps, int t5EmbedDim, int maxContextLen, int mlpRatio, int zDim, int vaeLatentDim, float path_drop_prob, float y_drop_prob) {
        this(lossType, updater, inChannel, width, height, patchSize, hiddenSize, headNum,
                txt_depth, depth, num_f, num_h, timeSteps, t5EmbedDim, maxContextLen,
                mlpRatio, zDim, vaeLatentDim, 2, path_drop_prob, y_drop_prob);
    }

    public OmegaDiT_T5_VAE_REPA(LossType lossType, UpdaterType updater, int inChannel, int width, int height, int patchSize, int hiddenSize, int headNum, int txt_depth, int depth, int num_f, int num_h, int timeSteps, int t5EmbedDim, int maxContextLen, int mlpRatio, int zDim, int vaeLatentDim, int vaeRepaLayer, float path_drop_prob, float y_drop_prob) {
        this.lossFunction = LossFactory.create(lossType, this);
//        this.weight_decay = 0.1f;
        this.updater = updater;
        this.inChannel = inChannel;
        this.width = width;
        this.height = height;
        this.patchSize = patchSize;
        this.headNum = headNum;
        this.hiddenSize = hiddenSize;
        this.headDims = hiddenSize / headNum;
        this.txt_depth = txt_depth;
        this.depth = depth;
        this.num_f = num_f;
        this.num_h = num_h;
        this.timeSteps = timeSteps;
        this.t5EmbedDim = t5EmbedDim;
        this.maxContextLen = maxContextLen;
        this.mlpRatio = mlpRatio;
        this.path_drop_prob = path_drop_prob;
        this.y_drop_prob = y_drop_prob;
		this.zDim = zDim;
		this.vaeLatentDim = vaeLatentDim;
		this.vaeRepaLayer = vaeRepaLayer;
        this.time = (width / patchSize) * (height / patchSize);
        initLayers();
    }

    public void initLayers() {
    	
        this.inputLayer = new InputLayer(inChannel, height, width);
        
        main = new OmegaDiTMainMoudue_Sprint_T5_VAE_REPA(inChannel, width, height, patchSize, hiddenSize, headNum, txt_depth, depth, num_f, num_h, timeSteps, t5EmbedDim, maxContextLen, mlpRatio, zDim, vaeLatentDim, vaeRepaLayer, y_drop_prob, path_drop_prob, this);
        
        this.addLayer(inputLayer);
        this.addLayer(main);
    }

    @Override
    public void init() throws Exception {
        // TODO Auto-generated method stub
        if (layerList.size() <= 1) {
            throw new Exception("layer size must greater than 2.");
        }
        this.layerCount = layerList.size();
        this.setChannel(layerList.get(0).channel);
        this.setHeight(layerList.get(0).height);
        this.setWidth(layerList.get(0).width);
        this.oChannel = this.getLastLayer().oChannel;
        this.oHeight = this.getLastLayer().oHeight;
        this.oWidth = this.getLastLayer().oWidth;
        if (layerList.get(0).getLayerType() != LayerType.input) {
            throw new Exception("first layer must be input layer.");
        }
        if ((layerList.get(layerList.size() - 1).getLayerType() == LayerType.softmax || layerList.get(layerList.size() - 1).getLayerType() == LayerType.softmax_cross_entropy) && this.lossFunction.getLossType() != LossType.cross_entropy) {
            throw new Exception("The softmax function support only cross entropy loss function now.");
        }
        if (vaeRepaLossKernel == null) {
            vaeRepaLossKernel = new VAERepaSmoothL1Kernel(this.cudaManager);
        }
        System.out.println("the network is ready.");
    }

    @Override
    public NetworkType getNetworkType() {
        // TODO Auto-generated method stub
        return NetworkType.DiT;
    }

    @Override
    public Tensor predict(Tensor input) {
        // TODO Auto-generated method stub
        this.RUN_MODEL = RunModel.TEST;
        this.forward(input);
        return this.getOutput();
    }

    @Override
    public Tensor forward(Tensor input) {
        return null;
    }
    
    public Tensor forward(Tensor input, Tensor t, Tensor t5Label, Tensor attnMask, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d) {
        /**
         * 设置输入数据
         */
        this.setInputData(input);
        this.main.forward(input, t, t5Label, attnMask, cos1d, sin1d, cos2d, sin2d);
        return this.main.getOutput();
    }
    
    public Tensor forward_with_path_drop_cfg(Tensor input, Tensor t, Tensor t5Label, Tensor t5_null, Tensor attnMask, Tensor nullAttnMask, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor eps, float cfg_scale) {
        /**
         * 设置输入数据
         */
        if(input_null == null || input_null.number != input.number) {
    		input_null = Tensor.createGPUTensor(input_null, input.number, input.channel, input.height, input.width, true);
    	}
        input.copyGPU(input_null);
        this.main.uncond = false;
        this.main.forward(input, t, t5Label, attnMask, cos1d, sin1d, cos2d, sin2d);
        this.main.getOutput().copyGPU(eps);
        this.main.uncond = true;
        this.main.forward(input_null, t, t5_null, nullAttnMask, cos1d, sin1d, cos2d, sin2d);
        uncond_eps = this.main.getOutput();
        
        /**
         * out = uncond_eps + cfg_scale * (eps - uncond_eps)
         */
        tensorOP.sub(eps, uncond_eps, eps);
        tensorOP.mul(eps, cfg_scale, eps);
        tensorOP.add(uncond_eps, eps, eps);
        this.main.uncond = false;
        return eps;
    }
    
    public Tensor forward_with_path_drop_cfg(ICPlan icplan, Tensor input, Tensor t, Tensor t5Label, Tensor clip_null, Tensor t5_null, Tensor attnMask, Tensor nullAttnMask, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d, Tensor eps, float cfg_scale) {
        /**
         * 设置输入数据
         */
        if(input_null == null || input_null.number != input.number) {
    		input_null = Tensor.createGPUTensor(input_null, input.number, input.channel, input.height, input.width, true);
    	}
        input.copyGPU(input_null);
        this.main.uncond = false;
        this.main.forward(input, t, t5Label, attnMask, cos1d, sin1d, cos2d, sin2d);
        this.main.getOutput().copyGPU(eps);
        this.main.uncond = true;
        this.main.forward(input_null, t, t5_null, nullAttnMask, cos1d, sin1d, cos2d, sin2d);
        uncond_eps = this.main.getOutput();
        
        /**
         *  v_cond = (out_cond - z) / (1.0 - t).clamp_min(self.t_eps)
         *  v_uncond = (out_uncond - z) / (1.0 - t).clamp_min(self.t_eps)
         */
        icplan.compute_v(eps, t, input, eps, 5e-2f);
        icplan.compute_v(uncond_eps, t, input, uncond_eps, 5e-2f);
        
        /**
         * out = uncond_eps + cfg_scale * (eps - uncond_eps)
         */
        tensorOP.sub(eps, uncond_eps, eps);
        tensorOP.mul(eps, cfg_scale, eps);
        tensorOP.add(uncond_eps, eps, eps);
        return eps;
    }
    
    public void initBack() {
    	
    }

    @Override
    public void back(Tensor lossDiff) {
        // TODO Auto-generated method stub
        //		lossDiff.showDMByNumber(0);
        initBack();
        /**
         * 设置误差
         * 将误差值输入到最后一层
         */
        //		lossDiff.showDMByOffset(0, 100, "lossDiff");
        this.setLossDiff(lossDiff);
        //		lossDiff.showDM("lossDiff");
        this.main.back(lossDiff);
        //		this.unet.diff.showDMByOffset(0, 100, "unet.diff");
    }
    
    public void back(Tensor lossDiff, Tensor cos1d, Tensor sin1d, Tensor cos2d, Tensor sin2d) {
        // TODO Auto-generated method stub
        //		lossDiff.showDMByNumber(0);
        initBack();
        /**
         * 设置误差
         * 将误差值输入到最后一层
         */
        //		lossDiff.showDMByOffset(0, 100, "lossDiff");
        this.setLossDiff(lossDiff);
        //		lossDiff.showDM("lossDiff");
        this.main.back(lossDiff, cos1d, sin1d, cos2d, sin2d);
        //		this.unet.diff.showDMByOffset(0, 100, "unet.diff");
    }
 
    @Override
    public Tensor loss(Tensor output, Tensor label) {
        // TODO Auto-generated method stub
        switch (this.getLastLayer().getLayerType()) {
            case softmax:
                //			SoftmaxLayer softmaxLayer = (SoftmaxLayer)this.getLastLayer();
                //			softmaxLayer.setCurrentLabel(label);
                break;
            case softmax_cross_entropy:
                SoftmaxWithCrossEntropyLayer softmaxWithCrossEntropyLayer = (SoftmaxWithCrossEntropyLayer) this.getLastLayer();
                softmaxWithCrossEntropyLayer.setCurrentLabel(label);
                break;
            default:
                break;
        }
        return this.lossFunction.loss(output, label);
    }

    @Override
    public Tensor lossDiff(Tensor output, Tensor label) {
        // TODO Auto-generated method stub
        this.clearGrad();
        Tensor t = this.lossFunction.diff(output, label);
        //		PrintUtils.printImage(t.data);
        return t;
    }
    
    public void accGrad(int steps) {
        float scale = 1.0f / steps;
        main.accGrad(scale);
    }
    
    public void update() {
        this.train_time += 1;
        this.main.update();
    }

    @Override
    public void clearGrad() {
        // TODO Auto-generated method stub
        /**
         * forward
         */
        JCuda.cudaMemset(CUDAMemoryManager.workspace.getPointer(), 0, CUDAMemoryManager.workspace.getSize() * Sizeof.FLOAT);
        JCuda.cudaDeviceSynchronize();
    }

    @Override
    public Tensor loss(Tensor output, Tensor label, Tensor loss) {
        // TODO Auto-generated method stub
        return this.lossFunction.loss(output, label, loss);
    }

    @Override
    public Tensor lossDiff(Tensor output, Tensor label, Tensor diff) {
        // TODO Auto-generated method stub
        this.clearGrad();
        return this.lossFunction.diff(output, label, diff);
    }

    public Tensor loss(Tensor output, Tensor label, int igonre) {
        // TODO Auto-generated method stub
        return this.lossFunction.loss(output, label, igonre);
    }

    public Tensor lossDiff(Tensor output, Tensor label, int igonre) {
        // TODO Auto-generated method stub
        return this.lossFunction.diff(output, label, igonre);
    }

    /**
     * Returns the token-major VAE-REPA prediction produced after the early encoder blocks.
     * Shape: [batch * latentHeight * latentWidth, 1, 1, vaeLatentDim].
     */
    public Tensor getVAERepaOutput() {
        return main.getVAERepaOutput();
    }

    public Tensor getZ() {
        return main.getZ();
    }

    public void setZGrad(Tensor delta) {
        main.setZGrad(delta);
    }

    private Tensor prepareVAERepaTarget(Tensor cleanLatent) {
        if (cleanLatent.channel != vaeLatentDim) {
            throw new IllegalArgumentException("Expected clean latent channels " + vaeLatentDim
                    + ", but got " + cleanLatent.channel + ".");
        }
        if (cleanLatent.height != height || cleanLatent.width != width) {
            throw new IllegalArgumentException("VAE-REPA target spatial shape must match the DiT latent grid.");
        }
        if(vaeRepaTarget == null || cleanLatent.number * cleanLatent.height * cleanLatent.width != vaeRepaTarget.number) {
        	 vaeRepaTarget = Tensor.createGPUTensor(vaeRepaTarget, cleanLatent.number,
                     cleanLatent.height, cleanLatent.width, cleanLatent.channel, true);
        }else {
        	vaeRepaTarget.view(cleanLatent.number, cleanLatent.height, cleanLatent.width, cleanLatent.channel);
        }
        tensorOP.permute(cleanLatent, vaeRepaTarget, new int[]{0, 2, 3, 1});
        vaeRepaTarget.view(cleanLatent.number * cleanLatent.height * cleanLatent.width,
                1, 1, cleanLatent.channel);
        return vaeRepaTarget;
    }

    /** Per-element Smooth L1 values. Use TensorOP.sum for logging the mean loss. */
    public Tensor vaeRepaLoss(Tensor cleanLatent, float beta) {
        Tensor prediction = getVAERepaOutput();
        Tensor target = prepareVAERepaTarget(cleanLatent);
        if (prediction.dataLength != target.dataLength) {
            throw new IllegalStateException("VAE-REPA prediction and target shapes do not match.");
        }
        if(vaeRepaLoss == null || vaeRepaLoss.number != prediction.number) {
        	vaeRepaLoss = Tensor.createGPUTensor(vaeRepaLoss, prediction.shape(), true);
        }
        vaeRepaLossKernel.forward(prediction, target, vaeRepaLoss, beta);
        return vaeRepaLoss;
    }

    /**
     * Builds the mean Smooth L1 gradient, applies its loss weight and backpropagates
     * it through the auxiliary projector. Call this before back(mainLossDiff, ...).
     */
    public Tensor vaeRepaLossDiff(Tensor cleanLatent, float beta, float weight) {
        Tensor prediction = getVAERepaOutput();
        Tensor target = prepareVAERepaTarget(cleanLatent);
        if(vaeRepaDiff == null || vaeRepaDiff.number != prediction.number) {
        	vaeRepaDiff = Tensor.createGPUTensor(vaeRepaDiff, prediction.shape(), true);
        }
        vaeRepaLossKernel.backward(prediction, target, vaeRepaDiff, beta);
        if (weight != 1.0f) {
            tensorOP.mul(vaeRepaDiff, weight, vaeRepaDiff);
        }
        main.setVAERepaGrad(vaeRepaDiff);
        return vaeRepaDiff;
    }

    public void saveModel(RandomAccessFile outputStream) throws IOException {
    	main.saveModel(outputStream);
        System.out.println("tail save success...");
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
    	main.loadModel(inputStream);
        System.out.println("tail load success...");
    }

    public void loadBaseModel(RandomAccessFile inputStream) throws IOException {
    	main.loadBaseModel(inputStream);
        System.out.println("base OmegaDiT_T5 load success; VAE-REPA head remains initialized.");
    }

    @Override
    public void putParamters() {
        // TODO Auto-generated method stub
    }

    @Override
    public void putParamterGrads() {
        // TODO Auto-generated method stub
    }
    
}

