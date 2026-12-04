package com.omega.engine.nn.layer.dit.sprint;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.ArrayList;
import java.util.List;

import com.omega.common.utils.MatrixOperation;
import com.omega.engine.gpu.BaseKernel;
import com.omega.engine.nn.layer.FullyLayer;
import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.LayerType;
import com.omega.engine.nn.layer.dit.DiTCaptionEmbeddingLayer;
import com.omega.engine.nn.layer.dit.DiTOrgTimeEmbeddingLayer;
import com.omega.engine.nn.layer.dit.DiTPatchEmbeddingLayer;
import com.omega.engine.nn.layer.dit.flux.FluxDiTBlock;
import com.omega.engine.nn.layer.dit.flux.REPAMLPLayer;
import com.omega.engine.nn.layer.dit.flux.RepaProjectionBlock;
import com.omega.engine.nn.layer.dit.kernel.DinoForcingKernel;
import com.omega.engine.nn.layer.dit.kernel.TokenDropKernel;
import com.omega.engine.nn.layer.dit.txt.DiT_TXTFinalLayer;
import com.omega.engine.nn.layer.normalization.BNType;
import com.omega.engine.nn.layer.normalization.LNLayer;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterFactory;

/**
 * DiT_Block
 * @author Administrator
 */
public class OmegaDiTMainMoudue_DF_SPRINT extends Layer {

    private int NUM_F = 2;
    private int NUM_G = 18;
    private int NUM_H = 2;
	
	public int inChannel;
    public int width;
    public int height;
    public int patchSize;
    private int hiddenSize;
    private int timeSteps;
    private int headNum;
    private int textEmbedDim;
    private int maxContextLen;
    private int mlpRatio = 4;
    private int depth;

    private int z_dim = 768;
    private int projector_dim;
    
    private boolean qkNorm = false;

    private float selfCondDropProb;

    public DiTPatchEmbeddingLayer patchEmbd;
    public FullyLayer conditionEmbd;
    public DiTOrgTimeEmbeddingLayer timeEmbd;
    public DiTCaptionEmbeddingLayer labelEmbd;
    public List<FluxDiTBlock> encoders;
    public List<FluxDiTBlock> mids;
    public FusionLayer2 fusion;
    public List<FluxDiTBlock> decoders;
    public DiT_TXTFinalLayer finalLayer;
    
    public REPAMLPLayer z_mlp;

    public LNLayer selfCondLayerNorm;
    
    private int hw;
    
    private Tensor posEmbd;
    
    private Tensor cat_x;
    private Tensor img_x;
    
    private Tensor z_img_x;

    private Tensor selfCondition;
    private Tensor droppedSelfCondition;
    private Tensor zeroSelfCondition;
    private Tensor selfCondDropMask;
    private Tensor imageEmbedding;

    private Tensor d_o;
    private Tensor dencoder;
    
    private Tensor dtc;

    private Tensor drop_delta;
    
    private float y_drop_prob = 0.0f;
    private float path_drop_prob = 0.0f;

    private int[] xShape;
    private int[] yShape;
    
    private BaseKernel baseKernel;
    private TokenDropKernel tokenDropKernel;
    private DinoForcingKernel dinoForcingKernel;
    
    public boolean uncond = false;
    
    public OmegaDiTMainMoudue_DF_SPRINT(int inChannel, int width, int height, int patchSize, int hiddenSize,
            int headNum, int depth, int timeSteps, int textEmbedDim, int maxContextLen, int mlpRatio,
            int zDim, float yDropProb, float path_drop_prob, boolean qkNorm,
            Network network) {
        this(inChannel, width, height, patchSize, hiddenSize, headNum, depth, timeSteps, textEmbedDim,
                maxContextLen, mlpRatio, zDim, yDropProb, path_drop_prob, qkNorm,
                2048, 0.1f, network);
    }

    public OmegaDiTMainMoudue_DF_SPRINT(int inChannel, int width, int height, int patchSize, int hiddenSize,
            int headNum, int depth, int timeSteps, int textEmbedDim, int maxContextLen, int mlpRatio,
            int zDim, float yDropProb, float path_drop_prob, boolean qkNorm,
            int selfCondProjectorDim, float selfCondDropProb,
            Network network) {
        this.network = network;
        if (this.updater == null) {
            this.setUpdater(UpdaterFactory.create(network));
        }
        if (patchSize != 1) {
            throw new IllegalArgumentException("DINO Forcing currently requires patchSize == 1.");
        }
        this.y_drop_prob = yDropProb;
        this.path_drop_prob = path_drop_prob;
        this.inChannel = inChannel;
        this.width = width;
        this.height = height;
        this.patchSize = patchSize;
        this.headNum = headNum;
        this.depth = depth;
        this.NUM_G = this.depth - this.NUM_F - this.NUM_H;
        this.hiddenSize = hiddenSize;
        this.timeSteps = timeSteps;
        this.textEmbedDim = textEmbedDim;
        this.maxContextLen = maxContextLen;
        this.mlpRatio = mlpRatio;
        this.z_dim = zDim;
        this.qkNorm = qkNorm;
        this.projector_dim = selfCondProjectorDim;
        this.selfCondDropProb = selfCondDropProb;
        this.initLayers();
        this.oHeight = height;
        this.oWidth = width;
    }
    
    public void initLayers() {
    	
        patchEmbd = new DiTPatchEmbeddingLayer(inChannel, width, hiddenSize,
                patchSize, true, network);
        patchEmbd.patchEmbedding.weight.setData(
                com.omega.common.utils.RandomUtils.xavierUniform(
                        patchEmbd.patchEmbedding.weight.dataLength,
                        inChannel + z_dim, hiddenSize, 1.0f));

        hw = patchEmbd.oChannel;

        conditionEmbd = new FullyLayer(z_dim, hiddenSize, false, network);
        conditionEmbd.PROPAGATE_DOWN = false;
        conditionEmbd.weight.setData(
                com.omega.common.utils.RandomUtils.xavierUniform(
                        conditionEmbd.weight.dataLength,
                        inChannel + z_dim, hiddenSize, 1.0f));
        
        selfCondLayerNorm = new LNLayer(1, 1, z_dim, false, BNType.fully_bn, network);

        timeEmbd = new DiTOrgTimeEmbeddingLayer(timeSteps, 256, hiddenSize, true, network);

        labelEmbd = new DiTCaptionEmbeddingLayer(textEmbedDim, hiddenSize, maxContextLen, y_drop_prob, true, network);
        
        encoders = createBlocks(NUM_F);
        mids = createBlocks(NUM_G);
        fusion = new FusionLayer2(hiddenSize, hw, hw, maxContextLen, path_drop_prob, network);
        decoders = createBlocks(NUM_H);
        
        this.oChannel = inChannel;

        finalLayer = new DiT_TXTFinalLayer(patchSize, hiddenSize, inChannel, hw, true, true, network);

        // SiT._init_weights() applies Xavier/zero-bias to every Linear, including this block.
        z_mlp = new RepaProjectionBlock(hiddenSize, projector_dim, z_dim, network);
        
        if(baseKernel == null) {
        	baseKernel = new BaseKernel(cuda());
        }
        
        if(tokenDropKernel == null) {
        	tokenDropKernel = new TokenDropKernel(cuda());
        }
        if (dinoForcingKernel == null) {
            dinoForcingKernel = new DinoForcingKernel(cuda());
        }
        
    }
    
    @Override
    public void init() {
        // TODO Auto-generated method stub
        this.number = this.input.number;
    }
    
    public static float[] outer(float[] a, float[] b) {
        float[] o = new float[a.length * b.length];
        for (int i = 0; i < a.length; i++) {
            for (int j = 0; j < b.length; j++) {
                o[i * b.length + j] = a[i] * b[j];
            }
        }
        return o;
    }
    
    public static float[] cat(float[] a, float[] b,int dims) {
        float[] o = new float[a.length + b.length];
        for (int i = 0; i < a.length; i++) {
        	int n = i / dims;
        	int w = i % dims;
            o[n * 2 * dims + 0 * dims + w] = a[i];
            o[n * 2 * dims + 1 * dims + w] = b[i];
        }
        return o;
    }
    
    public static float[] get_1d_sincos_pos_embed_from_grid(int embed_dim, float[] pos){
    	float[] omega = new float[embed_dim/2];
    	for(int i = 0;i<embed_dim/2;i++) {
    		float v = i * 1.0f / (embed_dim / 2.0f);
    		omega[i] = (float) (1.0f / Math.pow(10000, v));
    	}
    	float[] o = outer(pos, omega);
    	float[] cos = MatrixOperation.cos(o);
        float[] sin = MatrixOperation.sin(o);
        return cat(sin, cos, embed_dim/2);
    }
    
    public static float[] get_2d_cossin_pos_embed(int embed_dim,int grid_size) {
    	float[] grid_h = new float[grid_size * grid_size];
    	float[] grid_w = new float[grid_size * grid_size];
    	for(int i = 0;i<grid_size * grid_size;i++) {
    		int w = i % grid_size;
    		int h = i / grid_size;
    		grid_h[i] = w;
       		grid_w[i] = h;
    	}
    	float[] emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim/2, grid_h);
    	float[] emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim/2, grid_w);
    	
    	float[] emb = cat(emb_h, emb_w, embed_dim/2);
    	return emb;
    }
    
    public void init(Tensor input) {
        this.number = input.number;
        if(this.output == null || this.output.number != number) {
            droppedSelfCondition = Tensor.createGPUTensor(droppedSelfCondition, number * hw, 1, 1,
                    z_dim, true);
            zeroSelfCondition = Tensor.createGPUTensor(zeroSelfCondition, 1, 1, 1, z_dim, true);
            selfCondDropMask = Tensor.createGPUTensor(selfCondDropMask, number, 1, 1, 1, true);
        	cat_x = Tensor.createGPUTensor(cat_x, number * (hw + maxContextLen), 1, 1, hiddenSize, true);
        	img_x = Tensor.createGPUTensor(img_x, number * hw, 1, 1, hiddenSize, true);
        	z_img_x = Tensor.createGPUTensor(z_img_x, number * hw, 1, 1, hiddenSize, true);
        	output = Tensor.createGPUTensor(output, number, oChannel, oHeight, oWidth, true);
            zeroSelfCondition.clearGPU();
        }
        if(posEmbd == null) {
        	posEmbd = new Tensor(1, hw, 1, hiddenSize,
                    get_2d_cossin_pos_embed(hiddenSize, width / patchSize), true);
        }
        
    }

    private List<FluxDiTBlock> createBlocks(int count) {
        List<FluxDiTBlock> result = new ArrayList<FluxDiTBlock>(count);
        for (int i = 0; i < count; i++) {
            result.add(new FluxDiTBlock(hiddenSize, hiddenSize, hw + maxContextLen,
                    mlpRatio * hiddenSize, headNum, maxContextLen, true, qkNorm, network));
        }
        return result;
    }
    
    @Override
    public void initBack() {
        // TODO Auto-generated method stub
    	if(dtc == null || dtc.number != timeEmbd.getOutput().number) {
        	d_o = Tensor.createGPUTensor(d_o, input.number * (maxContextLen + hw), 1, 1, hiddenSize, true);
        	dtc = Tensor.createGPUTensor(dtc, timeEmbd.getOutput().shape(), true);
        	drop_delta = Tensor.createGPUTensor(drop_delta, number * (maxContextLen + hw), 1, 1, hiddenSize, true);
            dencoder = Tensor.createGPUTensor(dencoder,
                    number * (maxContextLen + hw), 1, 1, hiddenSize, true);
    	}else {
    		dtc.clearGPU();
    		d_o.clearGPU();
    		drop_delta.clearGPU();
    	}
    }

    @Override
    public void initParam() {
        // TODO Auto-generated method stub
    }

    @Override
    public void output() {
        // TODO Auto-generated method stub

    }

    private void embedInput(Tensor selfCondition, boolean lockedHead) {
        Tensor condition = selfCondition;

        patchEmbd.forward(input);

        if (!lockedHead) {
            selfCondLayerNorm.forward(selfCondition);
            condition = selfCondLayerNorm.getOutput();
            if (network.RUN_MODEL == RunModel.TRAIN && selfCondDropProb > 0.0f) {
                com.omega.engine.gpu.GPUOP.getInstance().cudaRandom(selfCondDropMask);
                tokenDropKernel.tokenDrop(condition, zeroSelfCondition, selfCondDropMask,
                        droppedSelfCondition, hw, z_dim, selfCondDropProb);
                condition = droppedSelfCondition;
            }

            conditionEmbd.forward(condition);
            Tensor_OP().add(patchEmbd.getOutput(),
                    conditionEmbd.getOutput(), patchEmbd.getOutput());
        }

        imageEmbedding = patchEmbd.getOutput();
    }

    private void projectSelfCondition(Tensor state) {
        Tensor_OP().getByChannel(state, z_img_x,
                new int[] {input.number, maxContextLen + hw, 1, hiddenSize}, maxContextLen, hw);
        z_mlp.forward(z_img_x);
    }
    
    public void output(Tensor tc, Tensor label, Tensor cos, Tensor sin, boolean lockedhead) {
    	
        embedInput(selfCondition, lockedhead);
        
    	Tensor_OP().addAxis(imageEmbedding, posEmbd, imageEmbedding, posEmbd.channel * posEmbd.width);
    	
    	timeEmbd.forward(tc);
    	
    	if(lockedhead || network.RUN_MODEL != RunModel.TRAIN) {
    		labelEmbd.forward(label);
    	}
    	
    	Tensor x = imageEmbedding;
    	
    	Tensor t = timeEmbd.getOutput();
    	
    	Tensor cond = labelEmbd.getOutput();
    	
     	baseKernel.concat_channel_forward(cond, x, cat_x, input.number, maxContextLen, hw, 1, hiddenSize);
     	
        Tensor e_x = cat_x;
        for (int i = 0; i < NUM_F; i++) {
            FluxDiTBlock block = encoders.get(i);
            block.forward(e_x, t, cos, sin);
            e_x = block.getOutput();
        }

        Tensor h_x = e_x;
        if(!uncond) {
	        for (int i = 0; i < NUM_G; i++) {
	            FluxDiTBlock block = mids.get(i);
	            block.forward(h_x, t, cos, sin);
	            h_x = block.getOutput();
	        }
        }else {
        	h_x = mids.get(NUM_G - 1).getOutput();
        }

        if(uncond){
			fusion.forward_uncond(h_x, e_x);
		}else {
			if(lockedhead) {
				fusion.forward(h_x, e_x);
			}else {
				fusion.forward_same(h_x, e_x);
			}
		}
        
        e_x = fusion.getOutput();
        for (int i = 0; i < NUM_H; i++) {
            FluxDiTBlock block = decoders.get(i);
            block.forward(e_x, t, cos, sin);
            e_x = block.getOutput();
        }

		projectSelfCondition(e_x);
    	
		if(!lockedhead) {
			Tensor_OP().getByChannel(e_x, img_x, new int[] {input.number, maxContextLen + hw, 1, hiddenSize}, maxContextLen, hw);

	    	finalLayer.forward(img_x, t);

	    	/**
	    	 * unpatchify
	    	 * x: (N, T, patch_size**2 * C)
	         * imgs: (N, C, H, W)
	    	 */
	    	if(xShape == null) {
	    		int h = height/patchSize;
	        	int w = width/patchSize;
	        	xShape = new int[] {number, h, w, patchSize, patchSize, oChannel};
	        	yShape = new int[] {number, oChannel, h, patchSize, w, patchSize};
	    	}
	    	Tensor_OP().permute(finalLayer.getOutput(), this.output, xShape, yShape, new int[] {0, 5, 1, 3, 2, 4});
		}
    	
    }
    
    @Override
    public Tensor getOutput() {
        // TODO Auto-generated method stub
        return output;
    }

    private void addSelfConditionGradient(Tensor stateGradient) {
        Tensor_OP().getByChannel_add_back(stateGradient, z_mlp.diff,
                new int[] {input.number, maxContextLen + hw, 1, hiddenSize}, maxContextLen, hw);
    }

    private void backInputProjection() {
        conditionEmbd.back(img_x);
        patchEmbd.back(img_x);
    }

    @Override
    public void diff() {

    }
    
    public void diff(Tensor cos, Tensor sin) {
        // TODO Auto-generated method stub
    	/**
    	 * unpatchify back
    	 */
    	Tensor_OP().permute(delta, finalLayer.getOutput(), yShape, xShape, new int[] {0, 2, 4, 3, 5, 1});
    	
    	finalLayer.back(finalLayer.getOutput(), dtc);

    	Tensor dy = d_o;
    	dy.clearGPU();

    	Tensor_OP().getByChannel_back(dy, finalLayer.diff, new int[] {input.number, maxContextLen + hw, 1, hiddenSize}, maxContextLen, hw);

    	/**
    	 * decoder backward
    	 */
		addSelfConditionGradient(dy);
        for (int i = NUM_H - 1; i >= 0; i--) {
            FluxDiTBlock block = decoders.get(i);
            block.back(dy, dtc, cos, sin);
            dy = block.diff;
        }

        fusion.back(dy, dencoder);
        Tensor dh = fusion.diff;
        for (int i = NUM_G - 1; i >= 0; i--) {
            FluxDiTBlock block = mids.get(i);
            block.back(dh, dtc, cos, sin);
            dh = block.diff;
        }

        Tensor_OP().add(dencoder, dh, dh);
        dy = dh;
        for (int i = NUM_F - 1; i >= 0; i--) {
            FluxDiTBlock block = encoders.get(i);
            block.back(dy, dtc, cos, sin);
            dy = block.diff;
        }
    	
    	baseKernel.concat_channel_backward(dy, labelEmbd.getOutput(), img_x,
                input.number, maxContextLen, hw, 1, hiddenSize);

     	labelEmbd.back(labelEmbd.getOutput());
     	
     	timeEmbd.back(dtc);

        backInputProjection();
     	
    }
    
    @Override
    public void forward() {
        // TODO Auto-generated method stub
        /**
         * 设置输入
         */
        this.setInput();
        /**
         * 参数初始化
         */
        this.init();
        /**
         * 计算输出
         */
        this.output();
    }

    @Override
    public void back() {
        // TODO Auto-generated method stub
        this.initBack();
        /**
         * 设置梯度
         */
        this.setDelta();
        /**
         * 计算梯度
         */
        this.diff();
        if (this.network.GRADIENT_CHECK) {
            this.gradientCheck();
        }
    }

    @Override
    public void forward(Tensor input) {
        // TODO Auto-generated method stub
        /**
         * 设置输入
         */
        this.setInput(input);
        /**
         * 参数初始化
         */
        this.init();
        /**
         * 计算输出
         */
        this.output();
    }
    
    /**
     * @param input
     * @param tc time cond
     * @param text
     */
    public void forward(Tensor input,Tensor tc,Tensor text, Tensor cos, Tensor sin, boolean lookedhead) {
        // TODO Auto-generated method stub
        /**
         * 设置输入
         */
        this.setInput(input);
        /**
         * 参数初始化
         */
        this.init(input);
        /**
         * 计算输出
         */
        this.output(tc, text, cos, sin, lookedhead);
    }

    public void forwardDinoForcing(Tensor input, Tensor tc, Tensor text, Tensor selfCondition,
            Tensor cos, Tensor sin) {
        this.selfCondition = selfCondition;
        this.forward(input, tc, text, cos, sin, false);
    }

    public void forwardDinoForcingLookahead(Tensor input, Tensor tc, Tensor text, Tensor zeroSelfCondition, Tensor cos, Tensor sin) {
    	this.selfCondition = zeroSelfCondition;
        this.forward(input, tc, text, cos, sin, true);
    }
    
    /**
     * @param input
     * @param tc time cond
     * @param text
     */
    public void forward(Tensor input,Tensor tc,Tensor text, Tensor cos, Tensor sin, Tensor idskeep) {
        // TODO Auto-generated method stub

    }

    @Override
    public void back(Tensor delta) {
        // TODO Auto-generated method stub
        this.initBack();
        /**
         * 设置梯度
         */
        this.setDelta(delta);
        /**
         * 计算梯度
         */
        this.diff();
        if (this.network.GRADIENT_CHECK) {
            this.gradientCheck();
        }
    }
    
    public void back(Tensor delta,Tensor cos,Tensor sin) {
        // TODO Auto-generated method stub
        this.initBack();
        /**
         * 设置梯度
         */
        this.setDelta(delta);
        /**
         * 计算梯度
         */
        this.diff(cos, sin);
    }
    
    public void back(Tensor delta, Tensor cos, Tensor sin, Tensor idskeep) {
        // TODO Auto-generated method stub

    }
    
    @Override
    public void update() {
        patchEmbd.update();
        conditionEmbd.update();

    	timeEmbd.update();
    	
    	labelEmbd.update();
    	
        updateBlocks(encoders);
        updateBlocks(mids);
        fusion.update();
        updateBlocks(decoders);
    	
    	z_mlp.update();
    	
    	finalLayer.update();
    }

    private void updateBlocks(List<FluxDiTBlock> blockList) {
        for (FluxDiTBlock block : blockList) {
            block.update();
        }
    }

    @Override
    public void showDiff() {
        // TODO Auto-generated method stub
    }

    @Override
    public LayerType getLayerType() {
        // TODO Auto-generated method stub
        return LayerType.mlp;
    }

    @Override
    public float[][][][] output(float[][][][] input) {
        // TODO Auto-generated method stub
        return null;
    }

    @Override
    public void initCache() {
        // TODO Auto-generated method stub
    }

    @Override
    public void backTemp() {
        // TODO Auto-generated method stub
    }

    public void saveModel(RandomAccessFile outputStream) throws IOException {
        patchEmbd.saveModel(outputStream);
        conditionEmbd.saveModel(outputStream);

    	timeEmbd.saveModel(outputStream);

    	labelEmbd.saveModel(outputStream);
    	
        saveBlocks(encoders, outputStream);
        saveBlocks(mids, outputStream);
        fusion.saveModel(outputStream);
        saveBlocks(decoders, outputStream);
    	
    	z_mlp.saveModel(outputStream);
    	
    	finalLayer.saveModel(outputStream);
    }

    private void saveBlocks(List<FluxDiTBlock> blockList, RandomAccessFile outputStream)
            throws IOException {
        for (FluxDiTBlock block : blockList) {
            block.saveModel(outputStream);
        }
    }

    public void loadModel(RandomAccessFile inputStream) throws IOException {
        patchEmbd.loadModel(inputStream);
        conditionEmbd.loadModel(inputStream);

    	timeEmbd.loadModel(inputStream);
    	
    	labelEmbd.loadModel(inputStream);
    	
        loadBlocks(encoders, inputStream);
        loadBlocks(mids, inputStream);
        fusion.loadModel(inputStream);
        loadBlocks(decoders, inputStream);
    	
    	z_mlp.loadModel(inputStream);
    	
    	finalLayer.loadModel(inputStream);
    }

    private void loadBlocks(List<FluxDiTBlock> blockList, RandomAccessFile inputStream)
            throws IOException {
        for (FluxDiTBlock block : blockList) {
            block.loadModel(inputStream);
        }
    }

    @Override
    public void accGrad(float scale) {
        patchEmbd.accGrad(scale);
        conditionEmbd.accGrad(scale);

    	timeEmbd.accGrad(scale);

    	labelEmbd.accGrad(scale);
    	
        accGradBlocks(encoders, scale);
        accGradBlocks(mids, scale);
        fusion.accGrad(scale);
        accGradBlocks(decoders, scale);
    	
    	z_mlp.accGrad(scale);
    	
    	finalLayer.accGrad(scale);
    }

    private void accGradBlocks(List<FluxDiTBlock> blockList, float scale) {
        for (FluxDiTBlock block : blockList) {
            block.accGrad(scale);
        }
    }
    
    public Tensor getZ() {
    	return z_mlp.getOutput();
    }
    
    public void setZGrad(Tensor delta) {
    	z_mlp.back(delta);
    }

    public void mixTeacherCondition(Tensor predicted, Tensor teacher, Tensor sampleMask,
            Tensor output, float teacherProb) {
        int sampleSize = hw * z_dim;
        if (predicted.dataLength != input.number * sampleSize || sampleMask.dataLength != input.number) {
            throw new IllegalArgumentException("Invalid DINO condition or replacement-mask shape.");
        }
        dinoForcingKernel.sampleReplace(predicted, teacher, sampleMask, output, sampleSize,
                teacherProb);
    }

}

