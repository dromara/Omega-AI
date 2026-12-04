package com.omega.example.dit.dataset;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;

import com.omega.common.utils.MathUtils;
import com.omega.engine.ad.op.TensorOP;
import com.omega.engine.gpu.BaseKernel;
import com.omega.engine.gpu.CUDAManager;
import com.omega.engine.gpu.GPUOP;
import com.omega.engine.nn.network.utils.ModelUtils;
import com.omega.engine.tensor.Tensor;
import com.omega.example.dit.models.ICPlanKernel;
import com.omega.example.transformer.utils.BaseTokenizer;
import com.omega.example.transformer.utils.bpe.BinDataType;
import com.omega.example.transformer.utils.tokenizers.Tokenizer;

import jcuda.runtime.JCuda;

public class LatendDataset extends BaseTokenizer {
	
	private String clipDataPath;
	private String maskDataPath;
	
	public int channel;
	public int height;
	public int width;
	public int clipEmbd;
	public int clipMaxTime;
	
    public int number = 0;
    public int count_it = 0;
    public Tokenizer tokenizer;
    public int max_len = 256;
    public int vocab_size;
    public String[] vocab;
    public Tensor testInput;
    private int batchSize = 1;
    private String dataPath;
    private RandomAccessFile file;
    private RandomAccessFile clipFile;
    private RandomAccessFile maskFile;
    private int index = 0;
    private boolean isBin = false;
    private float[] cache = null;
    private float[] clip_cache = null;
    private float[] mask_cache = null;
    private CompletableFuture<Boolean> cf;
    private BinDataType dataType = BinDataType.float32;
    private int byteUnit = 4;

    private Tensor mean;
    private Tensor logvar;
    private Tensor std;
    private Tensor z;
    
    private BaseKernel kernel;
    
	private ICPlanKernel icplan;

    public LatendDataset(String dataPath, String clipDataPath, int batchSize, int channel, int height, int width, int clipMaxTime, int clipEmbd, BinDataType dataType) {
        this.dataType = dataType;
        if (dataType == BinDataType.unint16) {
            byteUnit = 2;
        }
        this.dataPath = dataPath;
        this.clipDataPath = clipDataPath;
        this.channel = channel;
        this.height = height;
        this.width = width;
        this.clipEmbd = clipEmbd;
        this.clipMaxTime = clipMaxTime;
        this.max_len = channel * height * width;
        this.batchSize = batchSize;
        loadBinCount();
        this.count_it = (this.number + batchSize - 1) / batchSize;
        System.out.println("dataCount:" + this.number);
        System.out.println("count_it:" + this.count_it);
    }
    
    public LatendDataset(String dataPath, String clipDataPath, String maskDataPath, int batchSize, int channel, int height, int width, int clipMaxTime, int clipEmbd, BinDataType dataType) {
        this.dataType = dataType;
        if (dataType == BinDataType.unint16) {
            byteUnit = 2;
        }
        this.dataPath = dataPath;
        this.clipDataPath = clipDataPath;
        this.maskDataPath = maskDataPath;
        this.channel = channel;
        this.height = height;
        this.width = width;
        this.clipEmbd = clipEmbd;
        this.clipMaxTime = clipMaxTime;
        this.max_len = channel * height * width;
        this.batchSize = batchSize;
        loadBinCount();
        this.count_it = (this.number + batchSize - 1) / batchSize;
        System.out.println("dataCount:" + this.number);
        System.out.println("count_it:" + this.count_it);
    }
    
    public static void main(String[] args) {

    }

    public int loadBinCount() {
        try {
        	System.err.println(dataPath);
            file = new RandomAccessFile(dataPath, "r");
            long recordBytes = (long) max_len * byteUnit;
            if (recordBytes <= 0L || file.length() % recordBytes != 0L) {
                throw new IOException("Latent binary has a partial record: "
                        + dataPath + ", bytes=" + file.length()
                        + ", recordBytes=" + recordBytes);
            }
            number = (int) (file.length() / recordBytes);
            cache = new float[max_len];
            if(clipDataPath != null) {
            	clipFile = new RandomAccessFile(clipDataPath, "r");
                long expectedBytes = (long) number * clipMaxTime
                        * clipEmbd * byteUnit;
                if (clipFile.length() < expectedBytes) {
                    throw new IOException("Condition binary is shorter than latent data: "
                            + clipDataPath + ", expected=" + expectedBytes
                            + ", actual=" + clipFile.length());
                }
            	clip_cache = new float[clipMaxTime * clipEmbd];
            }
            if(maskDataPath != null) {
            	maskFile = new RandomAccessFile(maskDataPath, "r");
                long expectedBytes = (long) number * clipMaxTime * byteUnit;
                if (maskFile.length() < expectedBytes) {
                    throw new IOException("Mask binary is shorter than latent data: "
                            + maskDataPath + ", expected=" + expectedBytes
                            + ", actual=" + maskFile.length());
                }
            	mask_cache = new float[clipMaxTime];
            }
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Failed to initialize latent dataset: " + dataPath, e);
        }
        return number;
    }

    public void initBinReader() {
        try {
        	index = 0;
            file.seek(0);
            if(clipFile != null) {
            	clipFile.seek(0);
            }
            if(maskFile != null) {
            	maskFile.seek(0);
            }
            System.out.println("dataset is ready.");
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Failed to reset latent dataset readers.", e);
        }
    }

    public float[] loadData() {
        try {
            if ((index + 1) * max_len * byteUnit <= file.length()) {
                //				System.out.println(index);
                if (dataType == BinDataType.float32) {
//                    ModelUtils.readFloat(file, cache);
//                    ModelUtils.readFloat(clipFile, clip_cache);
                	 ModelUtils.readFloatArray(file, cache);
                     if (clipFile != null) {
                         ModelUtils.readFloatArray(clipFile, clip_cache);
                     }
                }
                file.seek(file.getFilePointer());
                if (clipFile != null) {
                    clipFile.seek(clipFile.getFilePointer());
                }
                index++;
            } else {
                initBinReader();
                return loadData();
            }
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Failed to read sequential latent record " + index, e);
        }
        return cache;
    }
    
    public float[] loadData(long idx) {
        try {
	        if (idx < 0 || idx >= number) {
	            throw new IndexOutOfBoundsException(
	                    "dataset index[" + idx + "] is outside [0," + number + ").");
	        }
        	long fi = idx * max_len * byteUnit;
        	long cfi = idx * clipMaxTime * clipEmbd * byteUnit;
        	long mfi = idx * clipMaxTime * byteUnit;
//            	System.err.println(fi);
        	if(fi < file.length()) {
        		file.seek(fi);
        		if(clipFile != null) {
        			clipFile.seek(cfi);
        		}
                if(maskFile != null) {
                	maskFile.seek(mfi);
                }
                if (dataType == BinDataType.float32) {
                    ModelUtils.readFloatArray(file, cache);
                    if(clipFile != null) {
                    	ModelUtils.readFloatArray(clipFile, clip_cache);
                    }
                    if(maskFile != null) {
                    	 ModelUtils.readFloatArray(maskFile, mask_cache);
                    }
                }
	        }

        } catch (Exception e) {
            throw new IllegalStateException(
                    "Failed to read latent record " + idx, e);
        }
        return cache;
    }

    public void loadData(Tensor input, Tensor label, float[] tmpInput, float[] tmpLabel, int it) {
        try {
            //			System.out.println(it);
            if (isBin && it == count_it - 2) {
                initBinReader();
            }
            if (cf != null) {
                boolean success = cf.get();
                input.hostToDevice();
                label.hostToDevice();
                input.syncHost(tmpInput);
                label.syncHost(tmpLabel);
                JCuda.cudaDeviceSynchronize();
                cf = loadAsyncData(input, label);
            } else {
                cf = loadAsyncData(input, label);
            }
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Failed to advance sequential latent/condition prefetch.", e);
        }
    }
    
    public void loadData(int[] index,Tensor input) {
    	input.hostToDevice();
        cf = loadAsyncData(index, input);
    }
    
    public void loadData(int[] index,Tensor input, Tensor label) {
    	input.hostToDevice();
        label.hostToDevice();
        cf = loadAsyncData(index, input, label);
    }
    
    public void loadData(int[] index,Tensor input, Tensor label, Tensor mask) {
    	input.hostToDevice();
        label.hostToDevice();
        mask.hostToDevice();
        cf = loadAsyncData(index, input, label, mask);
    }
    
    public void loadData(int[] index,Tensor input, Tensor label, int it) {
        try {
            //			System.out.println(it);
            if (cf != null) {
                boolean success = cf.get();
                if(success){
                	cf = null;
                	loadData(index, input, label);
                }
            } else {
                cf = loadAsyncData(index, input, label);
                boolean success = cf.get();
                if(success){
                	cf = null;
                	loadData(index, input, label);
                }
            }
//            System.out.println("load cost:"+(System.nanoTime() - start)/1e6+"ms.");
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Failed to advance latent/condition prefetch.", e);
        }
    }
    
    public void loadData(int[] index, int[] next,Tensor input, Tensor label, int it) {
        try {
            //			System.out.println(it);
        	if(it == 0) {
        		if (cf != null) {
        			cf.get();//等待数据从文件加载完毕
                }
        		cf = null;
        	}
            if (cf != null) {
                boolean success = cf.get();//等待数据从文件加载完毕
                if(success){
                	cf = null;
                	/**
                	 *  input.hostToDevice(); //把当前内存的数据加载到显存上
				     *  label.hostToDevice(); //把当前内存的数据加载到显存上
				     *  cf = loadAsyncData(index, input, label); //开启下一轮文件数据的读取
                	 */
                	loadData(next, input, label);
                }
            } else {
            	/**
            	 * 首轮数据加载
            	 */
                cf = loadAsyncData(index, input, label);
                boolean success = cf.get();
                if(success){
                	cf = null;
                	loadData(next, input, label);
                }
            }
//            System.out.println("load cost:"+(System.nanoTime() - start)/1e6+"ms.");
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Failed to advance latent/condition prefetch.", e);
        }
    }
    
    public void loadData(int[] index, int[] next,Tensor input, int it) {
        try {
            //			System.out.println(it);
        	if(it == 0) {
        		if (cf != null) {
        			cf.get();//等待数据从文件加载完毕
                }
        		cf = null;
        	}
            if (cf != null) {
                boolean success = cf.get();//等待数据从文件加载完毕
                if(success){
                	cf = null;
                	/**
                	 *  input.hostToDevice(); //把当前内存的数据加载到显存上
				     *  label.hostToDevice(); //把当前内存的数据加载到显存上
				     *  cf = loadAsyncData(index, input, label); //开启下一轮文件数据的读取
                	 */
                	loadData(next, input);
                }
            } else {
            	/**
            	 * 首轮数据加载
            	 */
                cf = loadAsyncData(index, input);
                boolean success = cf.get();
                if(success){
                	cf = null;
                	loadData(next, input);
                }
            }
//            System.out.println("load cost:"+(System.nanoTime() - start)/1e6+"ms.");
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Failed to advance latent prefetch.", e);
        }
    }
    
    public void loadData(int[] index, int[] next,Tensor input, Tensor label, Tensor mask, int it) {
        try {
            //			System.out.println(it);
        	if(it == 0) {
        		if (cf != null) {
        			cf.get();//等待数据从文件加载完毕
                }
        		cf = null;
        	}
            if (cf != null) {
                boolean success = cf.get();//等待数据从文件加载完毕
                if(success){
                	cf = null;
                	/**
                	 *  input.hostToDevice(); //把当前内存的数据加载到显存上
				     *  label.hostToDevice(); //把当前内存的数据加载到显存上
				     *  cf = loadAsyncData(index, input, label); //开启下一轮文件数据的读取
                	 */
                	loadData(next, input, label, mask);
                }
            } else {
            	/**
            	 * 首轮数据加载
            	 */
                cf = loadAsyncData(index, input, label, mask);
                boolean success = cf.get();
                if(success){
                	cf = null;
                	loadData(next, input, label, mask);
                }
            }
//            System.out.println("load cost:"+(System.nanoTime() - start)/1e6+"ms.");
        } catch (Exception e) {
            throw new IllegalStateException(
                    "Failed to advance latent/condition/mask prefetch.", e);
        }
    }
    
    public Tensor sample(TensorOP tensorOP,Tensor en_out) {
    	
    	if(z == null || z.number != en_out.number) {
    		mean = Tensor.createGPUTensor(mean, en_out.number, channel/2, en_out.height, en_out.width, true);
    		logvar = Tensor.createGPUTensor(logvar, mean.shape(), true);
    		std = Tensor.createGPUTensor(std, mean.shape(), true);
    		z = Tensor.createGPUTensor(z, mean.shape(), true);
    	}
    	
    	GPUOP.getInstance().cudaRandn(z);

    	tensorOP.getByChannel(en_out, mean, 0, channel/2);
    	tensorOP.getByChannel(en_out, logvar, channel/2, channel/2);
    	
    	tensorOP.clamp(logvar, -30, 20, logvar);
    	
    	tensorOP.mul(logvar, 0.5f, std);
    	tensorOP.exp(std, std);
    	
    	tensorOP.mul(z, std, z);
    	tensorOP.add(z, mean, z);
    	
    	return z;
    }
    
    public float[] readIdxData() throws IOException {
    	 return loadData();
    }
    
    public float[] readIdxData(int idx) throws IOException {
   	 return loadData(idx);
   }
    
    public CompletableFuture<Boolean> loadAsyncData(Tensor input, Tensor label) {
        CompletableFuture<Boolean> cf = CompletableFuture.supplyAsync(() -> {
            try {
                for (int b = 0; b < batchSize; b++) {
                    float[] onceToken = readIdxData();
                    float[] clipToken = clip_cache;
                    for (int t = 0; t < max_len; t++) {
                        formatNotHeadToIdx(b, t, max_len, onceToken, input);
                    }
                    for(int t = 0;t < clipMaxTime * clipEmbd;t++) {
                    	formatNotHeadToIdx(b, t, clipMaxTime * clipEmbd, clipToken, label);
                    }
                }
            } catch (Exception e) {
                throw new CompletionException(e);
            }
            return true;
        });
        return cf;
    }
    
    public CompletableFuture<Boolean> loadAsyncData(int[] index,Tensor input, Tensor label) {
        CompletableFuture<Boolean> cf = CompletableFuture.supplyAsync(() -> {
            try {
//            	long start = System.nanoTime();
                for (int b = 0; b < batchSize; b++) {
                	int idx = index[b];
                    float[] onceToken = readIdxData(idx);
                    float[] clipToken = clip_cache;
                    System.arraycopy(onceToken, 0, input.data, b * onceToken.length, onceToken.length);
                    System.arraycopy(clipToken, 0, label.data, b * clipToken.length, clipToken.length);
                }
//                System.out.println("load cost:"+(System.nanoTime() - start)/1e6+"ms.");
            } catch (Exception e) {
                throw new CompletionException(e);
            }
            return true;
        });
        return cf;
    }
    
    public CompletableFuture<Boolean> loadAsyncData(int[] index,Tensor input) {
        CompletableFuture<Boolean> cf = CompletableFuture.supplyAsync(() -> {
            try {
//            	long start = System.nanoTime();
                for (int b = 0; b < batchSize; b++) {
                	int idx = index[b];
                    float[] onceToken = readIdxData(idx);
                    System.arraycopy(onceToken, 0, input.data, b * onceToken.length, onceToken.length);
                }
//                System.out.println("load cost:"+(System.nanoTime() - start)/1e6+"ms.");
            } catch (Exception e) {
                throw new CompletionException(e);
            }
            return true;
        });
        return cf;
    }
    
    public CompletableFuture<Boolean> loadAsyncData(int[] index,Tensor input, Tensor label, Tensor mask) {
        CompletableFuture<Boolean> cf = CompletableFuture.supplyAsync(() -> {
            try {
//            	long start = System.nanoTime();
                for (int b = 0; b < batchSize; b++) {
                	int idx = index[b];
                    float[] onceToken = readIdxData(idx);
                    float[] clipToken = clip_cache;
                    float[] maskToken = mask_cache;
                    System.arraycopy(onceToken, 0, input.data, b * onceToken.length, onceToken.length);
                    System.arraycopy(clipToken, 0, label.data, b * clipToken.length, clipToken.length);
                    if(maskToken != null) {
                        System.arraycopy(maskToken, 0, mask.data, b * maskToken.length, maskToken.length);
                    }
                }
//                System.out.println("load cost:"+(System.nanoTime() - start)/1e6+"ms.");
            } catch (Exception e) {
                throw new CompletionException(e);
            }
            return true;
        });
        return cf;
    }

    
    public CompletableFuture<Boolean> loadAsyncData(float[] input, float[] label) {
        CompletableFuture<Boolean> cf = CompletableFuture.supplyAsync(() -> {
            try {
                for (int b = 0; b < batchSize; b++) {
                	float[] onceToken = readIdxData();
                	float[] clipToken = clip_cache;
                	for (int t = 0; t < max_len; t++) {
                		formatNotHeadToIdx(b, t, onceToken, input);
                    }
                	for(int t = 0;t < clipMaxTime * clipEmbd;t++) {
                    	formatNotHeadToIdx(b, t, clipMaxTime * clipEmbd, clipToken, label);
                    }
                }
            } catch (Exception e) {
                throw new CompletionException(e);
            }
            return true;
        });
        return cf;
    }
    
    public void formatNotHeadToIdx(int b, int t, float[] onceToken, Tensor input) {
        if (t < onceToken.length) {
            input.data[b * max_len + t] = onceToken[t];
        }
    }
    
    public void formatNotHeadToIdx(int b, int t, int max_len, float[] onceToken, Tensor input) {
        if (t < onceToken.length) {
            input.data[b * max_len + t] = onceToken[t];
        }
    }
    
    public void formatNotHeadToIdx(int b, int t, float[] onceToken, float[] input) {
        if (t < onceToken.length) {
            input[b * max_len + t] = onceToken[t];
        }
    }
    
    public void formatNotHeadToIdx(int b, int t, int max_len, float[] onceToken, float[] input) {
        if (t < onceToken.length) {
            input[b * max_len + t] = onceToken[t];
        }
    }
    
    public int[][] order() {
        // TODO Auto-generated method stub
        return MathUtils.orderInts(this.number, this.batchSize);
    }
    
    public int[][] shuffle() {
        // TODO Auto-generated method stub
        return MathUtils.randomInts(this.number, this.batchSize);
    }
    
    public void addNoise(Tensor a, Tensor b, Tensor input, Tensor noise, CUDAManager cudaManager) {
        if (kernel == null) {
            kernel = new BaseKernel(cudaManager);
        }
        kernel.add_mul(a, b, input, noise, input);
    }
    
	public void latend_norm(Tensor x,Tensor mean,Tensor std, CUDAManager cudaManager) {
		 if(icplan == null) {
			 icplan = new ICPlanKernel(cudaManager);
		 }
		 icplan.latend_norm(x, mean, std);
	}
    
	public void latend_un_norm(Tensor x,Tensor mean,Tensor std, CUDAManager cudaManager) {
		 if(icplan == null) {
			 icplan = new ICPlanKernel(cudaManager);
		 }
		 icplan.latend_un_norm(x, mean, std);
	}
	
}
