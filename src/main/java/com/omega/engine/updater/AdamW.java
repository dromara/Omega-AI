package com.omega.engine.updater;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.Map;

import com.omega.engine.nn.layer.Layer;
import com.omega.engine.nn.layer.normalization.NormalizationLayer;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.Transformer;
import com.omega.engine.nn.network.utils.ModelUtils;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.gpu.AdamWKernel;
import com.omega.example.common.ModeLoaderlUtils;
import com.omega.example.transformer.utils.LagJsonReader;

import jcuda.Pointer;
import jcuda.Sizeof;
import jcuda.driver.CUstream;
import jcuda.runtime.cudaMemcpyKind;
import jcuda.runtime.JCuda;
import jcuda.runtime.cudaStream_t;

/**
 * Adam Updater
 *
 * @author Administrator
 */
public class AdamW extends Updater {
    /** Checkpoint IO is opt-in; existing update paths are unchanged. */
    public void saveState(RandomAccessFile out) throws IOException {
        if (kernel == null) throw new IOException("AdamW has not performed an update.");
        writeMoment(out, kernel.mw);
        writeMoment(out, kernel.vw);
        writeMoment(out, kernel.mb);
        writeMoment(out, kernel.vb);
    }

    public void loadState(Layer layer, RandomAccessFile in) throws IOException {
        if (kernel == null) {
            Tensor w = layer.weight, b = layer.bias;
            if (layer instanceof NormalizationLayer) {
                w = ((NormalizationLayer) layer).gamma;
                b = ((NormalizationLayer) layer).beta;
            }
            if (w == null) throw new IOException("Uninitialized AdamW parameter.");
            kernel = b == null
                    ? new AdamWKernel(w.dataLength, weight_decay, net.cudaManager)
                    : new AdamWKernel(w.dataLength, b.dataLength, weight_decay, net.cudaManager);
            kernel.setParams(params);
            streamt = new cudaStream_t();
            JCuda.cudaStreamCreate(streamt);
            stream = new CUstream(streamt);
        }
        readMoment(in, kernel.mw);
        readMoment(in, kernel.vw);
        readMoment(in, kernel.mb);
        readMoment(in, kernel.vb);
    }

    private static final int MOMENT_CHUNK_FLOATS = 64 * 1024;

    private static void writeMoment(RandomAccessFile out, Tensor tensor) throws IOException {
        out.writeInt(tensor == null ? -1 : tensor.dataLength);
        if (tensor != null) {
            transferMoment(out, tensor, false);
        }
    }

    private static void readMoment(RandomAccessFile in, Tensor tensor) throws IOException {
        int length = in.readInt();
        if (length != (tensor == null ? -1 : tensor.dataLength))
            throw new IOException("AdamW moment shape mismatch.");
        if (tensor != null) {
            transferMoment(in, tensor, true);
        }
    }

    // Keep optimizer state on the device and transfer bounded chunks in the existing little-endian format.
    private static void transferMoment(RandomAccessFile file, Tensor tensor, boolean restore) throws IOException {
        float[] chunk = new float[Math.min(MOMENT_CHUNK_FLOATS, tensor.dataLength)];
        for (int offset = 0; offset < tensor.dataLength; offset += chunk.length) {
            int count = Math.min(chunk.length, tensor.dataLength - offset);
            if (count != chunk.length) {
                chunk = new float[count];
            }
            Pointer device = tensor.getGpuData().withByteOffset((long) offset * Sizeof.FLOAT);
            Pointer host = Pointer.to(chunk);
            long bytes = (long) count * Sizeof.FLOAT;
            int status;
            if (restore) {
                ModelUtils.readFloatArray(file, chunk);
                status = JCuda.cudaMemcpy(device, host, bytes, cudaMemcpyKind.cudaMemcpyHostToDevice);
            } else {
                status = JCuda.cudaMemcpy(host, device, bytes, cudaMemcpyKind.cudaMemcpyDeviceToHost);
            }
            if (status != 0) {
                throw new IOException("Could not transfer AdamW checkpoint state: CUDA status " + status);
            }
            if (!restore) {
                ModelUtils.writeFloatArray(file, chunk);
            }
        }
    }

    private AdamWKernel kernel;
    private CUstream stream;
    private cudaStream_t streamt;
    private float weight_decay = 1e-4f;

    public AdamW(Network network) {
        this.net = network;
        this.weight_decay = this.net.weight_decay;
        this.params = network.updaterParams;
    }
    
    public static void main(String[] args) {
    	
    	int N = 2;
    	int W = 4;
    	
    	Transformer tf = new Transformer();
    	
    	String inputPath = "D:\\models\\w.json";
        Map<String, Object> datas = LagJsonReader.readJsonFileSmallWeight(inputPath);
        Tensor w = new Tensor(N, 1, 1, W, true);
        ModeLoaderlUtils.loadData(w, datas, "w", 2);
    	
    	String dwPath = "D:\\models\\dw.json";
        Map<String, Object> dwDatas = LagJsonReader.readJsonFileSmallWeight(dwPath);
        Tensor dw = new Tensor(N, 1, 1, W, true);
        ModeLoaderlUtils.loadData(dw, dwDatas, "dw", 2);
        
        w.showDM();
        dw.showDM();
        System.err.println("----------");
        AdamWKernel kernel = new AdamWKernel(8, 0.0f, tf.cudaManager);
        tf.weight_decay = 0.0f;
        cudaStream_t streamt = new cudaStream_t();
        JCuda.cudaStreamCreate(streamt);
        CUstream stream = new CUstream(streamt);
        
        for(int i = 0;i<100000;i++) {
        	tf.train_time++;
            kernel.updateW3(dw, w, tf, 0.0002f, stream);
            w.showDM();
        }

    }
    
    @Override
    public void update(Layer layer) {
        // TODO Auto-generated method stub
        layer.learnRate = layer.network.learnRate;
        /**
         * init
         */
        if (kernel == null) {
            if (layer.hasBias) {
                kernel = new AdamWKernel(layer.weight.dataLength, layer.bias.dataLength, weight_decay, net.cudaManager);
            } else {
                kernel = new AdamWKernel(layer.weight.dataLength, weight_decay, net.cudaManager);
            }
            streamt = new cudaStream_t();
            JCuda.cudaStreamCreate(streamt);
            stream = new CUstream(streamt);
            kernel.setParams(params);
        }

        kernel.updateW(layer.diffW, layer.weight, layer.network, layer.learnRate);
        if (layer.hasBias) {
            kernel.updateB(layer.diffB, layer.bias, layer.network, layer.learnRate);
        }
    }

    @Override
    public void updateForMatrix(Layer layer) {
        // TODO Auto-generated method stub
    }

    @Override
    public void updateForBN(NormalizationLayer layer) {
        // TODO Auto-generated method stub
        layer.learnRate = layer.network.learnRate;
        //		System.out.println(layer.learnRate);
        /**
         * init

         */
        if (kernel == null) {
            if (layer.beta != null) {
                kernel = new AdamWKernel(layer.gamma.dataLength, layer.beta.dataLength, weight_decay, net.cudaManager);
            } else {
                kernel = new AdamWKernel(layer.gamma.dataLength, weight_decay, net.cudaManager);
            }
            streamt = new cudaStream_t();
            JCuda.cudaStreamCreate(streamt);
            stream = new CUstream(streamt);
            kernel.setParams(params);
        }

        kernel.updateGamma(layer.diffGamma, layer.gamma, layer.network, layer.learnRate);
        layer.diffGamma.clearGPU(streamt);
        if (layer.beta != null) {
            kernel.updateBeta(layer.diffBeta, layer.beta, layer.network, layer.learnRate);
            layer.diffBeta.clearGPU(streamt);
        }
    }

    @Override
    public UpdaterType getUpdaterType() {
        // TODO Auto-generated method stub
        return UpdaterType.adamw;
    }

    @Override
    public void update(Layer layer, int batchSize) {
        // TODO Auto-generated method stub
        layer.learnRate = layer.network.learnRate;
        /**
         * init

         */
        if (kernel == null) {
            if (layer.hasBias) {
                kernel = new AdamWKernel(layer.weight.dataLength, layer.bias.dataLength, weight_decay, net.cudaManager);
            } else {
                kernel = new AdamWKernel(layer.weight.dataLength, weight_decay, net.cudaManager);
            }
            kernel.setParams(params);
        }
        kernel.updateW(layer.diffW, layer.weight, layer.network, layer.learnRate, batchSize);
        //		layer.diffW.clearGPU();
        //
        //		System.out.print(layer.getLayerType().toString()+layer.index+":");
        //		layer.weight.showDM();
        if (layer.hasBias) {
            kernel.updateB(layer.diffB, layer.bias, layer.network, layer.learnRate, batchSize);
            //			layer.diffB.clearGPU();
        }
    }
}

