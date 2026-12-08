package com.omega.example.opensora.utils;

import java.io.RandomAccessFile;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import com.omega.common.utils.RandomUtils;
import com.omega.engine.gpu.CUDAMemoryManager;
import com.omega.engine.nn.layer.dit.minisora.MiniSoraConfig;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.nn.network.video.MiniSora;
import com.omega.engine.loss.LossType;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;
import com.omega.example.opensora.dit.test.MiniSoraWanPretrainTest;
import jcuda.driver.JCudaDriver;
import jcuda.runtime.JCuda;

/** Compare all gradients and Adam weights: batch2 versus two batch1 microbatches. */
public final class MiniSoraAccumulationGpuTest {
    private static MiniSora create() throws Exception {
        MiniSora model = new MiniSora(LossType.MSE, UpdaterType.adamw,
                new MiniSoraConfig(2,4,4,2,2,64,2,1,1,32,4,4,10000));
        model.CUDNN=true; model.CUDNN_SDPA=false; model.RUN_MODEL=RunModel.TRAIN;
        MiniSoraWanPretrainTest.configureAdam(model); model.learnRate=2e-4f; model.init();
        return model;
    }
    private static Tensor tensor(int n,int c,int h,int w,float step,float start) {
        return new Tensor(n,c,h,w,RandomUtils.order(n*c*h*w,step,start),true);
    }
    private static double compare(List<Tensor> a,List<Tensor> b,double tolerance) {
        if(a.size()!=b.size())throw new AssertionError("Parameter coverage differs");
        double max=0;
        for(int i=0;i<a.size();i++) {
            float[] x=a.get(i).syncHost(), y=b.get(i).syncHost();
            if(x.length!=y.length)throw new AssertionError("Gradient sizes differ");
            for(int j=0;j<x.length;j++) {
                double e=Math.abs(x[j]-y[j]); max=Math.max(max,e);
                if(!Float.isFinite(x[j])||!Float.isFinite(y[j])||e>tolerance)
                    throw new AssertionError("Mismatch "+i+":"+j+" error="+e);
            }
        }
        return max;
    }
    public static void main(String[] args) throws Exception {
        JCuda.setExceptionsEnabled(true);JCudaDriver.setExceptionsEnabled(true);
        Path saved=Files.createTempFile("minisora-accum-", ".model");
        try {
            MiniSora full=create();
            full.main.blocks.get(0).adaLNModulation.weight.setData(RandomUtils.order(
                    full.main.blocks.get(0).adaLNModulation.weight.dataLength,1e-6f,1e-4f));
            full.main.finalLayer.projection.weight.setData(RandomUtils.order(
                    full.main.finalLayer.projection.weight.dataLength,1e-5f,1e-4f));
            Tensor x=tensor(2,4,4,4,.002f,-.1f), time=new Tensor(2,1,1,1,new float[]{.2f,.8f},true);
            Tensor text=tensor(8,1,1,32,.001f,-.05f);
            Tensor mask=new Tensor(2,1,1,4,new float[]{1,1,0,0,1,1,1,0},true);
            Tensor target=tensor(2,4,4,4,-.001f,.03f);
            full.forward(x,time,text,mask);
            try(RandomAccessFile out=new RandomAccessFile(saved.toFile(),"rw")){full.saveModel(out);}
            MiniSora micro=create();MiniSoraEmaCheckpoint.loadWeights(micro,saved);
            MiniSoraGradientAccumulator accumulator=new MiniSoraGradientAccumulator(micro,2);
            Tensor mx=new Tensor(1,4,4,4,true), mt=new Tensor(1,1,1,1,true);
            Tensor mc=new Tensor(4,1,1,32,true), mm=new Tensor(1,1,1,4,true), my=new Tensor(1,4,4,4,true);
            double maxGrad=0,maxWeight=0;
            for(int update=0;update<2;update++) {
                Tensor prediction=full.forward(x,time,text,mask);full.loss(prediction,target);
                MiniSoraGradientAccumulator.clearCurrent(full);full.back(full.lossDiff(prediction,target));
                for(int i=0;i<2;i++) {
                    for(Tensor[] pair:new Tensor[][]{{x,mx},{time,mt},{text,mc},{mask,mm},{target,my}}) {
                        Tensor src=pair[0],dst=pair[1];
                        System.arraycopy(src.data,i*dst.dataLength,dst.data,0,dst.dataLength);dst.hostToDevice();
                    }
                    prediction=micro.forward(mx,mt,mc,mm);micro.loss(prediction,my);
                    MiniSoraGradientAccumulator.clearCurrent(micro);micro.back(micro.lossDiff(prediction,my));
                    accumulator.collect();
                }
                accumulator.finish();
                maxGrad=Math.max(maxGrad,compare(MiniSoraGradientAccumulator.gradients(full),
                        MiniSoraGradientAccumulator.gradients(micro),2e-5));
                full.clipGradNormFast(1);micro.clipGradNormFast(1);
                full.update();micro.update();JCudaDriver.cuCtxSynchronize();
                maxWeight=Math.max(maxWeight,compare(MiniSoraEMA.parameters(full),MiniSoraEMA.parameters(micro),2e-5));
                if(full.train_time!=update+1||micro.train_time!=update+1)throw new AssertionError("Adam steps differ");
            }
            System.out.println("MINISORA_ACCUMULATION_PASS all_parameters="+MiniSoraEMA.parameters(full).size()
                    +" max_gradient_error="+maxGrad+" max_Adam_weight_error="+maxWeight+" updates=2");
        }finally{Files.deleteIfExists(saved);CUDAMemoryManager.freeAll();}
    }
}
