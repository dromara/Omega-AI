package com.omega.engine.nn.layer.wanvae.kernel;

import static jcuda.driver.JCudaDriver.cuLaunchKernel;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.HashMap;
import java.util.Map;

import com.omega.common.lib.LibPaths;
import com.omega.engine.gpu.CUDAKernel;
import com.omega.engine.gpu.CUDAManager;
import com.omega.engine.tensor.Tensor;

import jcuda.Pointer;
import jcuda.driver.CUfunction;

public class WanVAEKernel extends CUDAKernel {

    private static final int THREADS = 256;
    private static boolean sourceInstalled;
    private final Map<String, CUfunction> functions = new HashMap<>();

    public WanVAEKernel(CUDAManager cudaManager) {
        super(cudaManager);
        installCudaSource();
    }

    private static synchronized void installCudaSource() {
        if (sourceInstalled) return;
        Path destination = Paths.get(LibPaths.getLibPath(), "wan_vae.cu");
        try (InputStream input = WanVAEKernel.class.getResourceAsStream("/cu/wan_vae.cu")) {
            if (input == null) {
                throw new IOException("Classpath resource /cu/wan_vae.cu was not found.");
            }
            Files.createDirectories(destination.getParent());
            Files.copy(input, destination, StandardCopyOption.REPLACE_EXISTING);
            sourceInstalled = true;
        } catch (IOException e) {
            throw new RuntimeException("Unable to install Wan VAE CUDA source at "
                    + destination, e);
        }
    }

    private CUfunction function(String name) {
        CUfunction result = functions.get(name);
        if (result == null) {
            try {
                result = getCudaManager().getLocalFunctionByModule("wan_vae.cu", name);
                functions.put(name, result);
            } catch (Exception e) {
                throw new RuntimeException("Unable to load Wan VAE CUDA function: " + name, e);
            }
        }
        return result;
    }

    private int blocks(long size) {
        return (int)Math.min(65535L, (size + THREADS - 1L) / THREADS);
    }

    private void launch1d(String name, long size, Pointer parameters) {
        cuLaunchKernel(function(name), blocks(size), 1, 1, THREADS, 1, 1, 0, null,
                parameters, null);
    }

    public void patchify2x2(Tensor x, Tensor y, int c, int t, int h, int w) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(y.getGpuData()),
                Pointer.to(new int[] {x.number}), Pointer.to(new int[] {c}),
                Pointer.to(new int[] {t}), Pointer.to(new int[] {h}),
                Pointer.to(new int[] {w}));
        launch1d("wan_patchify_2x2", y.dataLength, p);
    }

    public void unpatchify2x2(Tensor x, Tensor y, int c, int t, int h, int w) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(y.getGpuData()),
                Pointer.to(new int[] {x.number}), Pointer.to(new int[] {c}),
                Pointer.to(new int[] {t}), Pointer.to(new int[] {h}),
                Pointer.to(new int[] {w}));
        launch1d("wan_unpatchify_2x2", y.dataLength, p);
    }

    public void rmsNorm(Tensor x, Tensor gamma, Tensor y, int c, int t, int h, int w) {
        int vectors = x.number * t * h * w;
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(gamma.getGpuData()),
                Pointer.to(y.getGpuData()), Pointer.to(new int[] {c}),
                Pointer.to(new int[] {t}), Pointer.to(new int[] {h}),
                Pointer.to(new int[] {w}));
        cuLaunchKernel(function("wan_rms_norm_ncthw"), vectors, 1, 1, THREADS, 1, 1,
                THREADS * Float.BYTES, null, p, null);
    }

    public void ncthwToBtchw(Tensor x, Tensor y, int c, int t, int h, int w) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(y.getGpuData()),
                Pointer.to(new int[] {x.number}), Pointer.to(new int[] {c}),
                Pointer.to(new int[] {t}), Pointer.to(new int[] {h}),
                Pointer.to(new int[] {w}));
        launch1d("wan_ncthw_to_btchw", x.dataLength, p);
    }

    public void btchwToNcthw(Tensor x, Tensor y, int n, int c, int t, int h, int w) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(y.getGpuData()),
                Pointer.to(new int[] {n}), Pointer.to(new int[] {c}),
                Pointer.to(new int[] {t}), Pointer.to(new int[] {h}),
                Pointer.to(new int[] {w}));
        launch1d("wan_btchw_to_ncthw", x.dataLength, p);
    }

    public void splitQKV(Tensor qkv, Tensor q, Tensor k, Tensor v, int c, int h, int w) {
        Pointer p = Pointer.to(Pointer.to(qkv.getGpuData()), Pointer.to(q.getGpuData()),
                Pointer.to(k.getGpuData()), Pointer.to(v.getGpuData()),
                Pointer.to(new int[] {qkv.number}), Pointer.to(new int[] {c}),
                Pointer.to(new int[] {h}), Pointer.to(new int[] {w}));
        launch1d("wan_qkv_to_btsc", q.dataLength, p);
    }

    public void btscToBtchw(Tensor x, Tensor y, int c, int h, int w) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(y.getGpuData()),
                Pointer.to(new int[] {x.number}), Pointer.to(new int[] {c}),
                Pointer.to(new int[] {h}), Pointer.to(new int[] {w}));
        launch1d("wan_btsc_to_btchw", x.dataLength, p);
    }

    public void spatialNearest2x(Tensor x, Tensor y, int c, int h, int w) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(y.getGpuData()),
                Pointer.to(new int[] {x.number}), Pointer.to(new int[] {c}),
                Pointer.to(new int[] {h}), Pointer.to(new int[] {w}));
        launch1d("wan_spatial_nearest_2x", y.dataLength, p);
    }

    public void zeroFirstFrame(Tensor x, Tensor y, int c, int t, int h, int w) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(y.getGpuData()),
                Pointer.to(new int[] {x.number}), Pointer.to(new int[] {c}),
                Pointer.to(new int[] {t}), Pointer.to(new int[] {h}),
                Pointer.to(new int[] {w}));
        launch1d("wan_zero_first_frame", x.dataLength, p);
    }

    public void timeDownsampleSpecial(Tensor x, Tensor conv, Tensor y, int c, int t,
            int h, int w) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(conv.getGpuData()),
                Pointer.to(y.getGpuData()), Pointer.to(new int[] {x.number}),
                Pointer.to(new int[] {c}), Pointer.to(new int[] {t}),
                Pointer.to(new int[] {h}), Pointer.to(new int[] {w}));
        launch1d("wan_time_downsample_special", y.dataLength, p);
    }

    public void timeUpsampleSpecial(Tensor x, Tensor conv, Tensor y, int c, int t,
            int h, int w) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(conv.getGpuData()),
                Pointer.to(y.getGpuData()), Pointer.to(new int[] {x.number}),
                Pointer.to(new int[] {c}), Pointer.to(new int[] {t}),
                Pointer.to(new int[] {h}), Pointer.to(new int[] {w}));
        launch1d("wan_time_upsample_special", y.dataLength, p);
    }

    public void avgDown3d(Tensor x, Tensor y, int ic, int oc, int t, int h, int w,
            int factorT, int factorS) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(y.getGpuData()),
                Pointer.to(new int[] {x.number}), Pointer.to(new int[] {ic}),
                Pointer.to(new int[] {oc}), Pointer.to(new int[] {t}),
                Pointer.to(new int[] {h}), Pointer.to(new int[] {w}),
                Pointer.to(new int[] {factorT}), Pointer.to(new int[] {factorS}));
        launch1d("wan_avg_down_3d", y.dataLength, p);
    }

    public void dupUp3d(Tensor x, Tensor y, int ic, int oc, int t, int h, int w,
            int factorT, int factorS) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(y.getGpuData()),
                Pointer.to(new int[] {x.number}), Pointer.to(new int[] {ic}),
                Pointer.to(new int[] {oc}), Pointer.to(new int[] {t}),
                Pointer.to(new int[] {h}), Pointer.to(new int[] {w}),
                Pointer.to(new int[] {factorT}), Pointer.to(new int[] {factorS}));
        launch1d("wan_dup_up_3d", y.dataLength, p);
    }

    public void splitPosterior(Tensor x, Tensor mu, Tensor logvar, int c, int t, int h,
            int w) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(mu.getGpuData()),
                Pointer.to(logvar.getGpuData()), Pointer.to(new int[] {x.number}),
                Pointer.to(new int[] {c}), Pointer.to(new int[] {t}),
                Pointer.to(new int[] {h}), Pointer.to(new int[] {w}));
        launch1d("wan_split_posterior", mu.dataLength, p);
    }

    private void latentAffine(String function, Tensor x, Tensor mean, Tensor std, Tensor y,
            int c, int t, int h, int w) {
        int gridX = blocks((long)c * t * h * w);
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(mean.getGpuData()),
                Pointer.to(std.getGpuData()), Pointer.to(y.getGpuData()),
                Pointer.to(new int[] {c}), Pointer.to(new int[] {t}),
                Pointer.to(new int[] {h}), Pointer.to(new int[] {w}));
        cuLaunchKernel(function(function), gridX, x.number, 1, THREADS, 1, 1, 0, null, p,
                null);
    }

    public void normalize(Tensor x, Tensor mean, Tensor std, Tensor y, int c, int t, int h,
            int w) {
        latentAffine("wan_normalize_latent", x, mean, std, y, c, t, h, w);
    }

    public void denormalize(Tensor x, Tensor mean, Tensor std, Tensor y, int c, int t,
            int h, int w) {
        latentAffine("wan_denormalize_latent", x, mean, std, y, c, t, h, w);
    }

    public void clamp(Tensor x, Tensor y, float min, float max) {
        Pointer p = Pointer.to(Pointer.to(x.getGpuData()), Pointer.to(y.getGpuData()),
                Pointer.to(new long[] {x.dataLength}), Pointer.to(new float[] {min}),
                Pointer.to(new float[] {max}));
        launch1d("wan_clamp", x.dataLength, p);
    }
}
