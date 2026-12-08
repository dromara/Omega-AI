package com.omega.engine.nn.network.vae;

import java.util.LinkedHashMap;
import java.util.Map;

import com.omega.engine.nn.layer.wanvae.WanConv3DLayer;
import com.omega.engine.nn.layer.wanvae.WanDecoder3D;
import com.omega.engine.nn.layer.wanvae.WanEncoder3D;
import com.omega.engine.nn.layer.wanvae.WanVAEUtils;
import com.omega.engine.nn.layer.wanvae.kernel.WanVAEKernel;
import com.omega.engine.nn.network.Network;
import com.omega.engine.nn.network.NetworkType;
import com.omega.engine.nn.network.RunModel;
import com.omega.engine.tensor.Tensor;
import com.omega.engine.updater.UpdaterType;

/** Wan2.2 high-compression 48-channel VAE, inference only. */
public class Wan2_2_VAE extends Network {

    private static final float[] LATENT_MEAN = new float[] {
        -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f,
        0.1838f, 0.1557f, -0.1382f, 0.0542f, 0.2813f, 0.0891f,
        0.1570f, -0.0098f, 0.0375f, -0.1825f, -0.2246f, -0.1207f,
        -0.0698f, 0.5109f, 0.2665f, -0.2108f, -0.2158f, 0.2502f,
        -0.2055f, -0.0322f, 0.1109f, 0.1567f, -0.0729f, 0.0899f,
        -0.2799f, -0.1230f, -0.0313f, -0.1649f, 0.0117f, 0.0723f,
        -0.2839f, -0.2083f, -0.0520f, 0.3748f, 0.0152f, 0.1957f,
        0.1433f, -0.2944f, 0.3573f, -0.0548f, -0.1681f, -0.0667f
    };

    private static final float[] LATENT_STD = new float[] {
        0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f,
        0.4818f, 0.5013f, 0.8158f, 1.0344f, 0.5894f, 1.0901f,
        0.6885f, 0.6165f, 0.8454f, 0.4978f, 0.5759f, 0.3523f,
        0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
        0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f,
        0.6866f, 0.4093f, 0.5709f, 0.6065f, 0.6415f, 0.4944f,
        0.5726f, 1.2042f, 0.5458f, 1.6887f, 0.3971f, 1.0600f,
        0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f
    };

    public final int frames;
    public final int imageHeight;
    public final int imageWidth;
    public final int latentFrames;
    public final int latentHeight;
    public final int latentWidth;

    public final WanEncoder3D encoder;
    public final WanConv3DLayer posteriorConv;
    public final WanConv3DLayer postQuantConv;
    public final WanDecoder3D decoder;

    private final WanVAEKernel kernel;
    private final Tensor latentMean;
    private final Tensor latentStd;
    private final Map<String, Tensor> state = new LinkedHashMap<>();

    private Tensor patchified;
    private Tensor mu;
    private Tensor logvar;
    private Tensor normalized;
    private Tensor rawLatent;
    private Tensor decoded;
    private Tensor videoOutput;
    private Tensor output;
    private Tensor packedVideo;
    private Tensor packedLatent;
    private Tensor videoFramesOutput;
    private Tensor latentFramesOutput;

    public Wan2_2_VAE(int frames, int imageHeight, int imageWidth) {
        this(frames, imageHeight, imageWidth, true, true);
    }

    public Wan2_2_VAE(int frames, int imageHeight, int imageWidth, boolean withEncoder,
            boolean withDecoder) {
        if ((frames - 1) % 4 != 0 || imageHeight % 16 != 0 || imageWidth % 16 != 0) {
            throw new IllegalArgumentException(
                    "Wan2.2 VAE requires frames=1+4*k and spatial dimensions divisible by 16.");
        }
        this.frames = frames;
        this.imageHeight = imageHeight;
        this.imageWidth = imageWidth;
        this.latentFrames = 1 + (frames - 1) / 4;
        this.latentHeight = imageHeight / 16;
        this.latentWidth = imageWidth / 16;
        this.CUDNN = true;
        this.RUN_MODEL = RunModel.TEST;
        this.updater = UpdaterType.none;
        this.kernel = new WanVAEKernel(cudaManager);
        this.latentMean = new Tensor(1, 1, 1, 48, LATENT_MEAN.clone(), true);
        this.latentStd = new Tensor(1, 1, 1, 48, LATENT_STD.clone(), true);

        if (withEncoder) {
            encoder = new WanEncoder3D(frames, imageHeight / 2, imageWidth / 2, this);
            posteriorConv = WanConv3DLayer.pointwise(96, 96, latentFrames, latentHeight,
                    latentWidth, this);
            encoder.registerState(state, "encoder");
            posteriorConv.registerState(state, "conv1");
        } else {
            encoder = null;
            posteriorConv = null;
        }
        if (withDecoder) {
            postQuantConv = WanConv3DLayer.pointwise(48, 48, latentFrames, latentHeight,
                    latentWidth, this);
            decoder = new WanDecoder3D(latentFrames, latentHeight, latentWidth, this);
            postQuantConv.registerState(state, "conv2");
            decoder.registerState(state, "decoder");
        } else {
            postQuantConv = null;
            decoder = null;
        }
    }

    public static Wan2_2_VAE encoderOnly(int frames, int height, int width) {
        return new Wan2_2_VAE(frames, height, width, true, false);
    }

    public static Wan2_2_VAE decoderOnly(int frames, int height, int width) {
        return new Wan2_2_VAE(frames, height, width, false, true);
    }

    /** Official Wan2.2 channel statistics, copied so callers cannot change the VAE. */
    public static float[] latentMeanValues() { return LATENT_MEAN.clone(); }
    public static float[] latentStdValues() { return LATENT_STD.clone(); }

    public Map<String, Tensor> stateDict() {
        return state;
    }

    public WanPosterior encodePosterior(Tensor video) {
        requireEncoder();
        validateVideo(video);
        setInputData(video);
        patchified = WanVAEUtils.cache("io_patchified", video.number, 12 * frames,
                imageHeight / 2, imageWidth / 2);
        kernel.patchify2x2(video, patchified, 3, frames, imageHeight, imageWidth);
        Tensor encoded = encoder.forward(patchified);
        WanVAEUtils.release(patchified);
        Tensor posteriorOutput = WanVAEUtils.cache("io_posterior", encoded.number,
                posteriorConv.oChannel * posteriorConv.outDepth,
                posteriorConv.oHeight, posteriorConv.oWidth);
        posteriorConv.forward(encoded, posteriorOutput);
        encoder.releaseOutput();
        mu = WanVAEUtils.reuse(mu, video.number, 48 * latentFrames, latentHeight,
                latentWidth);
        logvar = WanVAEUtils.reuse(logvar, mu.shape());
        kernel.splitPosterior(posteriorOutput, mu, logvar, 48, latentFrames,
                latentHeight, latentWidth);
        posteriorConv.releaseOutput();
        return new WanPosterior(mu, logvar);
    }

    public Tensor encode(Tensor video) {
        WanPosterior posterior = encodePosterior(video);
        normalized = WanVAEUtils.reuse(normalized, posterior.mu.shape());
        kernel.normalize(posterior.mu, latentMean, latentStd, normalized, 48, latentFrames,
                latentHeight, latentWidth);
        output = normalized;
        return normalized;
    }

    /**
     * Encodes frame-major video data shaped [B*T, 3, H, W] and returns
     * frame-major latents shaped [B*Tz, 48, Hz, Wz].
     */
    public Tensor encodeFrames(Tensor videoFrames) {
        requireEncoder();
        if (videoFrames.number % frames != 0 || videoFrames.channel != 3
                || videoFrames.height != imageHeight || videoFrames.width != imageWidth) {
            throw new IllegalArgumentException("Wan video frames must be [B*" + frames
                    + ",3," + imageHeight + "," + imageWidth + "], actual="
                    + videoFrames.shape());
        }
        int batch = videoFrames.number / frames;
        packedVideo = WanVAEUtils.cache("io_packed_video", batch, 3 * frames,
                imageHeight, imageWidth);
        kernel.btchwToNcthw(videoFrames, packedVideo, batch, 3, frames, imageHeight,
                imageWidth);
        Tensor latent = encode(packedVideo);
        WanVAEUtils.release(packedVideo);
        latentFramesOutput = WanVAEUtils.reuse(latentFramesOutput,
                batch * latentFrames, 48, latentHeight, latentWidth);
        kernel.ncthwToBtchw(latent, latentFramesOutput, 48, latentFrames, latentHeight,
                latentWidth);
        output = latentFramesOutput;
        return latentFramesOutput;
    }

    public Tensor decode(Tensor latent) {
        validateLatent(latent);
        rawLatent = WanVAEUtils.cache("io_raw_latent", latent.shape());
        kernel.denormalize(latent, latentMean, latentStd, rawLatent, 48, latentFrames,
                latentHeight, latentWidth);
        Tensor value = decodeRaw(rawLatent);
        WanVAEUtils.release(rawLatent);
        return value;
    }

    /**
     * Decodes frame-major latents shaped [B*Tz, 48, Hz, Wz] and returns
     * frame-major video data shaped [B*T, 3, H, W].
     */
    public Tensor decodeFrames(Tensor latentFramesInput) {
        requireDecoder();
        if (latentFramesInput.number % latentFrames != 0
                || latentFramesInput.channel != 48
                || latentFramesInput.height != latentHeight
                || latentFramesInput.width != latentWidth) {
            throw new IllegalArgumentException("Wan latent frames must be [B*"
                    + latentFrames + ",48," + latentHeight + "," + latentWidth
                    + "], actual=" + latentFramesInput.shape());
        }
        int batch = latentFramesInput.number / latentFrames;
        packedLatent = WanVAEUtils.cache("io_packed_latent", batch,
                48 * latentFrames, latentHeight, latentWidth);
        kernel.btchwToNcthw(latentFramesInput, packedLatent, batch, 48, latentFrames,
                latentHeight, latentWidth);
        Tensor video = decode(packedLatent);
        WanVAEUtils.release(packedLatent);
        videoFramesOutput = WanVAEUtils.reuse(videoFramesOutput, batch * frames, 3,
                imageHeight, imageWidth);
        kernel.ncthwToBtchw(video, videoFramesOutput, 3, frames, imageHeight, imageWidth);
        output = videoFramesOutput;
        return videoFramesOutput;
    }

    public Tensor decodeRaw(Tensor latent) {
        requireDecoder();
        validateLatent(latent);
        setInputData(latent);
        Tensor postQuantOutput = WanVAEUtils.cache("io_post_quant", latent.number,
                postQuantConv.oChannel * postQuantConv.outDepth,
                postQuantConv.oHeight, postQuantConv.oWidth);
        postQuantConv.forward(latent, postQuantOutput);
        Tensor value = decoder.forward(postQuantOutput);
        postQuantConv.releaseOutput();
        decoded = WanVAEUtils.cache("io_decoded", latent.number, 3 * frames,
                imageHeight, imageWidth);
        kernel.unpatchify2x2(value, decoded, 3, frames, imageHeight / 2,
                imageWidth / 2);
        decoder.releaseOutput();
        videoOutput = WanVAEUtils.reuse(videoOutput, decoded.shape());
        kernel.clamp(decoded, videoOutput, -1.0f, 1.0f);
        WanVAEUtils.release(decoded);
        output = videoOutput;
        return videoOutput;
    }

    private void validateVideo(Tensor video) {
        if (video.channel != 3 * frames || video.height != imageHeight
                || video.width != imageWidth) {
            throw new IllegalArgumentException("Wan video must be [B," + (3 * frames) + ","
                    + imageHeight + "," + imageWidth + "], actual=" + video.shape());
        }
    }

    private void validateLatent(Tensor latent) {
        if (latent.channel != 48 * latentFrames || latent.height != latentHeight
                || latent.width != latentWidth) {
            throw new IllegalArgumentException("Wan latent must be [B,"
                    + (48 * latentFrames) + "," + latentHeight + "," + latentWidth
                    + "], actual=" + latent.shape());
        }
    }

    private void requireEncoder() {
        if (encoder == null) throw new IllegalStateException("Wan VAE encoder is not loaded.");
    }

    private void requireDecoder() {
        if (decoder == null) throw new IllegalStateException("Wan VAE decoder is not loaded.");
    }

    @Override
    public void init() {
        layerCount = 0;
        setChannel(3 * frames);
        setHeight(imageHeight);
        setWidth(imageWidth);
        oChannel = 3 * frames;
        oHeight = imageHeight;
        oWidth = imageWidth;
    }

    @Override
    public Tensor predict(Tensor input) {
        RUN_MODEL = RunModel.TEST;
        return forward(input);
    }

    @Override
    public Tensor forward(Tensor input) {
        requireEncoder();
        requireDecoder();
        Tensor latent = encode(input);
        Tensor value = decode(latent);
        return value;
    }

    @Override
    public Tensor getOutput() {
        return output;
    }

    @Override public NetworkType getNetworkType() { return NetworkType.SD_VAE; }
    @Override public void back(Tensor lossDiff) { }
    @Override public Tensor loss(Tensor output, Tensor label) { return null; }
    @Override public Tensor lossDiff(Tensor output, Tensor label) { return null; }
    @Override public Tensor loss(Tensor output, Tensor label, Tensor loss) { return null; }
    @Override public Tensor lossDiff(Tensor output, Tensor label, Tensor diff) { return null; }
    @Override public void clearGrad() { }
    @Override public void putParamters() { }
    @Override public void putParamterGrads() { }

    public static class WanPosterior {
        public final Tensor mu;
        public final Tensor logvar;

        public WanPosterior(Tensor mu, Tensor logvar) {
            this.mu = mu;
            this.logvar = logvar;
        }
    }
}
