package com.omega.engine.nn.layer.dit.minisora;

/** Immutable MiniSora DiT configuration. */
public final class MiniSoraConfig {
    public final int inChannels;
    public final int latentHeight;
    public final int latentWidth;
    public final int maxFrames;
    public final int patchSize;
    public final int hiddenSize;
    public final int textDepth;
    public final int depth;
    public final int heads;
    public final int textDim;
    public final int textTokens;
    public final float mlpRatio;
    public final float ropeTheta;

    public MiniSoraConfig(int inChannels, int latentHeight, int latentWidth,
                          int maxFrames, int patchSize, int hiddenSize, int depth,
                          int heads, int textDim, int textTokens, float mlpRatio,
                          float ropeTheta) {
        this(inChannels, latentHeight, latentWidth, maxFrames, patchSize,
                hiddenSize, 2, depth, heads, textDim, textTokens, mlpRatio,
                ropeTheta);
    }

    public MiniSoraConfig(int inChannels, int latentHeight, int latentWidth,
                          int maxFrames, int patchSize, int hiddenSize,
                          int textDepth, int depth, int heads, int textDim,
                          int textTokens, float mlpRatio, float ropeTheta) {
        if (hiddenSize % heads != 0 || latentHeight % patchSize != 0
                || latentWidth % patchSize != 0
                || ((hiddenSize / heads) & 1) != 0
                || textDepth < 0 || depth <= 0) {
            throw new IllegalArgumentException("Invalid MiniSora model dimensions.");
        }
        this.inChannels = inChannels;
        this.latentHeight = latentHeight;
        this.latentWidth = latentWidth;
        this.maxFrames = maxFrames;
        this.patchSize = patchSize;
        this.hiddenSize = hiddenSize;
        this.textDepth = textDepth;
        this.depth = depth;
        this.heads = heads;
        this.textDim = textDim;
        this.textTokens = textTokens;
        this.mlpRatio = mlpRatio;
        this.ropeTheta = ropeTheta;
    }

    public static MiniSoraConfig tiny(int textTokens) {
        return standard(256, 6, 4, textTokens);
    }

    public static MiniSoraConfig small(int textTokens) {
        return standard(384, 8, 6, textTokens);
    }

    public static MiniSoraConfig base(int textTokens) {
        return standard(768, 12, 12, textTokens);
    }

    /** LTX-Video latent layout for 33-frame 256x256 clips: [128,5,8,8]. */
    public static MiniSoraConfig ltxBase(int textTokens) {
        return new MiniSoraConfig(128, 8, 8, 5, 1, 768, 2, 14, 12,
                1024, textTokens, 4.0f, 10000.0f);
    }

    /** LTX-Video latent layout for 48-frame 256x256 clips: [128,6,8,8]. */
    public static MiniSoraConfig ltxBase48(int textTokens) {
        return new MiniSoraConfig(128, 8, 8, 6, 1, 768, 2, 12, 12,
                1024, textTokens, 4.0f, 10000.0f);
    }

    /** LTX-Video latent layout for 49-frame 256x256 clips: [128,7,8,8]. */
    public static MiniSoraConfig ltxBase49(int textTokens) {
        return new MiniSoraConfig(128, 8, 8, 7, 1, 768, 2, 12, 12,
                1024, textTokens, 4.0f, 10000.0f);
    }

    /** MiniDance data layout: 33 frames at 12fps -> [48,9,16,16], 576 video tokens. */
    public static MiniSoraConfig wanBase33(int textTokens) {
        return new MiniSoraConfig(48, 16, 16, 9, 2, 768, 2, 12, 12,
                1024, textTokens, 4.0f, 10000.0f);
    }

    private static MiniSoraConfig standard(int dim, int depth, int heads, int textTokens) {
        return new MiniSoraConfig(48, 16, 16, 9, 2, dim, 2, depth, heads,
                1024, textTokens, 4.0f, 10000.0f);
    }
}
