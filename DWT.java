import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.awt.color.ColorSpace;
import java.awt.image.ColorConvertOp;
import java.awt.Graphics2D;
import java.io.File;
import java.io.IOException;
import java.util.Arrays;

public class DWT {

    // ------------------------ ENTRY POINT ------------------------
    // Usage:
    //   Embed:   java DwtWatermark embed <cover.png> <watermark.png> <out_watermarked.png> <alpha>
    //   Extract: java DwtWatermark extract <original_cover.png> <watermarked.png> <out_extracted.png> <alpha>
    //
    // Typical alpha = 0.02 ~ 0.10 (start with 0.05)
    public static void main(String[] args) throws Exception {
        if (args.length < 5) {
            System.out.println("Usage:\n" +
                "  Embed:   java DWT embed <cover.png> <watermark.png> <out_watermarked.png> <alpha>\n" +
                "  Extract: java DWT extract <original_cover.png> <watermarked.png> <out_extracted.png> <alpha>");
            return;
        }

        String mode = args[0].toLowerCase();
        double alpha = Double.parseDouble(args[4]);

        switch (mode) {
            case "embed": {
                String coverPath = args[1];
                String wmPath = args[2];
                String outPath = args[3];
                WatermarkEmbedder.embed(coverPath, wmPath, outPath, alpha);
                System.out.println("Watermarked image saved to: " + outPath);
                break;
            }
            case "extract": {
                String coverPath = args[1];
                String watermarkedPath = args[2];
                String outPath = args[3];
                WatermarkEmbedder.extract(coverPath, watermarkedPath, outPath, alpha);
                System.out.println("Extracted watermark saved to: " + outPath);
                break;
            }
            default:
                System.out.println("Unknown mode: " + mode);
        }
    }

    // ------------------------ WATERMARK PIPELINE ------------------------
    static class WatermarkEmbedder {
        // Embed watermark into LH and HL subbands (spread) of the cover image
        static void embed(String coverPath, String watermarkPath, String outPath, double alpha) throws IOException {
            BufferedImage cover = ImageUtil.loadGrayscale(coverPath);
            double[][] coverMat = ImageUtil.imageToMatrix01(cover);

            // Ensure even dimensions for DWT
            PadInfo padInfo = ensureEven(coverMat);
            coverMat = padInfo.padded;

            // 1-level DWT
            Subbands sb = HaarDWT.dwt2D(coverMat);

            // Prepare watermark to size (LL size equals LH/HL/HH)
            int h = sb.LL.length;
            int w = sb.LL[0].length;

            BufferedImage wmImg = ImageUtil.loadGrayscale(watermarkPath);
            double[][] wmMat = ImageUtil.imageToMatrix01(wmImg);
            double[][] wmResized = ImageUtil.resizeNearest(wmMat, h, w);

            // Optional: normalize watermark to zero-mean for subtler embedding
            // but we'll keep simple 0..1. For binary watermark, you can threshold:
            // wmResized = ImageUtil.binarize(wmResized, 0.5);

            // Embed: LH' = LH + alpha*W, HL' = HL + alpha*W (spread across two bands)
            double[][] LHp = addScaled(sb.LH, wmResized, alpha);
            double[][] HLp = addScaled(sb.HL, wmResized, alpha);

            // Reconstruct
            Subbands sbe = new Subbands(sb.LL, LHp, HLp, sb.HH);
            double[][] wmCover = HaarDWT.idwt2D(sbe);

            // Clip/restore original size if padded
            wmCover = clipToOriginal(wmCover, padInfo.origH, padInfo.origW);

            BufferedImage out = ImageUtil.matrix01ToImage(wmCover);
            ImageUtil.saveImage(out, outPath);
        }

        // Extract watermark using original cover and watermarked image
        static void extract(String originalCoverPath, String watermarkedPath, String outPath, double alpha) throws IOException {
            BufferedImage cover = ImageUtil.loadGrayscale(originalCoverPath);
            BufferedImage watermarked = ImageUtil.loadGrayscale(watermarkedPath);

            double[][] coverMat = ImageUtil.imageToMatrix01(cover);
            double[][] wmCoverMat = ImageUtil.imageToMatrix01(watermarked);

            // Match sizes by padding to even + matching dims
            int H = Math.min(coverMat.length, wmCoverMat.length);
            int W = Math.min(coverMat[0].length, wmCoverMat[0].length);
            coverMat = ImageUtil.crop(coverMat, H, W);
            wmCoverMat = ImageUtil.crop(wmCoverMat, H, W);

            PadInfo padCover = ensureEven(coverMat);
            PadInfo padWM    = ensureEven(wmCoverMat);

            Subbands sbCover = HaarDWT.dwt2D(padCover.padded);
            Subbands sbWMCov = HaarDWT.dwt2D(padWM.padded);

            // Estimate watermark from LH band (or average from LH+HL)
            int h = sbCover.LH.length;
            int w = sbCover.LH[0].length;

            double[][] W_lh = new double[h][w];
            double[][] W_hl = new double[h][w];
            for (int i = 0; i < h; i++) {
                for (int j = 0; j < w; j++) {
                    W_lh[i][j] = (sbWMCov.LH[i][j] - sbCover.LH[i][j]) / alpha;
                    W_hl[i][j] = (sbWMCov.HL[i][j] - sbCover.HL[i][j]) / alpha;
                }
            }
            // Average LH and HL estimates (more stable)
            double[][] W_est = new double[h][w];
            for (int i = 0; i < h; i++) {
                for (int j = 0; j < w; j++) {
                    W_est[i][j] = (W_lh[i][j] + W_hl[i][j]) / 2.0;
                }
            }

            // Normalize to [0,1] for visualization
            W_est = ImageUtil.normalize01(W_est);

            BufferedImage out = ImageUtil.matrix01ToImage(W_est);
            ImageUtil.saveImage(out, outPath);
        }

        private static double[][] addScaled(double[][] A, double[][] B, double alpha) {
            int h = A.length, w = A[0].length;
            double[][] C = new double[h][w];
            for (int i = 0; i < h; i++) {
                for (int j = 0; j < w; j++) {
                    C[i][j] = A[i][j] + alpha * B[i][j];
                }
            }
            return C;
        }

        private static class PadInfo {
            final double[][] padded;
            final int origH, origW;
            PadInfo(double[][] padded, int origH, int origW) {
                this.padded = padded;
                this.origH = origH;
                this.origW = origW;
            }
        }

        private static PadInfo ensureEven(double[][] mat) {
            int H = mat.length, W = mat[0].length;
            int newH = (H % 2 == 0) ? H : H + 1;
            int newW = (W % 2 == 0) ? W : W + 1;
            if (newH == H && newW == W) {
                return new PadInfo(mat, H, W);
            }
            double[][] out = new double[newH][newW];
            for (int i = 0; i < newH; i++) {
                int si = Math.min(i, H - 1);
                for (int j = 0; j < newW; j++) {
                    int sj = Math.min(j, W - 1);
                    out[i][j] = mat[si][sj];
                }
            }
            return new PadInfo(out, H, W);
        }

        private static double[][] clipToOriginal(double[][] mat, int H, int W) {
            if (mat.length == H && mat[0].length == W) return mat;
            double[][] out = new double[H][W];
            for (int i = 0; i < H; i++) {
                System.arraycopy(mat[i], 0, out[i], 0, W);
            }
            return out;
        }
    }

    // ------------------------ HAAR DWT ------------------------
    static class HaarDWT {
        // One-level 2D DWT (row then column)
        static Subbands dwt2D(double[][] img) {
            int H = img.length, W = img[0].length;

            // Row transform
            double[][] rowA = new double[H][W / 2];
            double[][] rowD = new double[H][W / 2];
            for (int i = 0; i < H; i++) {
                double[] a = new double[W / 2];
                double[] d = new double[W / 2];
                forward1D(img[i], a, d);
                rowA[i] = a;
                rowD[i] = d;
            }

            // Column transform on rowA -> LL (approx), LH (detail)
            double[][] LL = new double[H / 2][W / 2];
            double[][] LH = new double[H / 2][W / 2];
            for (int j = 0; j < W / 2; j++) {
                double[] col = column(rowA, j);
                double[] a = new double[H / 2];
                double[] d = new double[H / 2];
                forward1D(col, a, d);
                setColumn(LL, j, a);
                setColumn(LH, j, d);
            }

            // Column transform on rowD -> HL (approx of detail), HH (detail of detail)
            double[][] HL = new double[H / 2][W / 2];
            double[][] HH = new double[H / 2][W / 2];
            for (int j = 0; j < W / 2; j++) {
                double[] col = column(rowD, j);
                double[] a = new double[H / 2];
                double[] d = new double[H / 2];
                forward1D(col, a, d);
                setColumn(HL, j, a);
                setColumn(HH, j, d);
            }

            return new Subbands(LL, LH, HL, HH);
        }

        // One-level inverse 2D DWT
        static double[][] idwt2D(Subbands sb) {
            int h = sb.LL.length, w = sb.LL[0].length;
            int H = h * 2, W = w * 2;

            // Inverse column on (LL,LH) -> rowA
            double[][] rowA = new double[H][w];
            for (int j = 0; j < w; j++) {
                double[] a = getColumn(sb.LL, j);
                double[] d = getColumn(sb.LH, j);
                double[] col = inverse1D(a, d);
                setColumn(rowA, j, col);
            }

            // Inverse column on (HL,HH) -> rowD
            double[][] rowD = new double[H][w];
            for (int j = 0; j < w; j++) {
                double[] a = getColumn(sb.HL, j);
                double[] d = getColumn(sb.HH, j);
                double[] col = inverse1D(a, d);
                setColumn(rowD, j, col);
            }

            // Inverse rows combining rowA and rowD
            double[][] img = new double[H][W];
            for (int i = 0; i < H; i++) {
                double[] row = inverse1D(rowA[i], rowD[i]);
                img[i] = row;
            }
            return clip01(img);
        }

        // 1D forward Haar:
        // approx[k] = (x[2k] + x[2k+1]) / 2
        // detail[k] = (x[2k] - x[2k+1]) / 2
        private static void forward1D(double[] src, double[] approx, double[] detail) {
            int n = approx.length;
            for (int k = 0; k < n; k++) {
                double a = src[2 * k];
                double b = src[2 * k + 1];
                approx[k] = (a + b) / 2.0;
                detail[k] = (a - b) / 2.0;
            }
        }

        // 1D inverse Haar:
        // x[2k]   = approx[k] + detail[k]
        // x[2k+1] = approx[k] - detail[k]
        private static double[] inverse1D(double[] approx, double[] detail) {
            int n = approx.length;
            double[] x = new double[n * 2];
            for (int k = 0; k < n; k++) {
                x[2 * k] = approx[k] + detail[k];
                x[2 * k + 1] = approx[k] - detail[k];
            }
            return x;
        }

        private static double[] column(double[][] M, int j) {
            double[] c = new double[M.length];
            for (int i = 0; i < M.length; i++) c[i] = M[i][j];
            return c;
        }

        private static void setColumn(double[][] M, int j, double[] col) {
            for (int i = 0; i < M.length; i++) M[i][j] = col[i];
        }

        private static double[] getColumn(double[][] M, int j) {
            return column(M, j);
        }

        private static double[][] clip01(double[][] X) {
            int H = X.length, W = X[0].length;
            for (int i = 0; i < H; i++) {
                for (int j = 0; j < W; j++) {
                    if (X[i][j] < 0) X[i][j] = 0;
                    else if (X[i][j] > 1) X[i][j] = 1;
                }
            }
            return X;
        }
    }

    static class Subbands {
        final double[][] LL, LH, HL, HH;
        Subbands(double[][] LL, double[][] LH, double[][] HL, double[][] HH) {
            this.LL = LL; this.LH = LH; this.HL = HL; this.HH = HH;
        }
    }

    // ------------------------ IMAGE UTILITIES ------------------------
    static class ImageUtil {
        static BufferedImage loadGrayscale(String path) throws IOException {
            BufferedImage in = ImageIO.read(new File(path));
            if (in == null) throw new IOException("Cannot read image: " + path);
            if (in.getType() != BufferedImage.TYPE_BYTE_GRAY) {
                BufferedImage gray = new BufferedImage(in.getWidth(), in.getHeight(), BufferedImage.TYPE_BYTE_GRAY);
                ColorConvertOp op = new ColorConvertOp(ColorSpace.getInstance(ColorSpace.CS_GRAY), null);
                op.filter(in, gray);
                return gray;
            }
            return in;
        }

        static void saveImage(BufferedImage img, String path) throws IOException {
            String format = ext(path);
            if (!ImageIO.write(img, format, new File(path))) {
                throw new IOException("No appropriate writer found for " + format);
            }
        }

        static String ext(String path) {
            int i = path.lastIndexOf('.');
            return (i >= 0) ? path.substring(i + 1) : "png";
        }

        // Convert grayscale image to double matrix [0,1]
        static double[][] imageToMatrix01(BufferedImage img) {
            int W = img.getWidth(), H = img.getHeight();
            double[][] m = new double[H][W];
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    int v = img.getRaster().getSample(x, y, 0);
                    m[y][x] = v / 255.0;
                }
            }
            return m;
        }

        // Convert matrix [0,1] to grayscale image
        static BufferedImage matrix01ToImage(double[][] m) {
            int H = m.length, W = m[0].length;
            BufferedImage img = new BufferedImage(W, H, BufferedImage.TYPE_BYTE_GRAY);
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    int v = (int)Math.round(clamp(m[y][x], 0, 1) * 255.0);
                    img.getRaster().setSample(x, y, 0, v);
                }
            }
            return img;
        }

        static double clamp(double v, double lo, double hi) { return Math.max(lo, Math.min(hi, v)); }

        // Simple nearest-neighbor resize for matrices
        static double[][] resizeNearest(double[][] src, int newH, int newW) {
            int H = src.length, W = src[0].length;
            double[][] out = new double[newH][newW];
            for (int i = 0; i < newH; i++) {
                int si = (int)Math.round((i * (H - 1)) / (double)(newH - 1));
                for (int j = 0; j < newW; j++) {
                    int sj = (int)Math.round((j * (W - 1)) / (double)(newW - 1));
                    out[i][j] = src[si][sj];
                }
            }
            return out;
        }

        static double[][] normalize01(double[][] X) {
            int H = X.length, W = X[0].length;
            double min = Double.POSITIVE_INFINITY, max = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < H; i++) {
                for (int j = 0; j < W; j++) {
                    min = Math.min(min, X[i][j]);
                    max = Math.max(max, X[i][j]);
                }
            }
            double[][] Y = new double[H][W];
            if (max - min < 1e-12) {
                for (int i = 0; i < H; i++) Arrays.fill(Y[i], 0);
                return Y;
            }
            for (int i = 0; i < H; i++) {
                for (int j = 0; j < W; j++) {
                    Y[i][j] = (X[i][j] - min) / (max - min);
                }
            }
            return Y;
        }

        static double[][] binarize(double[][] X, double thresh) {
            int H = X.length, W = X[0].length;
            double[][] Y = new double[H][W];
            for (int i = 0; i < H; i++) {
                for (int j = 0; j < W; j++) {
                    Y[i][j] = (X[i][j] >= thresh) ? 1.0 : 0.0;
                }
            }
            return Y;
        }

        static double[][] crop(double[][] src, int newH, int newW) {
            newH = Math.min(newH, src.length);
            newW = Math.min(newW, src[0].length);
            double[][] out = new double[newH][newW];
            for (int i = 0; i < newH; i++) {
                System.arraycopy(src[i], 0, out[i], 0, newW);
            }
            return out;
        }

        // Optional helper: draw text on image (not used, but handy when testing)
        static BufferedImage drawText(BufferedImage img, String text) {
            BufferedImage copy = new BufferedImage(img.getWidth(), img.getHeight(), BufferedImage.TYPE_BYTE_GRAY);
            Graphics2D g = copy.createGraphics();
            g.drawImage(img, 0, 0, null);
            g.dispose();
            return copy;
        }
    }
}
