// Image sampling helpers for the inference worker. Mirrors train/common.py (warp_crop, letterbox_image).
import { type Affine, CH, CW, LOC_SIZE } from './geometry';

export interface RGBAImage { data: Uint8ClampedArray; width: number; height: number }

const MEAN = [0.485 * 255, 0.456 * 255, 0.406 * 255];
const STD = [0.229 * 255, 0.224 * 255, 0.225 * 255];

export function bitmapToImage(bmp: ImageBitmap, maxSide = 4096): RGBAImage {
  const s = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
  const w = Math.round(bmp.width * s), h = Math.round(bmp.height * s);
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext('2d')!;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bmp, 0, 0, w, h);
  const d = ctx.getImageData(0, 0, w, h);
  return { data: d.data, width: w, height: h };
}

function toCanvas(img: RGBAImage): OffscreenCanvas {
  const c = new OffscreenCanvas(img.width, img.height);
  c.getContext('2d')!.putImageData(new ImageData(img.data as any, img.width, img.height), 0, 0);
  return c;
}

/** Area-style downscale by factor f (<1) using the browser's high-quality resampler. */
export function shrink(img: RGBAImage, f: number): RGBAImage {
  const w = Math.max(8, Math.round(img.width * f)), h = Math.max(8, Math.round(img.height * f));
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext('2d')!;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(toCanvas(img), 0, 0, w, h);
  return { data: ctx.getImageData(0, 0, w, h).data, width: w, height: h };
}

/** Bilinear sample dst(u, v) = src(M @ [u, v, 1]); reflect borders. */
export function warpInverse(src: RGBAImage, M: Affine, W: number, H: number, fill?: number): RGBAImage {
  const out = new Uint8ClampedArray(W * H * 4);
  const { data, width: sw, height: sh } = src;
  const refl = (i: number, n: number) => (i < 0 ? -i - 1 : i >= n ? 2 * n - i - 1 : i);
  for (let v = 0; v < H; v++) {
    for (let u = 0; u < W; u++) {
      const x = M[0] * u + M[1] * v + M[2];
      const y = M[3] * u + M[4] * v + M[5];
      const o = (v * W + u) * 4;
      if (fill !== undefined && (x < -0.5 || y < -0.5 || x > sw - 0.5 || y > sh - 0.5)) {
        out[o] = out[o + 1] = out[o + 2] = fill; out[o + 3] = 255; continue;
      }
      const x0 = Math.floor(x), y0 = Math.floor(y);
      const fx = x - x0, fy = y - y0;
      const xa = Math.min(Math.max(refl(x0, sw), 0), sw - 1), xb = Math.min(Math.max(refl(x0 + 1, sw), 0), sw - 1);
      const ya = Math.min(Math.max(refl(y0, sh), 0), sh - 1), yb = Math.min(Math.max(refl(y0 + 1, sh), 0), sh - 1);
      for (let c = 0; c < 3; c++) {
        const p00 = data[(ya * sw + xa) * 4 + c], p10 = data[(ya * sw + xb) * 4 + c];
        const p01 = data[(yb * sw + xa) * 4 + c], p11 = data[(yb * sw + xb) * 4 + c];
        out[o + c] = (p00 * (1 - fx) + p10 * fx) * (1 - fy) + (p01 * (1 - fx) + p11 * fx) * fy;
      }
      out[o + 3] = 255;
    }
  }
  return { data: out, width: W, height: H };
}

/** Canonical blade crop. Sources much finer than the crop are downsampled first so the crop
 *  matches the training distribution; `target` is source px per crop px. */
export function warpCrop(img: RGBAImage, M: Affine, target = 1.2): RGBAImage {
  const scale = Math.sqrt(Math.abs(M[0] * M[4] - M[1] * M[3]));
  if (scale > target * 1.1) {
    const f = target / scale;
    const small = shrink(img, f);
    const fx = small.width / img.width, fy = small.height / img.height;
    return warpInverse(small, [M[0] * fx, M[1] * fx, M[2] * fx, M[3] * fy, M[4] * fy, M[5] * fy], CW, CH);
  }
  return warpInverse(img, M, CW, CH);
}

/** Letterboxed locator input. A maps image px -> input px. */
export function letterbox(img: RGBAImage, A: Affine): RGBAImage {
  const s = Math.sqrt(Math.abs(A[0] * A[4] - A[1] * A[3]));
  let src = img;
  let B = A;
  if (s < 0.8) {
    src = shrink(img, s);
    const fx = src.width / img.width, fy = src.height / img.height;
    B = [A[0] / fx, A[1] / fy, A[2], A[3] / fx, A[4] / fy, A[5]];
  }
  const det = B[0] * B[4] - B[1] * B[3];
  const inv: Affine = [B[4] / det, -B[1] / det, (B[1] * B[5] - B[4] * B[2]) / det,
    -B[3] / det, B[0] / det, (B[3] * B[2] - B[0] * B[5]) / det];
  return warpInverse(src, inv, LOC_SIZE, LOC_SIZE, 114);
}

export function toTensor(img: RGBAImage): Float32Array {
  const n = img.width * img.height;
  const t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    t[i] = (img.data[i * 4] - MEAN[0]) / STD[0];
    t[n + i] = (img.data[i * 4 + 1] - MEAN[1]) / STD[1];
    t[2 * n + i] = (img.data[i * 4 + 2] - MEAN[2]) / STD[2];
  }
  return t;
}
