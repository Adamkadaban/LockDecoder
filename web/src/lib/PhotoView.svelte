<script lang="ts">
  // The user's photo, rotated so the blade runs left to right with the head on the left, and the
  // decoded edge drawn over it. Badges number cut positions (1 = nearest the head).
  import { onMount } from 'svelte';
  import { PX, X0, Y1, invertAffine, type Affine } from './geometry';
  import { profilePoints, type Decode, stationCropX, tipCropX } from './decode';

  interface Props {
    file: Blob; M: Affine; top: Float64Array; decode: Decode | null; codes: number[]; width: number; height: number;
    selected?: number | null; weak?: number[];
    /** In the whole-photo view, a tap reads the key nearest the point (image px) instead. */
    onpick?: (x: number, y: number) => void;
    picking?: boolean;
    pickNote?: string;
    /** Only the photo, without the reading. */
    plain?: boolean;
  }
  let { file, M, top, decode, codes, width, height, selected = null, weak = [], onpick, picking = false, pickNote = '', plain = false }: Props = $props();
  const touch = typeof matchMedia !== 'undefined' && matchMedia('(pointer: coarse)').matches;

  let canvas: HTMLCanvasElement;
  let wrap: HTMLElement;
  let bitmap = $state<ImageBitmap | null>(null);
  let full = $state(false);
  let cssW = $state(0);
  let failed = $state(false);
  const tip = $derived(decode ? tipCropX(decode) : 3.0);

  // Decode the photo only as large as the screen can show: the key window needs about one device px
  // per source px at most, and a full-size decode of a phone photo (50 to 200 MB) can fail on a phone
  // while the decoder holds its own copy. If it still fails, retry smaller.
  function load() {
    const long = Math.max(width, height);
    const dpr = window.devicePixelRatio || 1;
    const srcPerBh = PX * Math.sqrt(Math.abs(M[0] * M[4] - M[1] * M[3]));
    const needPerBh = (Math.max(window.innerWidth, 480) * dpr) / (tip + 2.75);
    const f = Math.min(1, 4096 / long, Math.max((1.3 * needPerBh) / srcPerBh, 2048 / long));
    const attempt = (scale: number): Promise<ImageBitmap> =>
      createImageBitmap(file, scale < 1
        ? { imageOrientation: 'from-image', resizeWidth: Math.round(width * scale), resizeQuality: 'high' }
        : { imageOrientation: 'from-image' });
    attempt(f)
      .catch(() => attempt(Math.min(f, 1600 / long)))
      .then((b) => (bitmap = b))
      .catch(() => (failed = true));
  }

  function pick(e: MouseEvent) {
    if (!full || !onpick || picking) return;
    const r = canvas.getBoundingClientRect();
    onpick(((e.clientX - r.left) / r.width) * width, ((e.clientY - r.top) / r.height) * height);
  }

  onMount(() => {
    load();
    const ro = new ResizeObserver(() => (cssW = wrap.clientWidth));
    ro.observe(wrap);
    return () => ro.disconnect();
  });

  // Key-frame window in blade-height units: head side to just past the tip.
  const view = $derived.by(() => {
    const xR = tip + 0.35;
    return { xL: -2.4, xR, yB: -1.25, yT: 2.25 };
  });

  $effect(() => {
    if (!bitmap || !canvas || !cssW) return;
    void codes; void selected; void weak; void decode;
    const dpr = window.devicePixelRatio || 1;
    const ctx = canvas.getContext('2d')!;
    const sxB = bitmap.width / width, syB = bitmap.height / height;
    if (full) {
      const s = Math.min(cssW / width, (window.innerHeight * 0.7) / height);
      canvas.style.width = `${width * s}px`;
      canvas.style.height = `${height * s}px`;
      canvas.width = Math.round(width * s * dpr);
      canvas.height = Math.round(height * s * dpr);
      ctx.setTransform(dpr * s, 0, 0, dpr * s, 0, 0);
      ctx.drawImage(bitmap, 0, 0, bitmap.width / sxB, bitmap.height / syB);
      // Outline the blade that was read, so a photo of several keys shows which one this is.
      const xR = tip + 0.15;
      const corners = [[-0.2, -0.25], [xR, -0.25], [xR, 1.3], [-0.2, 1.3]].map(([bx, by]) => {
        const u = (bx - X0) * PX - 0.5, v = (Y1 - by) * PX - 0.5;
        return [M[0] * u + M[1] * v + M[2], M[3] * u + M[4] * v + M[5]];
      });
      ctx.lineJoin = 'round';
      ctx.beginPath();
      corners.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.strokeStyle = 'rgba(20, 18, 14, 0.6)';
      ctx.lineWidth = 5 / s;
      ctx.stroke();
      ctx.strokeStyle = '#f3c25a';
      ctx.lineWidth = 2.5 / s;
      ctx.stroke();
      return;
    }
    const { xL, xR, yB, yT } = view;
    const s = cssW / (xR - xL); // css px per blade height
    const cssH = (yT - yB) * s;
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    // canvas <- crop px: cx = s/PX*u + s*(X0 + 0.5/PX - xL); cy = s/PX*v + s*(yT - Y1 + 0.5/PX)
    const C: Affine = [s / PX, 0, s * (X0 + 0.5 / PX - xL), 0, s / PX, s * (yT - Y1 + 0.5 / PX)];
    const Mi = invertAffine(M); // image px -> crop px
    const A: Affine = [
      C[0] * Mi[0] + C[1] * Mi[3], C[0] * Mi[1] + C[1] * Mi[4], C[0] * Mi[2] + C[1] * Mi[5] + C[2],
      C[3] * Mi[0] + C[4] * Mi[3], C[3] * Mi[1] + C[4] * Mi[4], C[3] * Mi[2] + C[4] * Mi[5] + C[5],
    ];
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#ece7db';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(dpr * A[0], dpr * A[3], dpr * A[1], dpr * A[4], dpr * A[2], dpr * A[5]);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, 0, 0, bitmap.width / sxB, bitmap.height / syB);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (!decode || plain) return;
    const P = (x: number, y: number): [number, number] => [(x - xL) * s, (yT - y) * s];
    const prof = profilePoints(decode, codes, top);
    const pts = prof.map(([x, y]) => P(x, y));
    if (pts.length) {
      ctx.lineJoin = 'round';
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.strokeStyle = 'rgba(20, 18, 14, 0.6)';
      ctx.lineWidth = 4.5;
      ctx.stroke();
      ctx.strokeStyle = '#f3c25a';
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    // Position badges above each cut, with a short leader to the decoded root.
    const r = Math.max(9, Math.min(13, s * 0.12));
    const badgeY = Math.max(...prof.map((p) => p[1])) + 0.42;
    ctx.font = `600 ${Math.round(r * 1.15)}px 'IBM Plex Sans Variable', ui-sans-serif, system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    decode.stations.forEach((_, i) => {
      const x = stationCropX(decode, i, codes[i]);
      const root = prof.reduce((best, p) => (Math.abs(p[0] - x) < Math.abs(best[0] - x) ? p : best), prof[0]);
      const [rx, ry] = P(x, root[1]);
      const [bx, by] = P(x, badgeY);
      ctx.strokeStyle = 'rgba(255, 248, 230, 0.85)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(bx, by + r);
      ctx.lineTo(rx, ry - 3);
      ctx.stroke();
      const isSel = selected === i;
      const isWeak = weak.includes(i);
      ctx.fillStyle = isSel ? '#1d1c1a' : isWeak ? '#a14a22' : 'rgba(29, 28, 26, 0.82)';
      ctx.beginPath();
      ctx.arc(bx, by, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = isSel ? '#f3c25a' : 'rgba(255, 248, 230, 0.9)';
      ctx.lineWidth = isSel ? 2 : 1.5;
      ctx.stroke();
      ctx.fillStyle = '#fff8e6';
      ctx.fillText(String(i + 1), bx, by + 0.5);
    });
    // Head and tip labels for orientation.
    ctx.font = "600 11px 'IBM Plex Sans Variable', ui-sans-serif, system-ui, sans-serif";
    ctx.fillStyle = 'rgba(255, 248, 230, 0.95)';
    ctx.strokeStyle = 'rgba(20, 18, 14, 0.6)';
    ctx.lineWidth = 3;
    ctx.textAlign = 'left';
    const [hx, hy] = P(xL + 0.1, yB + 0.22);
    ctx.strokeText('HEAD', hx, hy);
    ctx.fillText('HEAD', hx, hy);
    ctx.textAlign = 'right';
    const [tx, ty] = P(xR - 0.1, yB + 0.22);
    ctx.strokeText('TIP', tx, ty);
    ctx.fillText('TIP', tx, ty);
  });
</script>

<figure class="photo" bind:this={wrap}>
  {#if failed}<p class="failed">Could not display the photo. Use the cut gauge instead.</p>{/if}
  <canvas bind:this={canvas} class:pickable={full && onpick && !picking} onclick={pick}
    role={full && onpick ? undefined : 'img'} aria-label={full ? 'Whole photo, with the read key outlined' : `Photo rotated head to tip${plain ? '' : ', with the decoded cut edge'}`}></canvas>
  <figcaption>
    {#if full && onpick}<p class="hint" aria-live="polite">{picking ? 'Reading key…' : pickNote || `${touch ? 'Tap' : 'Click'} another key to read it.`}</p>{/if}
    <button class="toggle" onclick={() => (full = !full)} aria-pressed={full}>{full ? 'Close-up' : 'Whole photo'}</button>
  </figcaption>
</figure>

<style>
  .photo { margin: 0; min-width: 0; }
  canvas { display: block; max-width: 100%; border-radius: 4px; background: var(--paper-2); }
  figcaption { margin-top: 0.4rem; display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; column-gap: 1rem; }
  .toggle { background: none; border: 0; padding: 0.25rem 0; color: var(--muted); font-size: 0.85rem; text-decoration: underline; text-underline-offset: 3px; }
  .toggle:hover { color: var(--ink); }
  .pickable { cursor: crosshair; }
  .hint { flex: 1 1 24ch; margin: 0.25rem 0 0; font-size: 0.85rem; color: var(--ink-2); }
  .failed { margin: 0 0 0.5rem; font-size: 0.9rem; color: var(--ink-2); }
</style>
