<script lang="ts">
  // The straightened blade, drawn like a key gauge: decoded edge, traced edge and a depth ladder
  // per cut. Tap a cut to select it; with a mouse, a rung can be clicked directly.
  import { onMount } from 'svelte';
  import { CH, CW, XS, bhToCrop } from './geometry';
  import { familyById, profilePoints, rootY, type Decode, stationCropX, shoulderCropX, tipCropX } from './decode';
  import type { RGBAImage } from './image';

  interface Props {
    crop: RGBAImage; top: Float64Array; decode: Decode; codes: number[];
    selected: number | null; weak: number[];
    onselect: (station: number) => void;
    onpick: (station: number, code: number) => void;
  }
  let { crop, top, decode, codes, selected, weak, onselect, onpick }: Props = $props();

  let canvas: HTMLCanvasElement;
  let wrap: HTMLDivElement;
  let cssW = $state(0);
  let hover = $state<{ i: number; code: number } | null>(null);
  const fam = $derived(familyById(decode.family));

  onMount(() => {
    const ro = new ResizeObserver(() => (cssW = wrap.clientWidth));
    ro.observe(wrap);
    return () => ro.disconnect();
  });

  // Visible window of the crop: shoulder to just past the tip, cut region vertically.
  const win = $derived.by(() => {
    const [u0] = bhToCrop(shoulderCropX(decode) - 0.25, 0);
    const [u1] = bhToCrop(tipCropX(decode) + 0.2, 0);
    const [, v0] = bhToCrop(0, 1.42);
    const [, v1] = bhToCrop(0, -0.12);
    return { u0: Math.max(0, u0), u1: Math.min(CW, u1), v0: Math.max(0, v0), v1: Math.min(CH, v1) };
  });

  function rungSpacingCss(): number {
    if (!fam || fam.codes.length < 2) return 0;
    const s = cssW / (win.u1 - win.u0);
    const [, a] = bhToCrop(0, rootY(decode, 0, fam.codes[0]));
    const [, b] = bhToCrop(0, rootY(decode, 0, fam.codes[1]));
    return Math.abs(b - a) * s;
  }

  $effect(() => {
    if (!canvas || !cssW || !fam) return;
    void codes; void hover; void selected; void weak;
    const { u0, u1, v0, v1 } = win;
    const s = cssW / (u1 - u0);
    const dpr = window.devicePixelRatio || 1;
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${(v1 - v0) * s}px`;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round((v1 - v0) * s * dpr);
    const ctx = canvas.getContext('2d')!;
    const img = new OffscreenCanvas(CW, CH);
    img.getContext('2d')!.putImageData(new ImageData(crop.data as any, CW, CH), 0, 0);
    ctx.setTransform(dpr * s, 0, 0, dpr * s, -u0 * dpr * s, -v0 * dpr * s);
    ctx.drawImage(img, 0, 0);
    ctx.fillStyle = 'rgba(245, 242, 234, 0.35)';
    ctx.fillRect(0, 0, CW, CH);
    const lw = 1 / s;

    // Traced edge.
    ctx.strokeStyle = '#1d1c1a';
    ctx.lineWidth = 1.4 * lw;
    ctx.setLineDash([4 * lw, 3 * lw]);
    ctx.beginPath();
    let pen = false;
    for (let u = 0; u < CW; u++) {
      if (isNaN(top[u]) || XS[u] < shoulderCropX(decode) - 0.05) { pen = false; continue; }
      const [cu, cv] = bhToCrop(XS[u], top[u]);
      pen ? ctx.lineTo(cu, cv) : ctx.moveTo(cu, cv);
      pen = true;
    }
    ctx.stroke();
    ctx.setLineDash([]);

    // Depth ladders with a position number above each.
    decode.stations.forEach((_, i) => {
      const x = stationCropX(decode, i, codes[i]);
      const [cu] = bhToCrop(x, 0);
      const ys = fam!.codes.map((c) => rootY(decode, i, c));
      const [, vTop] = bhToCrop(x, Math.max(...ys) + 0.05);
      const [, vBot] = bhToCrop(x, Math.min(...ys) - 0.03);
      const isSel = selected === i;
      if (isSel) {
        ctx.fillStyle = 'rgba(243, 194, 90, 0.28)';
        ctx.fillRect(cu - 16 * lw, vTop - 4 * lw, 32 * lw, vBot - vTop + 8 * lw);
      }
      ctx.strokeStyle = isSel ? '#1d1c1a' : 'rgba(29, 28, 26, 0.45)';
      ctx.lineWidth = 1 * lw;
      ctx.beginPath();
      ctx.moveTo(cu, vTop);
      ctx.lineTo(cu, vBot);
      ctx.stroke();
      fam!.codes.forEach((c, j) => {
        const [, v] = bhToCrop(x, ys[j]);
        const chosen = c === codes[i];
        const hov = hover && hover.i === i && hover.code === c;
        ctx.strokeStyle = chosen ? '#8a5f17' : hov ? '#1d1c1a' : 'rgba(29, 28, 26, 0.5)';
        ctx.lineWidth = (chosen ? 2.6 : 1) * lw;
        const half = (chosen ? 12 : 6) * lw;
        ctx.beginPath();
        ctx.moveTo(cu - half, v);
        ctx.lineTo(cu + half, v);
        ctx.stroke();
      });
      ctx.font = `600 ${12 * lw}px 'IBM Plex Mono', ui-monospace, monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillStyle = weak.includes(i) ? '#a14a22' : '#1d1c1a';
      ctx.fillText(String(i + 1), cu, vTop - 6 * lw);
    });

    // Decoded edge.
    const pts = profilePoints(decode, codes).map(([x, y]) => bhToCrop(x, y));
    ctx.lineJoin = 'round';
    // Dark halo first, so the brass line stays visible on brass keys.
    for (const [style, w] of [['rgba(29, 28, 26, 0.85)', 4.6], ['#e0a94a', 2.2]] as const) {
      ctx.strokeStyle = style;
      ctx.lineWidth = w * lw;
      ctx.beginPath();
      pts.forEach(([u, v], i) => (i ? ctx.lineTo(u, v) : ctx.moveTo(u, v)));
      ctx.stroke();
    }
  });

  function locate(e: MouseEvent) {
    const r = canvas.getBoundingClientRect();
    const s = r.width / (win.u1 - win.u0);
    const u = win.u0 + (e.clientX - r.left) / s;
    const v = win.v0 + (e.clientY - r.top) / s;
    let station = -1, best = Infinity;
    decode.stations.forEach((_, i) => {
      const x = stationCropX(decode, i, codes[i]);
      const [cu] = bhToCrop(x, 0);
      const d = Math.abs(cu - u);
      if (d < best) { best = d; station = i; }
    });
    if (station < 0 || best * s > 40) return null;
    let code = -1, bd = Infinity;
    fam!.codes.forEach((c) => {
      const [, cv] = bhToCrop(0, rootY(decode, station, c));
      const d = Math.abs(cv - v) * s;
      if (d < bd) { bd = d; code = c; }
    });
    return { station, code, rungHit: bd < 6 };
  }

  function onPointerMove(e: PointerEvent) {
    if (e.pointerType !== 'mouse' || rungSpacingCss() < 6) { hover = null; return; }
    const hit = locate(e);
    hover = hit && hit.rungHit ? { i: hit.station, code: hit.code } : null;
  }

  let lastPointer = 'mouse';
  function onClick(e: MouseEvent) {
    const hit = locate(e);
    if (!hit) return;
    onselect(hit.station);
    if (lastPointer === 'mouse' && rungSpacingCss() >= 6 && hit.rungHit) onpick(hit.station, hit.code);
  }
</script>

<div class="gauge" bind:this={wrap}>
  <canvas
    bind:this={canvas}
    onpointerdown={(e) => (lastPointer = e.pointerType)}
    onpointermove={onPointerMove}
    onpointerleave={() => (hover = null)}
    onclick={onClick}
    aria-hidden="true"
  ></canvas>
  <ul class="legend">
    <li><span class="sw decoded"></span>Decoded</li>
    <li><span class="sw measured"></span>Traced</li>
  </ul>
</div>

<style>
  .gauge canvas { display: block; width: 100%; border-radius: 4px; cursor: pointer; touch-action: manipulation; }
  .legend { list-style: none; padding: 0; margin: 0.5rem 0 0; display: flex; flex-wrap: wrap; gap: 0.3rem 1.25rem; font-size: 0.82rem; color: var(--muted); }
  .legend li { display: inline-flex; align-items: center; gap: 0.45rem; }
  .sw { display: inline-block; width: 18px; height: 0; }
  .decoded { height: 2px; background: #e0a94a; box-shadow: 0 0 0 1.2px rgba(29, 28, 26, 0.85); }
  .measured { border-top: 1.5px dashed var(--ink); }
</style>
