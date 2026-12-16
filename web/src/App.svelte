<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { Decoder, stampDigits } from './lib/client';
  import { samePhoto } from './lib/samePhoto';
  import { FAMILIES, altLimits, confidence, familyById, type Decode } from './lib/decode';
  import type { PipelineResult } from './lib/infer.worker';
  import PhotoView from './lib/PhotoView.svelte';
  import GaugeStrip from './lib/GaugeStrip.svelte';
  import KeyDrawing from './lib/KeyDrawing.svelte';

  type Phase = 'empty' | 'working' | 'result' | 'nokey' | 'error' | 'fatal';
  const STAGES = [
    ['find', 'Finding the key'],
    ['straighten', 'Straightening the blade'],
    ['read', 'Reading each cut'],
    ['match', 'Matching key specs'],
  ] as const;

  let decoder: Decoder;
  let modelsReady = $state(false);
  let loadProgress = $state({ locator: 0, reader: 0 });
  let backend = $state('');
  let phase = $state<Phase>('empty');
  let stage = $state('find');
  let matchPct = $state(0);
  let file = $state<Blob | null>(null);
  let fileUrl = $state('');
  let result = $state<PipelineResult | null>(null);
  // ?debug in the URL shows where the time went (for checking speed on a phone).
  let readyAt = 0;
  const debug = typeof location !== 'undefined' && new URLSearchParams(location.search).has('debug');
  const debugLine = (r: PipelineResult) =>
    `${r.backend}, ${typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated ? 'threaded' : 'single thread'}, ` +
    `${navigator.hardwareConcurrency ?? '?'} cores | models ${(readyAt / 1000).toFixed(1)}` +
    Object.entries(decoder.initTimings).map(([k, v]) => ` (${k} ${(v / 1000).toFixed(1)})`).join('') + ' | ' +
    Object.entries(r.timings).map(([k, v]) => (k === 'workers' ? `${v} workers` : `${k} ${(v / 1000).toFixed(1)}`)).join(' | ') +
    ` | total ${(Object.entries(r.timings).filter(([k]) => k !== 'workers' && !k.startsWith('decode.') && k !== 'stamp')
      .reduce((a, [, v]) => a + v, 0) / 1000).toFixed(1)} s`;
  let decodes = $state<Decode[]>([]);
  let chosen = $state<Decode | null>(null);
  let codes = $state<number[]>([]);
  let familyChoice = $state('auto');
  let selected = $state<number | null>(null);
  let evidence = $state<'photo' | 'gauge'>('photo');
  let selectedFrom = $state<'digit' | 'gauge'>('digit');
  let errorText = $state('');
  let dragging = $state(false);
  let announce = $state('');
  // Photos of this key: the first, and optionally the other side. The app shows the side whose
  // decode fits the key spec best (single-photo KeyNet: 96.5% exact with locator v5 + reader v8).
  type Shot = { file: Blob; url: string; result: PipelineResult };
  let shots = $state<Shot[]>([]);
  let active = $state(0);
  let addingSide = $state(false);
  let readingSide = $state(false);
  let photoRequest = 0;
  let sideNote = $state('');
  const agree = $derived(
    shots.length === 2 && shots.every((s) => s.result.decodes.length) &&
      shots[0].result.decodes[0].family === shots[1].result.decodes[0].family &&
      shots[0].result.decodes[0].codes.join() === shots[1].result.decodes[0].codes.join(),
  );
  const comparisonNote = $derived.by(() => {
    if (shots.length !== 2) return '';
    if (agree) return 'Both photos give the same reading.';
    const better = shots[0].result.decodes[0].score <= shots[1].result.decodes[0].score ? 'first' : 'second';
    return `The two photos give different readings; the ${better} fits the key spec better.`;
  });
  let cameraInput: HTMLInputElement;
  let libraryInput: HTMLInputElement;
  let outcomeHeading = $state<HTMLElement | null>(null);

  const loadPct = $derived(Math.round(((loadProgress.locator + loadProgress.reader) / 2) * 100));
  const fam = $derived(chosen ? familyById(chosen.family) : undefined);
  const edited = $derived(chosen ? codes.some((c, i) => c !== chosen!.codes[i]) : false);
  // Exact readings on the 234 labelled photos of keys found online (RESEARCH.md section 30): all of
  // them, with the key type given, and by tier (development photos cross-validated, test photos with
  // the shipped calibration).
  const RATES = { photos: 234, auto: 30, given: 38, high: 67, medium: 45, low: 8 };
  // Tiers come from confidence() in lib/decode.ts, a logistic model fitted on real photos by
  // train/calibrate.py; on KeyNet 366 of 368 photos are high.
  const weakCuts: number[] = $derived(
    chosen ? chosen.margins.map((m: number, i: number) => (m < 0.002 ? i : -1)).filter((i: number) => i >= 0) : [],
  );
  // The decodes the shown one is ranked against: every key type (auto), one brand's types when the
  // user picked a brand, or only the type the user picked (then the type gap does not count).
  let pool = $state<Decode[]>([]);
  const ranked = $derived(chosen ? [chosen, ...pool.filter((d) => d !== chosen)] : []);
  // Evidence beyond the fit: the code stamped on the head agrees with the traced edge (KeyNet: 145 of
  // 146 such reads right), or two different photos (duplicates are rejected) give the same type and
  // code (on KeyNet, both sides agreed on 173 of 184 keys and all 173 were exact).
  // Agreement only counts for a verified spec and when neither photo was a rough read: a spec error
  // or the same poor fit can repeat in both photos.
  const shotTier = (s: Shot) => confidence(s.result.decodes, s.result.pxPerBh);
  const agreementConfirms = $derived(agree && fam?.status === 'verified' && shots.every((s) => shotTier(s) !== 'low'));
  const confirmedBy = $derived.by((): 'stamp' | 'photos' | null => {
    if (!chosen || !result) return null;
    if (chosen.stamped) return 'stamp';
    if (agreementConfirms && chosen === shots[active]?.result.decodes[0]) return 'photos';
    return null;
  });
  const tier = $derived.by(() => {
    if (!chosen || !result) return 'low';
    if (confirmedBy) return 'high';
    let t = confidence(ranked, result.pxPerBh);
    // Two photos that read differently: at least one is wrong, unless the other was a rough read.
    if (t === 'high' && shots.length === 2 && !agree && shotTier(shots[1 - active]) !== 'low') t = 'medium';
    return t === 'medium' ? 'likely' : t;
  });
  const pxPerStep = $derived.by(() => {
    if (!result || !fam) return Infinity;
    const M = result.M;
    const s = Math.sqrt(Math.abs(M[0] * M[4] - M[1] * M[3]));
    return 180 * s * fam.increment * (chosen?.H0 ?? 1);
  });
  const tooSmall = $derived(pxPerStep < 1.5);
  // Tilt about the key's long axis, measured from the far face. The decoder corrects for it, but
  // accuracy falls off past ~18–20 degrees (97% under 10°, 93% at 10–20°, ~80% at 25–30°).
  const tiltDeg = $derived(
    result?.farOffset != null && fam ? (Math.atan(Math.abs(result.farOffset) / fam.thick) * 180) / Math.PI : 0,
  );
  const tilted = $derived(Math.round(tiltDeg) > 18);
  // A different bitting that fits almost as well (typically a worn key between depths), when it is
  // what holds the confidence down: both readings are shown and the user can switch between them.
  const altDiff: number[] = $derived.by(() => {
    if (!chosen?.altCodes || !result || tier === 'high' || chosen.altCodes.length !== chosen.codes.length) return [];
    if (!altLimits(ranked, result.pxPerBh)) return [];
    return chosen.codes.map((c, i) => (c !== chosen!.altCodes![i] ? i : -1)).filter((i) => i >= 0);
  });
  const usingAlt = $derived(altDiff.length > 0 && codes.join() === chosen?.altCodes?.join());
  // The two-readings view applies while the code is either reading, not after other edits.
  const twoReadings = $derived(altDiff.length > 0 && (!edited || usingAlt));
  // An unsure reading, or one with two fitting bittings, leads with a photo of the other side:
  // agreement between two photos is the strongest evidence the app can get. A rough estimate leads
  // with a retake.
  const sideFirst = $derived((tier === 'likely' || twoReadings) && shots.length < 2);
  const otherReading = $derived(chosen ? (usingAlt ? chosen.codes : (chosen.altCodes ?? [])) : []);
  function switchReading() {
    if (!chosen?.altCodes) return;
    codes = [...otherReading];
    announce = `Code set to ${codes.join(' ')}. Cut${altDiff.length > 1 ? 's' : ''} ${cutList(altDiff)} changed.`;
  }
  // Key types grouped by the brand stamped on the head, in catalog order.
  const BRANDS: [string, typeof FAMILIES][] = [...new Set(FAMILIES.map((f) => f.brand))]
    .map((b) => [b, FAMILIES.filter((f) => f.brand === b)]);
  const alternatives = $derived(decodes.filter((d) => d.family !== chosen?.family).slice(0, 3));
  const isTouch = typeof matchMedia !== 'undefined' && matchMedia('(pointer: coarse)').matches;
  let isNarrow = $state(typeof matchMedia !== 'undefined' && matchMedia('(max-width: 860px)').matches);
  if (typeof matchMedia !== 'undefined') matchMedia('(max-width: 860px)').addEventListener('change', (e) => (isNarrow = e.matches));

  // The verdict in words, also announced to screen readers. Only the stamp or a second photo confirms
  // a reading; the tiers alone are estimates (see RATES).
  function verdictText() {
    if (confirmedBy === 'stamp') return 'Matches the stamped code';
    if (confirmedBy === 'photos') return 'Both photos give this code';
    return tier === 'high' ? 'Probably right' : tier === 'likely' ? 'Unsure' : 'Rough estimate';
  }

  function originalText() {
    if (confirmedBy === 'stamp') return 'matched the stamped code';
    if (confirmedBy === 'photos') return 'both photos agreed';
    return tier === 'high' ? 'probably right' : tier === 'likely' ? 'unsure' : 'a rough estimate';
  }

  // Why nothing confirms the reading, and the next step, naming the weakest cuts.
  function reasonText() {
    const side = shots.length < 2;
    const weak = weakCuts.length ? `cut${weakCuts.length > 1 ? 's' : ''} ${cutList(weakCuts)}` : '';
    if (agree && chosen === shots[active]?.result.decodes[0]) return `Both photos give this code, but ${fam?.status !== 'verified' ? "this key type's depths are provisional" : 'one of them is a rough read'}.`;
    if (twoReadings) {
      const which = altDiff.length === codes.length ? 'Every cut' : `Cut${altDiff.length > 1 ? 's' : ''} ${cutList(altDiff)}`;
      return `${which} could be read either way.${side ? ' A photo of the other side can tell them apart.' : ''}`;
    }
    if (tier === 'high') {
      return [weak && `Check ${weak} on the cut gauge.`, side && 'Not confirmed yet. A photo of the other side can confirm it.'].filter(Boolean).join(' ');
    }
    if (tier === 'likely') return `Check ${weak || 'each cut'} on the cut gauge${side ? ', or add a photo of the other side' : ''}.`;
    return `Readings like this are rarely exact. ${weak ? `Check ${weak}, or retake` : 'Retake'} straight down with the cut edge sharp.`;
  }
  // The row of the accuracy list that describes the reading on screen.
  const rateRow = $derived(phase === 'result' && !confirmedBy ? tier : null);

  async function showReliability() {
    const d = document.getElementById('reliability') as HTMLDetailsElement | null;
    if (!d) return;
    d.open = true;
    await tick();
    d.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
    d.querySelector('summary')?.focus({ preventScroll: true });
  }

  function cutList(idx: number[]) {
    const n = idx.map((i) => i + 1);
    return n.length === 1 ? `${n[0]}` : `${n.slice(0, -1).join(', ')} and ${n[n.length - 1]}`;
  }

  onMount(() => {
    decoder = new Decoder();
    decoder.on((m) => {
      if (m.type === 'progress') loadProgress = { ...loadProgress, [m.name]: m.p };
      if (m.type === 'stage') { stage = m.name; announce = STAGES.find((x) => x[0] === m.name)?.[1] ?? ''; }
      if (m.type === 'matchProgress') matchPct = Math.round(m.p * 100);
    });
    decoder.ready.then((b) => { backend = b; modelsReady = true; readyAt = performance.now(); }).catch((e) => {
      errorText = String(e.message ?? e);
      phase = 'fatal';
    });
    const onPaste = (e: ClipboardEvent) => {
      const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith('image/'));
      if (f) start(f);
    };
    window.addEventListener('paste', onPaste);
    return () => {
      photoRequest++;
      releasePhotos();
      window.removeEventListener('paste', onPaste);
    };
  });

  function releasePhotos() {
    for (const url of new Set([fileUrl, ...shots.map(s => s.url)])) {
      if (url) URL.revokeObjectURL(url);
    }
  }

  async function focusOutcome() {
    await tick();
    outcomeHeading?.focus();
  }

  async function start(f: Blob) {
    if (addingSide) return addSide(f);
    const request = ++photoRequest;
    releasePhotos();
    shots = [];
    active = 0;
    readingSide = false;
    sideNote = '';
    undoType = null;
    picking = false;
    pickNote = '';
    file = f;
    fileUrl = URL.createObjectURL(f);
    phase = 'working';
    stage = 'find';
    matchPct = 0;
    result = null;
    chosen = null;
    selected = null;
    evidence = 'photo';
    familyChoice = 'auto';
    announce = 'Reading your key';
    try {
      const r = await decoder.run(f);
      if (request !== photoRequest) return;
      result = r;
      decodes = r.decodes;
      if (decodes.length) shots = [{ file: f, url: fileUrl, result: r }];
      if (!decodes.length) {
        phase = 'nokey';
        announce = 'No readable key in this photo';
      } else {
        choose(decodes[0]);
        pool = decodes;
        phase = 'result';
        announce = `${familyById(decodes[0].family)?.name}, code ${decodes[0].codes.join(' ')}, ${verdictText().toLowerCase()}`;
      }
    } catch (e: any) {
      if (request !== photoRequest) return;
      errorText = e.message ?? String(e);
      phase = 'error';
    }
    focusOutcome();
  }

  function show(i: number) {
    active = i;
    file = shots[i].file;
    fileUrl = shots[i].url;
    result = shots[i].result;
    decodes = shots[i].result.decodes;
    familyChoice = 'auto';
    undoType = null;
    choose(decodes[0]);
    pool = decodes;
  }

  async function addSide(f: Blob) {
    addingSide = false;
    if (shots.length !== 1 || readingSide) return;
    const request = photoRequest;
    readingSide = true;
    sideNote = 'Reading the other side';
    announce = sideNote;
    try {
      const duplicate = await samePhoto(shots[0].file, f);
      if (request !== photoRequest) return;
      if (duplicate) {
        sideNote = 'That is the same photo. Your first result is unchanged. Choose a different photo of the other side.';
        announce = sideNote;
        return;
      }
      const r = await decoder.run(f);
      if (request !== photoRequest) return;
      if (!r.decodes.length) {
        sideNote = "Couldn't find the key in that photo, so this result still uses the first one.";
        announce = sideNote;
        return;
      }
      shots = [...shots, { file: f, url: URL.createObjectURL(f), result: r }];
      const best = shots[0].result.decodes[0].score <= shots[1].result.decodes[0].score ? 0 : 1;
      if (!edited && familyChoice === 'auto' && selected === null) show(best);
      sideNote = '';
      announce = `${comparisonNote} Showing the ${active === 0 ? 'first' : 'second'} photo.`;
    } catch (e: any) {
      if (request !== photoRequest) return;
      sideNote = `The second photo could not be processed. Your first result is unchanged. ${e.message ?? e}`;
      announce = sideNote;
    } finally {
      if (request === photoRequest) readingSide = false;
    }
  }

  function otherSide() {
    addingSide = true;
    isTouch ? takePhoto() : chooseFile();
  }

  function choose(d: Decode) {
    chosen = d;
    codes = [...d.codes];
    selected = null;
  }

  let undoType = $state<{ family: string; decode: Decode; codes: number[]; pool: Decode[] } | null>(null);
  let familyReq = 0;
  async function onFamily(id: string) {
    if (!result || !chosen) return;
    const req = ++familyReq;
    const forResult = result;
    const prev = { family: familyChoice, decode: chosen, codes: [...codes], pool };
    let rows: Decode[] = decodes;
    if (id !== 'auto') {
      // A brand narrows the search to that brand's key types (the fit then decides the number of cuts);
      // a single type is always fitted with the full search.
      const want = id.startsWith('brand:') ? FAMILIES.filter((f) => f.brand === id.slice(6)).map((f) => f.id) : id;
      try {
        rows = await decoder.redecode(result.top, result.bot, want, result.pxPerBh, result.farOffset, stampDigits(result));
      } catch (err) {
        if (req !== familyReq || result !== forResult) return;
        errorText = err instanceof Error ? err.message : String(err);
        phase = 'error';
        announce = 'The decoder could not finish processing this photo';
        await focusOutcome();
        return;
      }
    }
    if (req !== familyReq || result !== forResult) return; // a newer choice or photo replaced this one
    const next = rows[0];
    if (!next) {
      announce = 'That key type does not fit this blade';
      return;
    }
    familyChoice = id;
    undoType = edited && !usingAlt ? prev : null;
    choose(next);
    pool = rows;
    announce = `${familyById(next.family)?.name}, code ${next.codes.join(' ')}`;
    // On a phone the select sits below the photo, out of sight of the reading it just changed.
    if (isNarrow) {
      await tick();
      outcomeHeading?.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
    }
  }
  function undoTypeChange() {
    if (!undoType) return;
    familyReq++; // a pending key-type change must not overwrite the undo
    familyChoice = undoType.family;
    chosen = undoType.decode;
    codes = undoType.codes;
    pool = undoType.pool;
    undoType = null;
  }

  function step(i: number, dir: number) {
    if (!fam) return;
    const j = fam.codes.indexOf(codes[i]) + dir;
    if (j < 0 || j >= fam.codes.length) return;
    codes[i] = fam.codes[j];
    announce = `Cut ${i + 1} set to ${codes[i]}`;
  }

  function onDigitKey(e: KeyboardEvent, i: number) {
    if (e.key === 'ArrowUp') { step(i, -1); e.preventDefault(); }
    if (e.key === 'ArrowDown') { step(i, 1); e.preventDefault(); }
  }

  // Depths of 10 and up (Lockwood) would run together, so those codes keep a space between cuts.
  const codeText = (cs: number[]) => cs.join(cs.some((c) => c > 9) ? ' ' : '');

  let copied = $state(false);
  async function copy() {
    await navigator.clipboard.writeText(codeText(codes));
    copied = true;
    announce = 'Code copied';
    setTimeout(() => (copied = false), 1600);
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    dragging = false;
    const f = [...(e.dataTransfer?.files ?? [])].find((x) => x.type.startsWith('image/'));
    if (f) start(f);
  }

  function pickFile(e: Event) {
    const el = e.currentTarget as HTMLInputElement;
    const f = el.files?.[0];
    if (f) start(f);
    else addingSide = false;
    el.value = '';
  }

  async function doneEditing() {
    const i = selected;
    selected = null;
    await tick();
    if (i !== null) (document.querySelectorAll('.cut')[i] as HTMLElement | undefined)?.focus();
  }

  function changeType() {
    const el = document.getElementById('family');
    el?.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'center' });
    el?.focus({ preventScroll: true });
  }

  // A photo with several keys: a tap in the whole-photo view reads the key nearest the tap. The
  // locator looks around the point with a preference for landmarks near it, scaled by the size of
  // the key read first (keys in one photo are about the same size).
  let picking = $state(false);
  let pickNote = $state('');
  async function pickKey(x: number, y: number) {
    if (!result || picking) return;
    const shot = shots[active];
    if (!shot) return;
    const [, sb, bt] = result.landmarks;
    const blade = Math.hypot(bt[0] - sb[0], bt[1] - sb[1]);
    const sigma = Math.max(0.55 * blade, 0.06 * Math.min(result.width, result.height));
    const request = ++photoRequest;
    picking = true;
    pickNote = '';
    announce = 'Reading the key you picked';
    try {
      const r = await decoder.run(shot.file, undefined, { x, y, sigma });
      if (request !== photoRequest) return;
      if (!r.decodes.length) {
        pickNote = `No key could be read there. ${isTouch ? 'Tap' : 'Click'} the middle of a blade.`;
        announce = pickNote;
        return;
      }
      // The tapped key replaces this reading; a photo of the other side belonged to the previous key.
      for (const s of shots) if (s !== shot) URL.revokeObjectURL(s.url);
      shots = [{ file: shot.file, url: shot.url, result: r }];
      active = 0;
      file = shot.file;
      fileUrl = shot.url;
      result = r;
      decodes = r.decodes;
      familyChoice = 'auto';
      undoType = null;
      sideNote = '';
      choose(decodes[0]);
      pool = decodes;
      announce = `${familyById(decodes[0].family)?.name}, code ${decodes[0].codes.join(' ')}, ${verdictText().toLowerCase()}`;
      pickNote = 'Showing the key you picked.';
      focusOutcome();
    } catch (e: any) {
      if (request !== photoRequest) return;
      pickNote = `That key could not be read. ${e.message ?? e}`;
      announce = pickNote;
    } finally {
      if (request === photoRequest) picking = false;
    }
  }

  function takePhoto() { cameraInput.click(); }
  function chooseFile() { libraryInput.click(); }
</script>

{#snippet sides()}
  {#if shots.length < 2 && confirmedBy !== 'stamp' && (tier !== 'low' || twoReadings)}
    <div class="sides" class:first={sideFirst}>
      <button class="wide {sideFirst ? 'primary' : 'secondary'}" onclick={otherSide} disabled={readingSide}>
        {readingSide ? 'Reading the other side' : 'Add a photo of the other side'}
      </button>
      {#if sideNote && !readingSide}<p class="fine">{sideNote}</p>{/if}
    </div>
  {/if}
{/snippet}

{#snippet stepper()}
  {#if selected !== null && fam}
    <div class="stepper" role="group" aria-label={`Adjust cut ${selected + 1}`}>
      <span class="stepper-label">Cut {selected + 1}</span>
      <button class="step" onclick={() => step(selected!, -1)} disabled={codes[selected] === fam.codes[0]}>Shallower</button>
      <button class="step" onclick={() => step(selected!, 1)} disabled={codes[selected] === fam.codes[fam.codes.length - 1]}>Deeper</button>
      <button class="step ghost" onclick={doneEditing}>Done</button>
    </div>
  {/if}
{/snippet}

<svelte:window
  ondragover={(e) => { e.preventDefault(); dragging = true; }}
  ondragleave={(e) => { if (!e.relatedTarget) dragging = false; }}
  ondrop={onDrop}
/>

<input bind:this={cameraInput} class="visually-hidden" type="file" accept="image/*" capture="environment" onchange={pickFile} oncancel={() => addingSide = false} tabindex="-1" aria-hidden="true" />
<input bind:this={libraryInput} class="visually-hidden" type="file" accept="image/*" onchange={pickFile} oncancel={() => addingSide = false} tabindex="-1" aria-hidden="true" />
<p class="visually-hidden" role="status" aria-live="polite">{announce}</p>

<header class="masthead">
  <div class="inner">
    <div class="brand">
      <svg viewBox="0 0 34 16" width="34" height="16" aria-hidden="true">
        <path d="M2.5 2 H9 L11 5 H13 L15 8 L17.5 5.5 L20 8.5 L22.5 5 L25 8 L27.5 5.5 L31.5 9.5 L29.5 12 H11 L9 14 H2.5 A1.5 1.5 0 0 1 1 12.5 V3.5 A1.5 1.5 0 0 1 2.5 2 Z"
          fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" />
        <circle cx="5" cy="8" r="1.6" fill="currentColor" />
      </svg>
      <span>LockDecoder</span>
    </div>
    <p class="status" data-ready={modelsReady}>
      {#if phase === 'fatal'}
        Unavailable
      {:else if !modelsReady}
        Preparing decoder{loadPct > 0 && loadPct < 100 ? ` ${loadPct}%` : ''}
      {/if}
    </p>
  </div>
</header>

<main>
  {#if phase === 'empty'}
    <section class="intake" class:dragging>
      <div class="intro">
        <h1>Read a key's cuts from a photo.</h1>
        <p class="lede">Get the key type and the depth of every cut.</p>
        <p class="scope">Door and padlock keys from Schlage, Kwikset and {BRANDS.length - 2} other brands. Not car keys.</p>
      </div>
      <div class="action">
        {#if isTouch}
          <button class="primary big" onclick={takePhoto}>Take a photo</button>
          <button class="secondary big" onclick={chooseFile}>Choose from library</button>
        {:else}
          <button class="primary big" onclick={chooseFile}>{dragging ? 'Drop to decode' : 'Choose a photo'}</button>
        {/if}
        <p class="fine">{isTouch ? 'Your photo never leaves this device.' : 'Or drop or paste a photo. It never leaves this device.'}</p>
      </div>
      <figure class="plate">
        <KeyDrawing active={dragging} />
        <figcaption><span class="fig">Fig. 1</span> Schlage SC1, code 36152</figcaption>
      </figure>
      <ol class="tips" aria-label="How to take the photo">
        <li>Lay the key flat, fingers off the blade</li>
        <li>Shoot straight down</li>
        <li>Fill the frame, cut edge sharp</li>
      </ol>
    </section>
  {:else if phase === 'working'}
    <section class="result working" aria-busy="true">
      <div class="readout">
        <h1 class="working-title">Reading your key</h1>
        <ol class="stages">
          <li class:done={modelsReady} class:active={!modelsReady} aria-current={!modelsReady ? 'step' : undefined}>Preparing the decoder{!modelsReady && loadPct > 0 && loadPct < 100 ? ` (${loadPct}%)` : ''}</li>
          {#each STAGES as [key, label], i}
            {@const cur = modelsReady ? STAGES.findIndex((s) => s[0] === stage) : -1}
            <li class:done={i < cur} class:active={i === cur} aria-current={i === cur ? 'step' : undefined} data-key={key}>{label}{key === 'match' && i === cur && matchPct > 0 ? ` ${matchPct}%` : ''}</li>
          {/each}
        </ol>
      </div>
      <div class="evidence">
        {#if fileUrl}<img src={fileUrl} alt="" class="working-photo" />{/if}
      </div>
    </section>
  {:else if phase === 'nokey' || phase === 'error'}
    <section class="problem">
      <div>
        <h1 tabindex="-1" bind:this={outcomeHeading}>{phase === 'nokey' ? 'No readable key in this photo.' : 'The decoder could not finish.'}</h1>
        <p class="lede small">{phase === 'nokey' ? 'Lay the key flat with fingers off the blade and shoot straight down, filling the frame. Car keys and laser-cut keys are not supported.' : 'Try again, or reload the page.'}</p>
        {#if phase === 'error'}<details class="fine"><summary>More information</summary>{errorText}</details>{/if}
        <div class="actions">
          {#if isTouch}
            <button class="primary" onclick={takePhoto}>Take another photo</button>
            <button class="secondary" onclick={chooseFile}>Choose from library</button>
          {:else}
            <button class="primary" onclick={chooseFile}>Choose another photo</button>
          {/if}
        </div>
      </div>
      {#if fileUrl}<figure class="submitted"><img src={fileUrl} alt="Submitted key" class="thumb" /></figure>{/if}
    </section>
  {:else if phase === 'fatal'}
    <section class="problem">
      <div>
        <h1>The decoder could not start.</h1>
        <p class="lede small">The models did not load. Reload to try again.</p>
        <details class="fine"><summary>More information</summary>{errorText}</details>
        <div class="actions"><button class="primary" onclick={() => location.reload()}>Reload decoder</button></div>
      </div>
    </section>
  {:else if phase === 'result' && result && chosen && file}
    <section class="result">
      <div class="readout">
        <p class="kind"><span class="kind-label">{familyChoice === 'auto' ? 'Estimated type' : 'Selected type'}</span>
          <span class="kind-name">{fam?.name}</span>
          <button class="link change" onclick={changeType} aria-label="Change the key type">Change</button></p>
        <h1 class="verdict {confirmedBy ? 'confirmed' : tier}" tabindex="-1" bind:this={outcomeHeading}
          aria-describedby={shots.length === 2 && !agree ? 'comparison' : undefined}>
          {#if twoReadings}Two readings fit{:else if edited}Original reading: {originalText()}{:else}{verdictText()}{/if}
        </h1>
        <div class="facts">
          {#if chosen.stamped}<p class="note">The code stamped on the key fits the traced cuts{edited ? ' (before your edits)' : ''}.</p>{/if}
          {#if shots.length === 2 && !agree}<p class="note" id="comparison">{comparisonNote}</p>{/if}
          {#if !confirmedBy}
            <p class="note">{reasonText()} <button class="link" onclick={showReliability}>How sure is this?</button></p>
          {/if}
        </div>

        <div class="code {tier}" role="group" aria-label="Bitting code, cut 1 nearest the head">
          {#each codes as c, i}
            <button
              class="cut"
              class:weak={weakCuts.includes(i)}
              class:changed={c !== chosen.codes[i] && !usingAlt}
              class:differs={twoReadings && altDiff.includes(i)}
              class:sel={selected === i}
              role="spinbutton"
              aria-valuenow={c}
              aria-valuemin={fam?.codes[0]}
              aria-valuemax={fam?.codes[fam.codes.length - 1]}
              aria-label={`Cut ${i + 1}${weakCuts.includes(i) || (twoReadings && altDiff.includes(i)) ? ', check this cut' : ''}${c !== chosen.codes[i] && !usingAlt ? ', edited' : ''}`}
              onclick={() => { selected = selected === i ? null : i; selectedFrom = 'digit'; if (selected !== null) evidence = 'gauge'; }}
              onkeydown={(e) => onDigitKey(e, i)}
            >
              <span class="pos">{i + 1}</span>
              <span class="digit">{c}</span>
            </button>
          {/each}
        </div>

        {#if twoReadings}
          <button class="alt-reading" onclick={switchReading}
            aria-label={`Switch to ${codeText(otherReading)}, which changes cut${altDiff.length > 1 ? 's' : ''} ${cutList(altDiff)}`}>
            <span class="or">or</span>
            {#each otherReading as c, i}<span class="d" class:differs={altDiff.includes(i)}>{c}</span>{/each}
            <span class="use">Use this reading</span>
          </button>
        {/if}

        <div class="editrow">
          {#if selected !== null && fam && !(isNarrow && selectedFrom === 'gauge')}
            {@render stepper()}
          {:else if edited}
            <p class="note">Edited. <button class="link" onclick={() => (codes = [...chosen!.codes])}>Restore</button></p>
          {/if}
        </div>

        {#if tooSmall || tilted}
          <div class="caution" class:soft={!tooSmall} role="note">
            {#if tooSmall}<p><strong>The key is too small in this photo.</strong> Move closer.</p>{/if}
            {#if tilted}<p>Tilted about {Math.round(tiltDeg)}°. Lay the key flat for a clearer read.</p>{/if}
          </div>
        {/if}
      </div>

      <div class="controls">
        {#if sideFirst}{@render sides()}{/if}
        <div class="actions">
          {#if tier === 'low' && !twoReadings}
            <button class={sideFirst ? 'secondary' : 'primary'} onclick={isTouch ? takePhoto : chooseFile}>Retake photo</button>
            <button class="secondary" onclick={copy}>{copied ? 'Copied' : edited ? 'Copy edited code' : 'Copy estimate'}</button>
          {:else}
            <button class={sideFirst ? 'secondary' : 'primary'} onclick={copy}>{copied ? 'Copied' : edited && !usingAlt ? 'Copy edited code' : 'Copy code'}</button>
            <button class="secondary" onclick={isTouch ? takePhoto : chooseFile}>New photo</button>
          {/if}
        </div>
        {#if isTouch}<p class="note lib"><button class="link" onclick={chooseFile}>Choose from library</button></p>{/if}
        {#if !sideFirst}{@render sides()}{/if}
      </div>

      <div class="type">
        <label for="family">Key type</label>
        <select id="family" value={familyChoice} onchange={(e) => onFamily((e.currentTarget as HTMLSelectElement).value)}>
          <option value="auto">Auto: {familyById(decodes[0].family)?.name}</option>
          {#each BRANDS as [brand, types]}
            <optgroup label={brand}>
              {#if types.length > 1}<option value={`brand:${brand}`}>Any {brand} key, best fit</option>{/if}
              {#each types as f}
                <option value={f.id}>{f.name}{f.status !== 'verified' ? ', provisional spec' : ''}</option>
              {/each}
            </optgroup>
          {/each}
        </select>
        {#if undoType}
          <p class="fine">Your edits were replaced. <button class="link" onclick={undoTypeChange}>Undo</button></p>
        {/if}
        {#if fam && fam.status !== 'verified'}
          <p class="fine">Provisional spec: depths may be off by one.</p>
        {/if}
        {#if tier !== 'high' && alternatives.length && familyChoice === 'auto'}
          <p class="alts-title">Other candidates</p>
          <ul class="alts">
            {#each alternatives as a}
              <li><button onclick={() => onFamily(a.family)}><span>{familyById(a.family)?.name}</span><span class="mono">{codeText(a.codes)}</span></button></li>
            {/each}
          </ul>
        {/if}
      </div>

      <div class="evidence">
        {#if shots.length === 2}
          <div class="switch shots" role="group" aria-label="Which photo">
            {#each shots as s, i}
              <button aria-pressed={active === i} class:on={active === i} onclick={() => show(i)}>
                <img src={s.url} alt="" /> {i === 0 ? 'First side' : 'Other side'}
              </button>
            {/each}
          </div>
        {/if}
        <div class="switch" role="group" aria-label="Evidence view">
          <button aria-pressed={evidence === 'photo'} class:on={evidence === 'photo'} onclick={() => (evidence = 'photo')}>Photo</button>
          <button aria-pressed={evidence === 'gauge'} class:on={evidence === 'gauge'} onclick={() => (evidence = 'gauge')}>Cut gauge</button>
        </div>
        {#if evidence === 'photo'}
          {#key file}
            <PhotoView {file} M={result.M} decode={chosen} {codes} width={result.width} height={result.height} {selected} weak={weakCuts}
              onpick={pickKey} {picking} {pickNote} />
          {/key}
        {:else}
          {#key result}<GaugeStrip crop={result.crop} top={result.top} decode={chosen} {codes} {selected} weak={weakCuts}
            onselect={(i: number) => { selected = i; selectedFrom = 'gauge'; }}
            onpick={(i: number, c: number) => { codes[i] = c; announce = `Cut ${i + 1} set to ${c}`; }} />{/key}
          {#if isNarrow && selectedFrom === 'gauge'}<div class="below-gauge">{@render stepper()}</div>{/if}
        {/if}
      </div>
    </section>
  {/if}
  {#if debug && result}
    <p class="debug">{debugLine(result)}</p>
  {/if}
</main>

{#if phase !== 'working'}
<footer>
  <div class="inner">
    <p>{phase === 'empty' ? 'Decode only keys you own.' : 'Photos stay on your device. Decode only keys you own.'}</p>
    <details class="supported">
      <summary>Supported key types ({FAMILIES.length} single-sided pin tumbler)</summary>
      <p class="supported-list">
        <strong>Verified:</strong> {FAMILIES.filter((f) => f.status === 'verified').map((f) => f.name).join(' · ')}.
        <strong>Provisional:</strong> {FAMILIES.filter((f) => f.status !== 'verified').map((f) => f.name).join(' · ')}.
        Automotive double-sided and laser/track keys are not supported.
      </p>
    </details>
    <details class="supported" id="reliability">
      <summary>How often is a reading right?</summary>
      <div class="supported-list">
        <p>Share of readings that were exactly right, on keys with known codes:</p>
        <dl class="rates">
          <dt>Photos of keys found online ({RATES.photos} photos, many at an angle or in poor light)</dt><dd>{RATES.auto}%</dd>
          <dt class="sub">with the key type picked by hand</dt><dd>{RATES.given}%</dd>
          <dt class="sub" class:current={rateRow === 'high'}>readings marked Probably right{#if rateRow === 'high'}<span class="this"> (this reading)</span>{/if}</dt><dd class:current={rateRow === 'high'}>{RATES.high}%</dd>
          <dt class="sub" class:current={rateRow === 'likely'}>readings marked Unsure{#if rateRow === 'likely'}<span class="this"> (this reading)</span>{/if}</dt><dd class:current={rateRow === 'likely'}>{RATES.medium}%</dd>
          <dt class="sub" class:current={rateRow === 'low'}>readings marked Rough estimate{#if rateRow === 'low'}<span class="this"> (this reading)</span>{/if}</dt><dd class:current={rateRow === 'low'}>{RATES.low}%</dd>
          <dt>Clear photos taken straight down (368 photos of Schlage keys, KeyNet dataset)</dt><dd>99%</dd>
        </dl>
        <p>A matching stamped code, or a photo of the other side that agrees, is the strongest check.</p>
        {#if phase === 'result'}<p class="back"><button class="link" onclick={focusOutcome}>Back to the reading</button></p>{/if}
      </div>
    </details>
    <p class="source"><a href="https://github.com/Adamkadaban/LockDecoder" target="_blank" rel="noopener">Source code on GitHub<span class="visually-hidden">{' '}(opens in a new tab)</span></a></p>
  </div>
</footer>
{/if}

<style>
  .inner { max-width: 1180px; margin: 0 auto; padding: 0 clamp(1rem, 4vw, 2.5rem); }
  .masthead .inner { display: flex; align-items: center; justify-content: space-between; padding-top: 1rem; padding-bottom: 1rem; position: relative; }
  .masthead .inner::after, footer .inner::before { content: ''; position: absolute; left: clamp(1rem, 4vw, 2.5rem); right: clamp(1rem, 4vw, 2.5rem); border-top: 1px solid var(--rule); }
  .masthead .inner::after { bottom: 0; }
  footer .inner::before { top: 0; }
  .brand { display: flex; align-items: center; gap: 0.6rem; font-weight: 640; letter-spacing: -0.01em; font-size: 1.05rem; }
  .brand svg { color: var(--ink); }
  .status { margin: 0; font-family: var(--mono); font-size: 0.75rem; letter-spacing: 0.04em; color: var(--muted); }

  .debug { margin: 2rem 0 0; font-family: var(--mono); font-size: 0.75rem; color: var(--muted); overflow-wrap: anywhere; }
  main { flex: 1; width: 100%; max-width: 1180px; margin: 0 auto; padding: 1.5rem clamp(1rem, 4vw, 2.5rem) 3rem; }
  h1 { font-size: clamp(1.75rem, 3.6vw, 2.5rem); line-height: 1.12; letter-spacing: -0.02em; margin: 0 0 0.7rem; font-weight: 680; text-wrap: balance; }
  .problem h1 { font-size: 1.7rem; }
  h1:focus { outline: none; }
  .lede { font-size: 1.1rem; color: var(--ink-2); max-width: 44ch; margin: 0 0 1.6rem; }
  .lede.small { font-size: 1rem; }
  .fine { font-size: 0.85rem; color: var(--muted); max-width: 62ch; margin: 0.35rem 0 0; }

  /* Empty state: a spec sheet. Headline and action, the drawing as the figure, then the tips. */
  .intake { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(260px, 0.75fr); grid-template-areas: 'intro action' 'plate plate' 'tips tips';
    gap: 0 4rem; align-items: end; padding-top: clamp(1rem, 4vh, 2.5rem); }
  .intro { grid-area: intro; }
  .intake h1 { font-size: clamp(2.2rem, 5vw, 3.6rem); line-height: 1.02; letter-spacing: -0.035em; font-weight: 620; max-width: 13ch; margin-bottom: 1rem; }
  .intake .lede { margin-bottom: 0; }
  .scope { margin: 0.7rem 0 0; font-size: 0.92rem; color: var(--muted); max-width: 52ch; }
  .action { grid-area: action; display: grid; gap: 0.6rem; padding-bottom: 0.15rem; }
  .action .fine { margin: 0.1rem 0 0; text-align: center; max-width: none; }
  .plate { grid-area: plate; margin: clamp(1.8rem, 5vh, 3rem) 0 0; padding: clamp(1rem, 3vw, 2rem) 0 1rem;
    border-top: 1px solid var(--rule-strong); border-bottom: 1px solid var(--rule); transition: background 0.2s; }
  .dragging .plate { background: var(--paper-2); }
  .plate :global(.key) { max-width: 780px; margin: 0 auto; }
  .plate figcaption { max-width: 780px; margin: 1.4rem auto 0; display: grid; grid-template-columns: 5.5rem minmax(0, 1fr); font-size: 0.88rem; color: var(--ink-2); }
  .fig { font-family: var(--mono); font-weight: 600; color: var(--ink); text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.78rem; padding-top: 0.12rem; }
  .tips { grid-area: tips; list-style: none; counter-reset: tip; padding: 0; margin: 1.6rem 0 0; display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.5rem 2.5rem; }
  .tips li { counter-increment: tip; color: var(--ink); font-size: 0.95rem; font-weight: 500; display: grid; grid-template-columns: 2.6rem minmax(0, 1fr); align-items: baseline; }
  .tips li::before { content: '0' counter(tip); font-family: var(--mono); font-size: 0.78rem; font-weight: 600; color: var(--brass-text); letter-spacing: 0.06em; }

  .primary, .secondary { border-radius: 6px; padding: 0.7rem 1.15rem; font-weight: 600; min-height: 44px; }
  .primary { background: var(--ink); color: var(--paper); border: 0; }
  .primary:hover { background: #000; }
  .secondary { background: none; border: 1px solid var(--rule-strong); }
  .secondary:hover { border-color: var(--ink-2); }
  .big { font-size: 1.02rem; padding: 0.85rem 1.2rem; min-height: 52px; }
  .link { background: none; border: 0; padding: 0; color: var(--ink-2); text-decoration: underline; text-underline-offset: 3px; font-size: inherit; }
  .link:hover { color: var(--ink); }
  .link:focus-visible, .alt-reading:focus-visible { outline: 2px solid var(--ink); outline-offset: 2px; }

  /* Working */
  .working-title { font-size: 1.6rem; }
  .stages { list-style: none; counter-reset: stage; padding: 0; margin: 0.8rem 0 0; display: grid; gap: 0; border-top: 1px solid var(--rule); }
  .stages li { counter-increment: stage; display: grid; grid-template-columns: 2.5ch minmax(0, 1fr) auto;
    align-items: baseline; column-gap: 0.7rem; padding: 0.55rem 0.65rem; border-inline-start: 4px solid transparent;
    border-bottom: 1px solid var(--rule); color: var(--muted); }
  .stages li::before { content: '0' counter(stage); font-family: var(--mono); font-size: 0.78rem; font-weight: 600; letter-spacing: 0.06em; }
  .stages li.done { color: var(--ink-2); }
  .stages li.done::after { content: 'done'; font-family: var(--mono); font-size: 0.8rem; color: var(--ink-2); }
  .stages li.active { color: var(--ink); font-weight: 600; border-inline-start-color: var(--brass); }
  .working-photo { display: block; max-width: 100%; max-height: 70vh; object-fit: contain; border-radius: 4px; opacity: 0.85; }

  /* Problem */
  .problem { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 2rem 3.5rem; align-items: start; padding-top: clamp(1rem, 4vh, 2.5rem); }
  .problem h1 { max-width: 20ch; }
  .submitted { margin: 0; justify-self: end; }
  .thumb { display: block; max-width: 100%; max-height: 45vh; border-radius: 4px; }
  .actions { display: flex; gap: 0.7rem; flex-wrap: wrap; margin: 1.8rem 0 0; }
  .controls .actions { margin-top: 1.4rem; }
  details summary { cursor: pointer; }

  /* Result: answer first, evidence beside it, inspection below. */
  .result { display: grid; grid-template-columns: minmax(300px, 25rem) minmax(0, 1fr); grid-template-areas: 'readout evidence' 'controls evidence' 'type evidence';
    grid-template-rows: auto auto 1fr; gap: 0 3.5rem; align-items: start; padding-top: 0.5rem; }
  .readout { grid-area: readout; }
  .controls { grid-area: controls; }
  .result > .type { grid-area: type; }
  .evidence { grid-area: evidence; min-width: 0; position: sticky; top: 1.5rem; }
  .working .evidence { position: static; }
  .switch { display: flex; gap: 1.6rem; border-bottom: 1px solid var(--rule); margin-bottom: 0.9rem; }
  .switch button { border: 0; background: none; padding: 0; min-height: 44px; font-size: 0.92rem; font-weight: 600; color: var(--muted); border-bottom: 2px solid transparent; margin-bottom: -1px; border-radius: 0; }
  .switch button:hover { color: var(--ink); }
  .switch button.on { color: var(--ink); border-bottom-color: var(--ink); }
  .facts { margin: -0.45rem 0 1rem; display: grid; gap: 0.15rem; }
  .facts:empty { display: none; }
  .facts .note { text-wrap: pretty; }
  /* A small label over the type name, so the verdict is the only bold line above the code. */
  .kind { display: grid; grid-template-columns: minmax(0, 1fr) auto; column-gap: 0.6rem; align-items: baseline; margin: 0 0 0.35rem; color: var(--ink); }
  .kind-label { grid-column: 1 / -1; font-family: var(--mono); font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink-2); }
  .kind-name { font-weight: 500; }
  .kind .change { font-size: 0.85rem; color: var(--muted); }
  .verdict { font-size: 1rem; letter-spacing: 0; margin: 0 0 0.9rem; display: flex; align-items: center; gap: 0.5rem; }
  .verdict::before { content: ''; width: 9px; height: 9px; border-radius: 50%; background: currentColor; flex: none; }
  .verdict.confirmed { color: var(--good); }
  /* Not confirmed: ink text, and a ring instead of the filled dot of a confirmed reading. */
  .verdict.high { color: var(--ink); }
  .verdict.high::before { background: none; box-shadow: inset 0 0 0 2px var(--good); }
  .verdict.likely { color: var(--brass-text); }
  .verdict.low { color: var(--warn); }

  .code { display: flex; gap: 0.15rem; margin: 0 0 0.3rem -0.35rem; }
  .cut { display: grid; justify-items: center; background: none; border: 0; border-radius: 8px; padding: 0.15rem 0.35rem 0.35rem; min-width: 44px; }
  .cut:hover { background: var(--paper-2); }
  .cut.sel { background: var(--paper-2); outline: 2px solid var(--ink); outline-offset: -2px; }
  .pos { font-size: 0.72rem; color: var(--muted); font-weight: 600; }
  .digit { font-family: var(--mono); font-size: clamp(2.8rem, 6.5vw, 4.2rem); font-weight: 600; line-height: 1.05; font-variant-numeric: tabular-nums; color: var(--ink); }
  .code.low .digit { font-weight: 500; }
  .cut.weak .pos { color: var(--warn); }
  .cut.weak .digit { text-decoration: underline 3px var(--warn); text-underline-offset: 6px; }
  .cut.changed .digit { color: var(--brass-text); }
  .cut.changed .pos::after { content: ' edited'; }

  .editrow { display: flex; align-items: center; margin-top: 0.2rem; }
  .editrow:empty { display: none; }
  .note { font-size: 0.85rem; color: var(--muted); margin: 0; }
  .note.lib { margin-top: 0.6rem; }
  .below-gauge { margin-top: 0.6rem; }
  .stepper { display: flex; align-items: center; gap: 0.45rem; flex-wrap: wrap; }
  .stepper-label { font-weight: 600; font-size: 0.9rem; min-width: 3.4rem; }
  .step { min-height: 44px; min-width: 96px; border: 1px solid var(--rule-strong); background: var(--paper); border-radius: 8px; font-weight: 600; }
  .step:hover:not(:disabled) { border-color: var(--ink); }
  .step:disabled { opacity: 0.4; cursor: default; }
  .step.ghost { min-width: 0; border-color: transparent; background: none; text-decoration: underline; text-underline-offset: 3px; }

  .caution { margin: 1.4rem 0 0; padding-left: 0.85rem; border-left: 3px solid var(--warn); color: var(--ink-2); font-size: 0.92rem; }
  .caution.soft { border-left-color: var(--brass); }
  .caution p { margin: 0; }
  .caution p + p { margin-top: 0.45rem; }
  .alt-reading { display: inline-flex; align-items: center; gap: 0.2rem; min-height: 48px; margin: 0.3rem 0 0 -0.35rem; padding: 0.2rem 0.4rem 0.2rem 0.5rem;
    background: none; border: 1px solid transparent; border-radius: 6px; font-family: var(--mono); font-size: 1.6rem; color: var(--ink-2); }
  .alt-reading:hover { border-color: var(--rule-strong); }
  .alt-reading .or { font-size: 0.85rem; color: var(--muted); margin-right: 0.35rem; font-family: var(--sans, inherit); }
  .alt-reading .d { min-width: 1.1ch; text-align: center; color: var(--ink); }
  .alt-reading .use { font-family: var(--sans); font-size: 0.85rem; font-weight: 600; color: var(--ink); border: 1px solid var(--rule-strong); border-radius: 6px; padding: 0.45rem 0.75rem; margin-left: 0.9rem; }
  .alt-reading:hover .use { border-color: var(--ink); }
  .alt-reading:hover .use { color: var(--ink); }
  .alt-reading .d.differs, .cut.differs .digit { text-decoration: underline 2px var(--warn); text-underline-offset: 5px; }
  .cut.differs .pos { color: var(--warn); }
  .caution strong { color: var(--ink); }

  .sides { margin-top: 1.1rem; }
  .sides.first { margin: 1.25rem 0 1rem; }
  .wide { width: 100%; }
  .switch.shots { margin-right: 0.5rem; }
  .switch.shots img { width: 22px; height: 22px; object-fit: cover; border-radius: 3px; vertical-align: middle; margin-right: 0.3rem; }
  .type { margin-top: 1.5rem; padding-top: 1rem; border-top: 1px solid var(--rule); }
  .type label, .alts-title { display: block; font-family: var(--mono); font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--ink-2); margin-bottom: 0.45rem; }
  select { width: 100%; font: inherit; padding: 0.55rem 2.2rem 0.55rem 0.7rem; min-height: 44px; border: 1px solid var(--rule-strong); border-radius: 6px; color: var(--ink);
    appearance: none; background: var(--paper) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8'%3E%3Cpath d='M1 1l5 5 5-5' fill='none' stroke='%2345423b' stroke-width='1.5'/%3E%3C/svg%3E") no-repeat right 0.85rem center; }
  .alts-title { margin: 1.2rem 0 0.2rem; }
  .alts { list-style: none; padding: 0; margin: 0; }
  .alts button { width: 100%; min-height: 44px; display: flex; justify-content: space-between; align-items: center; background: none; border: 0; border-bottom: 1px solid var(--rule); padding: 0 0.1rem; text-align: left; }
  .alts button:hover { background: var(--paper-2); }
  .mono { font-family: var(--mono); color: var(--ink-2); }


  footer .inner { padding-top: 1.1rem; padding-bottom: 1.4rem; position: relative; color: var(--muted); font-size: 0.82rem; }
  footer p { margin: 0; }
  /* On the notice's line at the right on wide screens; last, under the disclosures, on narrow ones. */
  footer .source { position: absolute; top: 1.1rem; right: clamp(1rem, 4vw, 2.5rem); }
  .source a { color: var(--ink-2); }
  .source a:hover { color: var(--ink); }
  .supported { margin-top: 0.45rem; }
  .supported summary { color: var(--ink-2); }
  .supported-list { margin-top: 0.4rem; line-height: 1.55; max-width: 92ch; }
  div.supported-list p { margin: 0; }
  .rates { display: grid; grid-template-columns: minmax(0, 56ch) max-content; column-gap: 2rem; row-gap: 0.15rem; margin: 0.45rem 0; }
  .rates dt { color: var(--ink-2); }
  .rates dt.sub { padding-left: 1.1rem; }
  .rates dd { margin: 0; font-family: var(--mono); font-variant-numeric: tabular-nums; text-align: right; color: var(--ink); }
  .rates .current { color: var(--ink); font-weight: 600; }
  .rates .this { font-weight: 400; color: var(--ink-2); }
  div.supported-list p.back { margin-top: 0.4rem; }
  .supported-list strong { color: var(--ink-2); font-weight: 600; }

  @media (max-width: 860px) {
    .intake { grid-template-columns: 1fr; grid-template-areas: 'intro' 'action' 'tips' 'plate'; gap: 1.5rem; padding-top: 0.5rem; }
    .plate { margin-top: 0.5rem; padding-left: 0; padding-right: 0; border-bottom: 0; }
    .tips { grid-template-columns: 1fr; gap: 1rem; margin-top: 0.5rem; }

    .below-gauge { margin-top: 0.6rem; }
    .result { grid-template-columns: 1fr; grid-template-areas: 'readout' 'controls' 'evidence' 'type'; gap: 1.5rem; }
    .sides.first { margin-top: 0; }
    .controls .actions { margin-top: 0; display: grid; grid-template-columns: 1fr 1fr; }
    .result > .type { margin-top: 0; }
    .evidence { position: static; }
    .problem { grid-template-columns: 1fr; }
    .submitted { justify-self: stretch; }
    .thumb { width: 100%; max-height: 28vh; object-fit: cover; }
    .problem .actions { display: grid; }
    footer .source { position: static; margin-top: 0.45rem; }
  }
</style>
