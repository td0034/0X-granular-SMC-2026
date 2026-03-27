/**
 * main.js — UI controller, waveform canvas, and application glue
 *
 * Orchestrates all user interaction for the zero-crossing granular synthesis
 * web demo. Manages two operating modes:
 *   - "single source" (same file for structure + corpus, classic playback)
 *   - "dual source"   (separate files, harmonic mix via CorpusManager)
 *
 * Key subsystems wired here:
 *   - File loading (drag-and-drop / file picker) → Web Worker splitting
 *   - Playback controls (diffusion, gain, rate, voices, filter, reverb)
 *   - Waveform canvas with zoom/scroll and pitch-class-coloured grain boundaries
 *   - Live output waveform (AnalyserNode data)
 *   - Tonnetz + Piano click-to-play (hit test → one-shot grain trigger)
 *   - Mic recording with live StreamingSplitter grain detection
 *   - Session save/load (ZIP of WAV files via jszip)
 *   - Pitch shifting (linear interpolation resampling → re-split)
 *   - Undo stack for parameter changes and sample removals
 *   - Keyboard shortcuts (Space=play/stop, R=record, 0-9=diffusion, Ctrl+Z=undo)
 */

import { AudioEngine } from './audio-engine.js';
import { TonnetzRenderer } from './tonnetz.js';
import { PianoRenderer } from './piano.js';
import { CorpusManager } from './corpus-manager.js';
import { encodeWav, encodeWavStereo } from './wav-utils.js';
import { UndoManager } from './undo-manager.js';
import { REFERENCE_DURATION, REFERENCE_MIDI, NOTE_NAMES, PITCH_HUES_255, hueToRgb } from './constants.js';

// ── State ──────────────────────────────────────────────────────
const state = {
  useSameForBoth: true,
  structure: { audioData: null, originalAudioData: null, sampleRate: 48000, grainMeta: [], stats: null, pitchShift: 0 },
  corpus: new CorpusManager(),
  playbackMode: 'classic',  // 'classic' or 'harmonic'
  isRecording: false,
  activeRecordTarget: null,  // 'single' | 'structure' | 'corpus'
  vizDirty: false,
};

let activeGrainIndex = 0;
let splitterWorker = null;

const engine = new AudioEngine();
const undoManager = new UndoManager();

// Track committed slider values for undo
const committedValues = {
  diffusion: 0, gain: 80, rate: 120, voices: 128,
  filter: 100, resonance: 0, reverb: 0,
};

// ── Note display helpers ──────────────────────────────────────
/** Fractional MIDI (no rounding) for tuner-style cents display. */
function durationToFractionalMidi(duration) {
  if (duration <= 0) return REFERENCE_MIDI;
  return REFERENCE_MIDI + 12 * Math.log2(REFERENCE_DURATION / duration);
}

function midiToNoteInfo(fractionalMidi) {
  const rounded = Math.round(fractionalMidi);
  const cents = Math.round((fractionalMidi - rounded) * 100);
  const pc = ((rounded % 12) + 12) % 12;
  const octave = Math.floor(rounded / 12) - 1;
  return { name: NOTE_NAMES[pc], octave, midi: rounded, cents, pitchClass: pc };
}

function updateNoteDisplay(grain) {
  if (!grain) {
    noteLetter.textContent = '--';
    noteLetter.style.color = 'var(--text-dim)';
    noteCents.textContent = '--';
    return;
  }
  const fMidi = durationToFractionalMidi(grain.duration);
  const info = midiToNoteInfo(fMidi);
  const hue = PITCH_HUES_255[info.pitchClass];
  const color = hueToRgb(hue);

  noteLetter.textContent = `${info.name}${info.octave}`;
  noteLetter.style.color = color;

  const sign = info.cents >= 0 ? '+' : '';
  noteCents.textContent = `MIDI ${info.midi}  ${sign}${info.cents}c`;
}

// ── DOM elements ───────────────────────────────────────────────
// Single-source drop zone
const dropArea = document.getElementById('drop-area');
const fileInput = document.getElementById('file-input');
const fileInfo = document.getElementById('file-info');
const fileName = document.getElementById('file-name');
const fileDuration = document.getElementById('file-duration');
const btnClear = document.getElementById('btn-clear');
const singleDrop = document.getElementById('single-drop');

// Dual-source drop zones
const dualDrop = document.getElementById('dual-drop');
const chkSameSource = document.getElementById('chk-same-source');
const structureDropArea = document.getElementById('structure-drop-area');
const structureFileInput = document.getElementById('structure-file-input');
const structureFileInfo = document.getElementById('structure-file-info');
const structureFileName = document.getElementById('structure-file-name');
const btnClearStructure = document.getElementById('btn-clear-structure');
const corpusDropArea = document.getElementById('corpus-drop-area');
const corpusFileInput = document.getElementById('corpus-file-input');
const corpusFileList = document.getElementById('corpus-file-list');
const corpusSummary = document.getElementById('corpus-summary');
const corpusTotal = document.getElementById('corpus-total');

// Waveform
const waveformSection = document.getElementById('waveform-section');
const waveformCanvas = document.getElementById('waveform-canvas');
const waveformCtx = waveformCanvas.getContext('2d');
const outputCanvas = document.getElementById('output-canvas');
const outputCtx = outputCanvas.getContext('2d');
const zoomSlider = document.getElementById('zoom-slider');
const scrollSlider = document.getElementById('scroll-slider');

// Controls
const controlsSection = document.getElementById('controls-section');
const diffusionSlider = document.getElementById('diffusion-slider');
const diffusionValue = document.getElementById('diffusion-value');
const gainSlider = document.getElementById('gain-slider');
const gainValue = document.getElementById('gain-value');
const rateSlider = document.getElementById('rate-slider');
const rateValue = document.getElementById('rate-value');
const voicesSlider = document.getElementById('voices-slider');
const voicesValue = document.getElementById('voices-value');
const filterSlider = document.getElementById('filter-slider');
const filterValue = document.getElementById('filter-value');
const resonanceSlider = document.getElementById('resonance-slider');
const resonanceValue = document.getElementById('resonance-value');
const reverbSlider = document.getElementById('reverb-slider');
const reverbValue = document.getElementById('reverb-value');
const btnPlay = document.getElementById('btn-play');
const btnStop = document.getElementById('btn-stop');
const btnUndo = document.getElementById('btn-undo');

// Visualisation
const vizSection = document.getElementById('viz-section');
const tonnetzCanvas = document.getElementById('tonnetz-canvas');
const pianoCanvas = document.getElementById('piano-canvas');
const histogramCanvas = document.getElementById('histogram-canvas');

// Note display
const noteLetter = document.getElementById('note-letter');
const noteCents = document.getElementById('note-cents');

// Stats
const statCount = document.getElementById('stat-count');
const statDurRange = document.getElementById('stat-dur-range');
const statDurMean = document.getElementById('stat-dur-mean');
const statMidiRange = document.getElementById('stat-midi-range');
const statPcCount = document.getElementById('stat-pc-count');
const statActive = document.getElementById('stat-active');

// Record buttons — single
const btnRecordSingle = document.getElementById('btn-record-single');
const btnStopRecordSingle = document.getElementById('btn-stop-record-single');
const recordStatusSingle = document.getElementById('record-status-single');

// Record buttons — structure
const btnRecordStructure = document.getElementById('btn-record-structure');
const btnStopRecordStructure = document.getElementById('btn-stop-record-structure');
const btnRerecordStructure = document.getElementById('btn-rerecord-structure');
const recordStatusStructure = document.getElementById('record-status-structure');

// Record buttons — corpus
const btnRecordCorpus = document.getElementById('btn-record-corpus');
const btnStopRecordCorpus = document.getElementById('btn-stop-record-corpus');
const recordStatusCorpus = document.getElementById('record-status-corpus');

// Corpus management
const corpusManage = document.getElementById('corpus-manage');
const btnCorpusClearLast = document.getElementById('btn-corpus-clear-last');
const btnCorpusClearAll = document.getElementById('btn-corpus-clear-all');

// Session controls
const btnDownloadSession = document.getElementById('btn-download-session');
const btnExportGrains = document.getElementById('btn-export-grains');
const btnExportMaster = document.getElementById('btn-export-master');
const sessionUploadInput = document.getElementById('session-upload-input');
const sessionStatus = document.getElementById('session-status');


// Pitch shift controls
const singlePitchShift = document.getElementById('single-pitch-shift');
const singlePitchSlider = document.getElementById('single-pitch-slider');
const singlePitchValue = document.getElementById('single-pitch-value');
const structurePitchShift = document.getElementById('structure-pitch-shift');
const structurePitchSlider = document.getElementById('structure-pitch-slider');
const structurePitchValue = document.getElementById('structure-pitch-value');

// Renderers
const tonnetz = new TonnetzRenderer(tonnetzCanvas);
const piano = new PianoRenderer(pianoCanvas);

// MIDI → grain index lookup (built when grains are ready)
let midiToGrainIndices = new Map();

// ── Source mode toggle ────────────────────────────────────────
chkSameSource.addEventListener('change', () => {
  state.useSameForBoth = chkSameSource.checked;
  if (state.useSameForBoth) {
    singleDrop.classList.remove('hidden');
    dualDrop.classList.add('hidden');
  } else {
    singleDrop.classList.add('hidden');
    dualDrop.classList.remove('hidden');
  }
});

// ── Helper: wire up a drop target ────────────────────────────
function wireDropTarget(area, input, onFiles) {
  area.addEventListener('dragover', (e) => {
    e.preventDefault();
    area.classList.add('drag-over');
  });
  area.addEventListener('dragleave', () => area.classList.remove('drag-over'));
  area.addEventListener('drop', (e) => {
    e.preventDefault();
    area.classList.remove('drag-over');
    onFiles(e.dataTransfer.files);
  });
  area.addEventListener('click', () => input.click());
  input.addEventListener('change', () => {
    if (input.files.length > 0) onFiles(input.files);
  });
}

// ── Helper: split audio in worker ────────────────────────────
function splitInWorker(audioData, sampleRate) {
  return new Promise((resolve) => {
    if (splitterWorker) splitterWorker.terminate();
    splitterWorker = new Worker('splitter.js');
    splitterWorker.onmessage = (e) => {
      if (e.data.type === 'result') resolve(e.data);
    };
    splitterWorker.postMessage({
      type: 'split', audioData, sampleRate, minSamples: 32,
    });
  });
}

// ── Helper: compute grain stats ──────────────────────────────
function computeGrainStats(grains, totalSamples) {
  const durations = grains.map(g => g.duration * 1000);
  durations.sort((a, b) => a - b);
  const midis = grains.map(g => g.midi);
  midis.sort((a, b) => a - b);
  const pcCounts = new Array(12).fill(0);
  grains.forEach(g => pcCounts[g.pitchClass]++);

  return {
    numGrains: grains.length,
    totalSamples,
    durationMinMs: durations[0] || 0,
    durationMaxMs: durations[durations.length - 1] || 0,
    durationMeanMs: durations.reduce((a, b) => a + b, 0) / (durations.length || 1),
    midiMin: midis[0] || 0,
    midiMax: midis[midis.length - 1] || 0,
    pitchClassCounts: pcCounts,
  };
}

// ── Single-source file loading ──────────────────────────────
wireDropTarget(dropArea, fileInput, (files) => loadSingleFile(files[0]));
btnClear.addEventListener('click', clearAll);

async function loadSingleFile(file) {
  if (!file) return;
  dropArea.classList.add('hidden');
  fileInfo.classList.remove('hidden');
  fileName.textContent = file.name;
  fileDuration.textContent = 'Loading...';

  try {
    await engine.init();
    const arrayBuffer = await file.arrayBuffer();
    const decoded = await engine.decodeAudio(arrayBuffer);
    const { audioData, sampleRate } = decoded;
    fileDuration.textContent = `${decoded.duration.toFixed(2)}s @ ${sampleRate}Hz — Splitting...`;

    const { grains, stats } = await splitInWorker(audioData, sampleRate);
    fileDuration.textContent = fileDuration.textContent.replace(' — Splitting...', '');

    // Store as structure
    state.structure = { audioData, originalAudioData: new Float32Array(audioData), sampleRate, grainMeta: grains, stats, pitchShift: 0 };

    // In single mode, also load into corpus
    state.corpus.clear();
    state.corpus.addFile(file.name, audioData, sampleRate, grains);

    // Load classic mode
    state.playbackMode = 'classic';
    engine.loadGrains(audioData, grains);
    onStructureReady();
    updateSessionButtons();
    singlePitchShift.classList.remove('hidden');
    singlePitchSlider.value = 0;
    singlePitchValue.textContent = '0 st';
  } catch (err) {
    fileDuration.textContent = `Error: ${err.message}`;
    console.error(err);
  }
}

// ── Dual-source: Structure ──────────────────────────────────
wireDropTarget(structureDropArea, structureFileInput, (files) => loadStructureFile(files[0]));
btnClearStructure.addEventListener('click', clearStructure);

async function loadStructureFile(file) {
  if (!file) return;
  structureDropArea.classList.add('hidden');
  structureFileInfo.classList.remove('hidden');
  structureFileName.textContent = file.name;

  try {
    await engine.init();
    const arrayBuffer = await file.arrayBuffer();
    const decoded = await engine.decodeAudio(arrayBuffer);
    const { audioData, sampleRate } = decoded;
    const { grains, stats } = await splitInWorker(audioData, sampleRate);

    state.structure = { audioData, originalAudioData: new Float32Array(audioData), sampleRate, grainMeta: grains, stats, pitchShift: 0 };

    engine.loadGrains(audioData, grains);

    onStructureReady();
    maybeLoadHarmonicMix();
    updateSessionButtons();
    btnRerecordStructure.classList.remove('hidden');
    structurePitchShift.classList.remove('hidden');
    structurePitchSlider.value = 0;
    structurePitchValue.textContent = '0 st';
  } catch (err) {
    structureFileName.textContent = `Error: ${err.message}`;
    console.error(err);
  }
}

function clearStructure() {
  if (state.structure.audioData) {
    undoManager.push({
      type: 'sampleRemoval', subtype: 'clearStructure',
      data: {
        structure: { ...state.structure, audioData: new Float32Array(state.structure.audioData) },
        structureName: structureFileName.textContent,
      },
    });
    btnUndo.disabled = false;
  }
  state.structure = { audioData: null, originalAudioData: null, sampleRate: 48000, grainMeta: [], stats: null, pitchShift: 0 };
  structureDropArea.classList.remove('hidden');
  structureFileInfo.classList.add('hidden');
  structureFileInput.value = '';
  btnRerecordStructure.classList.add('hidden');
  structurePitchShift.classList.add('hidden');
  hidePlaybackUI();
  updateSessionButtons();
}

// ── Dual-source: Corpus ─────────────────────────────────────
wireDropTarget(corpusDropArea, corpusFileInput, (files) => {
  for (const file of files) loadCorpusFile(file);
});

async function loadCorpusFile(file) {
  if (!file) return;
  try {
    await engine.init();
    const arrayBuffer = await file.arrayBuffer();
    const decoded = await engine.decodeAudio(arrayBuffer);
    const { audioData, sampleRate } = decoded;

    const result = await new Promise((resolve) => {
      const w = new Worker('splitter.js');
      w.onmessage = (e) => { if (e.data.type === 'result') { resolve(e.data); w.terminate(); } };
      w.postMessage({ type: 'split', audioData, sampleRate, minSamples: 32 });
    });

    state.corpus.addFile(file.name, audioData, sampleRate, result.grains);
    updateCorpusUI();
    maybeLoadHarmonicMix();
    updateSessionButtons();
  } catch (err) {
    console.error('Corpus file error:', err);
  }
}

function removeCorpusFile(index) {
  state.corpus.removeFile(index);
  updateCorpusUI();
  maybeLoadHarmonicMix();
  updateSessionButtons();
}

function updateCorpusUI() {
  corpusFileList.innerHTML = '';
  state.corpus.files.forEach((f, i) => {
    const div = document.createElement('div');
    div.className = 'corpus-file-entry';
    div.innerHTML = `<span>${f.name}</span>`;

    // Pitch shift slider for this corpus file
    const pitchDiv = document.createElement('div');
    pitchDiv.className = 'pitch-shift-control';
    pitchDiv.style.display = 'inline-flex';
    pitchDiv.style.marginLeft = '0.5rem';
    const slider = document.createElement('input');
    slider.type = 'range';
    slider.min = -12;
    slider.max = 12;
    slider.value = f.pitchShift || 0;
    slider.step = 1;
    slider.style.width = '80px';
    const label = document.createElement('span');
    label.textContent = `${f.pitchShift || 0} st`;
    let debounce = null;
    slider.addEventListener('input', () => {
      const st = parseInt(slider.value);
      label.textContent = `${st >= 0 ? '+' : ''}${st} st`;
      clearTimeout(debounce);
      debounce = setTimeout(() => applyCorpusPitchShift(i, st), 300);
    });
    pitchDiv.appendChild(slider);
    pitchDiv.appendChild(label);
    div.appendChild(pitchDiv);

    const btn = document.createElement('button');
    btn.className = 'btn-small';
    btn.textContent = 'x';
    btn.addEventListener('click', () => removeCorpusFile(i));
    div.appendChild(btn);
    corpusFileList.appendChild(div);
  });

  if (state.corpus.files.length > 0) {
    corpusSummary.classList.remove('hidden');
    corpusTotal.textContent = `${state.corpus.files.length} file${state.corpus.files.length > 1 ? 's' : ''}, ${state.corpus.totalGrains.toLocaleString()} grains`;
    corpusManage.classList.remove('hidden');
  } else {
    corpusSummary.classList.add('hidden');
    corpusManage.classList.add('hidden');
  }
}

// ── Corpus management buttons ───────────────────────────────
btnCorpusClearLast.addEventListener('click', () => {
  if (state.corpus.files.length === 0) return;
  const lastFile = state.corpus.files[state.corpus.files.length - 1];
  const saved = { name: lastFile.name, audioData: new Float32Array(lastFile.audioData), sampleRate: lastFile.sampleRate, grainMeta: lastFile.grainMeta };
  undoManager.push({ type: 'sampleRemoval', subtype: 'corpusClearLast', data: { files: [saved] } });
  btnUndo.disabled = false;
  state.corpus.removeFile(state.corpus.files.length - 1);
  updateCorpusUI();
  maybeLoadHarmonicMix();
  updateSessionButtons();
});

btnCorpusClearAll.addEventListener('click', () => {
  if (state.corpus.files.length === 0) return;
  const savedFiles = state.corpus.files.map(f => ({ name: f.name, audioData: new Float32Array(f.audioData), sampleRate: f.sampleRate, grainMeta: f.grainMeta }));
  undoManager.push({ type: 'sampleRemoval', subtype: 'corpusClearAll', data: { files: savedFiles } });
  btnUndo.disabled = false;
  state.corpus.clear();
  updateCorpusUI();
  maybeLoadHarmonicMix();
  updateSessionButtons();
});

// ── Harmonic mix loading ────────────────────────────────────
/** In dual-source mode, build a MIDI-matched playback sequence and send to worklet. */
function maybeLoadHarmonicMix() {
  if (state.useSameForBoth) return;
  if (!state.structure.grainMeta.length || state.corpus.totalGrains === 0) return;

  const sequence = state.corpus.buildSequence(state.structure.grainMeta);
  const corpusBuffers = state.corpus.getTransferableCorpus();
  engine.loadHarmonicMix(corpusBuffers, sequence);
  state.playbackMode = 'harmonic';

  const midiSet = state.corpus.getMidiSet();
  tonnetz.setAvailableGrains(midiSet);
  tonnetz.updateBounds(midiSet);
  piano.setAvailableMidis(midiSet);
  tonnetz.render();
  piano.render();
}

// ── Common: when structure is loaded/ready ──────────────────
function onStructureReady() {
  const { audioData, grainMeta, stats } = state.structure;
  if (!audioData || !grainMeta.length) return;

  waveformSection.classList.remove('hidden');
  controlsSection.classList.remove('hidden');
  vizSection.classList.remove('hidden');
  btnPlay.disabled = false;
  btnStop.disabled = false;

  updateStats(stats);

  midiToGrainIndices = new Map();
  grainMeta.forEach((g, i) => {
    if (!midiToGrainIndices.has(g.midi)) midiToGrainIndices.set(g.midi, []);
    midiToGrainIndices.get(g.midi).push(i);
  });

  const midiSet = new Set(grainMeta.map(g => g.midi));
  tonnetz.setAvailableGrains(midiSet);
  tonnetz.updateBounds(midiSet);
  piano.setAvailableMidis(midiSet);

  drawWaveform();
  drawHistogram();
  tonnetz.render();
  piano.render();

  engine.onActiveGrain = (index) => {
    activeGrainIndex = index;
  };
}

function clearAll() {
  if (state.structure.audioData) {
    const corpusFiles = state.corpus.files.map(f => ({ name: f.name, audioData: new Float32Array(f.audioData), sampleRate: f.sampleRate, grainMeta: f.grainMeta }));
    undoManager.push({
      type: 'sampleRemoval', subtype: 'clearAll',
      data: {
        structure: { ...state.structure, audioData: new Float32Array(state.structure.audioData) },
        corpusFiles,
        playbackMode: state.playbackMode,
        fileName: fileName.textContent,
      },
    });
    btnUndo.disabled = false;
  }
  engine.stop();
  state.structure = { audioData: null, originalAudioData: null, sampleRate: 48000, grainMeta: [], stats: null, pitchShift: 0 };
  state.corpus.clear();
  state.playbackMode = 'classic';
  dropArea.classList.remove('hidden');
  fileInfo.classList.add('hidden');
  fileInput.value = '';
  singlePitchShift.classList.add('hidden');
  hidePlaybackUI();
  updateCorpusUI();
  updateNoteDisplay(null);
  updateSessionButtons();
  tonnetz.updateBounds(null);
}

function hidePlaybackUI() {
  waveformSection.classList.add('hidden');
  controlsSection.classList.add('hidden');
  vizSection.classList.add('hidden');
  btnPlay.disabled = true;
  btnStop.disabled = true;
}

// ── Session buttons visibility ──────────────────────────────
function updateSessionButtons() {
  const hasData = state.structure.audioData || state.corpus.files.length > 0;
  if (hasData) {
    btnDownloadSession.classList.remove('hidden');
  } else {
    btnDownloadSession.classList.add('hidden');
  }
  // Show export grains and export master only when structure has grains
  if (state.structure.audioData && state.structure.grainMeta.length > 0) {
    btnExportGrains.classList.remove('hidden');
    btnExportMaster.classList.remove('hidden');
  } else {
    btnExportGrains.classList.add('hidden');
    btnExportMaster.classList.add('hidden');
  }
}

// ── Stats ──────────────────────────────────────────────────────
function updateStats(stats) {
  if (!stats) return;
  statCount.textContent = stats.numGrains.toLocaleString();
  statDurRange.textContent = `${stats.durationMinMs.toFixed(2)} – ${stats.durationMaxMs.toFixed(2)} ms`;
  statDurMean.textContent = `${stats.durationMeanMs.toFixed(2)} ms`;
  statMidiRange.textContent = `${stats.midiMin} – ${stats.midiMax}`;
  const activePCs = stats.pitchClassCounts.filter(c => c > 0).length;
  statPcCount.textContent = `${activePCs} / 12`;
}

// ── Waveform drawing ───────────────────────────────────────────
function drawWaveform() {
  const audioData = state.structure.audioData;
  const grains = state.structure.grainMeta;
  if (!audioData) return;

  const canvas = waveformCanvas;
  const ctx = waveformCtx;
  const dpr = window.devicePixelRatio || 1;
  const displayW = canvas.clientWidth;
  const displayH = canvas.clientHeight;
  canvas.width = displayW * dpr;
  canvas.height = displayH * dpr;
  ctx.scale(dpr, dpr);

  const zoom = parseFloat(zoomSlider.value);
  const visibleSamples = Math.floor(audioData.length / zoom);
  const scrollFraction = parseFloat(scrollSlider.value) / 1000;
  const startSample = Math.floor(scrollFraction * Math.max(0, audioData.length - visibleSamples));
  const endSample = Math.min(startSample + visibleSamples, audioData.length);

  ctx.fillStyle = '#0a0a0f';
  ctx.fillRect(0, 0, displayW, displayH);

  const midY = displayH / 2;
  const samplesPerPixel = visibleSamples / displayW;

  ctx.strokeStyle = '#4a4a5a';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let px = 0; px < displayW; px++) {
    const sStart = startSample + Math.floor(px * samplesPerPixel);
    const sEnd = Math.min(sStart + Math.ceil(samplesPerPixel), endSample);
    let min = 1, max = -1;
    for (let s = sStart; s < sEnd; s++) {
      const v = audioData[s];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const yMin = midY - max * midY;
    const yMax = midY - min * midY;
    ctx.moveTo(px, yMin);
    ctx.lineTo(px, yMax);
  }
  ctx.stroke();

  // Draw grain boundary lines (skip if too many grains to avoid performance issues)
  if (grains.length > 0 && grains.length < 50000) {
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.6;
    for (const g of grains) {
      if (g.start < startSample || g.start > endSample) continue;
      const px = (g.start - startSample) / visibleSamples * displayW;
      const hue = PITCH_HUES_255[g.pitchClass];
      ctx.strokeStyle = hueToRgb(hue);
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, displayH);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  ctx.strokeStyle = '#333';
  ctx.lineWidth = 0.5;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(displayW, midY);
  ctx.stroke();
}

// ── Histogram ──────────────────────────────────────────────────
function drawHistogram() {
  const grains = state.structure.grainMeta;
  if (!grains.length) return;

  const canvas = histogramCanvas;
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const displayW = canvas.clientWidth;
  const displayH = canvas.clientHeight;
  canvas.width = displayW * dpr;
  canvas.height = displayH * dpr;
  ctx.scale(dpr, dpr);

  ctx.fillStyle = '#0a0a0f';
  ctx.fillRect(0, 0, displayW, displayH);

  const midiBins = {};
  for (const g of grains) {
    midiBins[g.midi] = (midiBins[g.midi] || 0) + 1;
  }

  const midiValues = Object.keys(midiBins).map(Number).sort((a, b) => a - b);
  if (midiValues.length === 0) return;

  const minMidi = midiValues[0];
  const maxMidi = midiValues[midiValues.length - 1];
  const range = maxMidi - minMidi + 1;
  const maxCount = Math.max(...Object.values(midiBins));

  const margin = { left: 30, right: 10, top: 10, bottom: 20 };
  const plotW = displayW - margin.left - margin.right;
  const plotH = displayH - margin.top - margin.bottom;
  const barW = Math.max(1, plotW / range);

  for (let m = minMidi; m <= maxMidi; m++) {
    const count = midiBins[m] || 0;
    if (count === 0) continue;
    const x = margin.left + (m - minMidi) * barW;
    const barH = (count / maxCount) * plotH;
    const pc = ((m % 12) + 12) % 12;
    const hue = PITCH_HUES_255[pc];
    ctx.fillStyle = hueToRgb(hue);
    ctx.globalAlpha = 0.8;
    ctx.fillRect(x, margin.top + plotH - barH, barW - 1, barH);
  }
  ctx.globalAlpha = 1;

  ctx.strokeStyle = '#444';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(margin.left, margin.top);
  ctx.lineTo(margin.left, margin.top + plotH);
  ctx.lineTo(margin.left + plotW, margin.top + plotH);
  ctx.stroke();

  ctx.fillStyle = '#888';
  ctx.font = '9px monospace';
  ctx.textAlign = 'center';
  const step = Math.max(1, Math.floor(range / 8));
  for (let m = minMidi; m <= maxMidi; m += step) {
    const x = margin.left + (m - minMidi) * barW + barW / 2;
    ctx.fillText(String(m), x, displayH - 4);
  }
  ctx.textAlign = 'right';
  ctx.fillText(String(maxCount), margin.left - 4, margin.top + 10);
}

// ── Controls ───────────────────────────────────────────────────
diffusionSlider.addEventListener('input', () => {
  const v = diffusionSlider.value / 100;
  diffusionValue.textContent = v.toFixed(2);
  engine.setDiffusion(v);
});

gainSlider.addEventListener('input', () => {
  const v = gainSlider.value / 100;
  gainValue.textContent = v.toFixed(2);
  engine.setGain(v);
});

rateSlider.addEventListener('input', () => {
  rateValue.textContent = rateSlider.value;
  engine.setBaseRate(parseInt(rateSlider.value));
});

voicesSlider.addEventListener('input', () => {
  voicesValue.textContent = voicesSlider.value;
  engine.setMaxVoices(parseInt(voicesSlider.value));
});

filterSlider.addEventListener('input', () => {
  const t = filterSlider.value / 100;
  const freq = 20 * Math.pow(1000, t);
  engine.setFilterFrequency(freq);
  if (freq >= 1000) {
    filterValue.textContent = `${(freq / 1000).toFixed(1)}k Hz`;
  } else {
    filterValue.textContent = `${Math.round(freq)} Hz`;
  }
});

resonanceSlider.addEventListener('input', () => {
  // 0 → Q=0.707, 100 → Q=20
  const t = resonanceSlider.value / 100;
  const q = 0.707 + t * 19.293;
  engine.setFilterQ(q);
  resonanceValue.textContent = q.toFixed(2);
});

reverbSlider.addEventListener('input', () => {
  const v = reverbSlider.value / 100;
  engine.setReverbMix(v);
  reverbValue.textContent = `${Math.round(v * 100)}%`;
});

// ── Undo: track committed slider values on change (mouseup) ────
function pushSliderUndo(param, slider) {
  const oldValue = committedValues[param];
  const newValue = Number(slider.value);
  if (oldValue === newValue) return;
  undoManager.push({ type: 'paramChange', param, oldValue, newValue });
  committedValues[param] = newValue;
  btnUndo.disabled = !undoManager.canUndo;
}

diffusionSlider.addEventListener('change', () => pushSliderUndo('diffusion', diffusionSlider));
gainSlider.addEventListener('change', () => pushSliderUndo('gain', gainSlider));
rateSlider.addEventListener('change', () => pushSliderUndo('rate', rateSlider));
voicesSlider.addEventListener('change', () => pushSliderUndo('voices', voicesSlider));
filterSlider.addEventListener('change', () => pushSliderUndo('filter', filterSlider));
resonanceSlider.addEventListener('change', () => pushSliderUndo('resonance', resonanceSlider));
reverbSlider.addEventListener('change', () => pushSliderUndo('reverb', reverbSlider));

function applySliderValue(param, value) {
  switch (param) {
    case 'diffusion':
      diffusionSlider.value = value;
      diffusionValue.textContent = (value / 100).toFixed(2);
      engine.setDiffusion(value / 100);
      break;
    case 'gain':
      gainSlider.value = value;
      gainValue.textContent = (value / 100).toFixed(2);
      engine.setGain(value / 100);
      break;
    case 'rate':
      rateSlider.value = value;
      rateValue.textContent = value;
      engine.setBaseRate(value);
      break;
    case 'voices':
      voicesSlider.value = value;
      voicesValue.textContent = value;
      engine.setMaxVoices(value);
      break;
    case 'filter': {
      filterSlider.value = value;
      const t = value / 100;
      const freq = 20 * Math.pow(1000, t);
      engine.setFilterFrequency(freq);
      filterValue.textContent = freq >= 1000 ? `${(freq / 1000).toFixed(1)}k Hz` : `${Math.round(freq)} Hz`;
      break;
    }
    case 'resonance': {
      resonanceSlider.value = value;
      const t = value / 100;
      const q = 0.707 + t * 19.293;
      engine.setFilterQ(q);
      resonanceValue.textContent = q.toFixed(2);
      break;
    }
    case 'reverb':
      reverbSlider.value = value;
      engine.setReverbMix(value / 100);
      reverbValue.textContent = `${value}%`;
      break;
  }
  committedValues[param] = value;
}

function undo() {
  const action = undoManager.pop();
  if (!action) return;

  if (action.type === 'paramChange') {
    applySliderValue(action.param, action.oldValue);
  } else if (action.type === 'sampleRemoval') {
    restoreSamples(action);
  }
  btnUndo.disabled = !undoManager.canUndo;
}

function restoreSamples(action) {
  if (action.subtype === 'corpusClearLast' || action.subtype === 'corpusClearAll') {
    // Re-add removed corpus files
    for (const f of action.data.files) {
      state.corpus.addFile(f.name, f.audioData, f.sampleRate, f.grainMeta);
    }
    updateCorpusUI();
    maybeLoadHarmonicMix();
    updateSessionButtons();
  } else if (action.subtype === 'clearStructure') {
    state.structure = action.data.structure;
    engine.loadGrains(state.structure.audioData, state.structure.grainMeta);
    onStructureReady();
    if (!state.useSameForBoth) {
      structureDropArea.classList.add('hidden');
      structureFileInfo.classList.remove('hidden');
      structureFileName.textContent = action.data.structureName || 'restored';
      btnRerecordStructure.classList.remove('hidden');
      maybeLoadHarmonicMix();
    }
    updateSessionButtons();
  } else if (action.subtype === 'clearAll') {
    state.structure = action.data.structure;
    for (const f of action.data.corpusFiles) {
      state.corpus.addFile(f.name, f.audioData, f.sampleRate, f.grainMeta);
    }
    state.playbackMode = action.data.playbackMode;
    engine.loadGrains(state.structure.audioData, state.structure.grainMeta);
    onStructureReady();
    if (state.useSameForBoth) {
      dropArea.classList.add('hidden');
      fileInfo.classList.remove('hidden');
      fileName.textContent = action.data.fileName || 'restored';
      fileDuration.textContent = '';
    }
    updateCorpusUI();
    maybeLoadHarmonicMix();
    updateSessionButtons();
  }
}

btnUndo.addEventListener('click', undo);

btnPlay.addEventListener('click', async () => {
  await engine.init();
  engine.play();
  btnPlay.textContent = 'Playing...';
});

btnStop.addEventListener('click', () => {
  engine.stop();
  btnPlay.textContent = 'Play';
  tonnetz.clearActive();
  tonnetz.render();
  piano.clearActive();
  piano.render();
  statActive.textContent = '--';
  updateNoteDisplay(null);
});

zoomSlider.addEventListener('input', drawWaveform);
scrollSlider.addEventListener('input', drawWaveform);

// ── Waveform click-to-seek ──────────────────────────────────────
waveformCanvas.addEventListener('click', async (e) => {
  const audioData = state.structure.audioData;
  const grains = state.structure.grainMeta;
  if (!audioData || !grains.length) return;

  await engine.init();

  const rect = waveformCanvas.getBoundingClientRect();
  const cssX = e.clientX - rect.left;
  const displayW = waveformCanvas.clientWidth;

  // Convert click x to sample index (same zoom/scroll math as drawWaveform)
  const zoom = parseFloat(zoomSlider.value);
  const visibleSamples = Math.floor(audioData.length / zoom);
  const scrollFraction = parseFloat(scrollSlider.value) / 1000;
  const startSample = Math.floor(scrollFraction * Math.max(0, audioData.length - visibleSamples));
  const clickSample = startSample + Math.floor((cssX / displayW) * visibleSamples);

  // Binary search: find the grain whose start is <= clickSample (rightmost such grain)
  let lo = 0, hi = grains.length - 1, best = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (grains[mid].start <= clickSample) {
      best = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }

  // Trigger the grain
  engine.triggerGrain(best);
  activeGrainIndex = best;

  const grain = grains[best];
  updateNoteDisplay(grain);

  piano.setActive(grain.midi);
  piano.render();
  tonnetz.setActive(grain.midi, grain.pitchClass);
  tonnetz.render();

  const flashMs = Math.max(100, grain.duration * 1000);
  setTimeout(() => {
    piano.clearActive();
    piano.render();
    tonnetz.clearActive();
    tonnetz.render();
  }, flashMs);

  drawWaveform();
  drawCursor();
});

// ── Click-to-play (Piano + Tonnetz) ──────────────────────────
function onUserTriggerMidi(midi) {
  if (midi < 0) return;
  const indices = midiToGrainIndices.get(midi);
  if (!indices || indices.length === 0) return;

  const index = indices[Math.floor(Math.random() * indices.length)];
  engine.triggerGrain(index);

  const grain = state.structure.grainMeta[index];
  updateNoteDisplay(grain);

  piano.setActive(midi);
  piano.render();
  tonnetz.setActive(midi, ((midi % 12) + 12) % 12);
  tonnetz.render();

  const flashMs = Math.max(100, grain.duration * 1000);
  setTimeout(() => {
    piano.clearActive();
    piano.render();
    tonnetz.clearActive();
    tonnetz.render();
  }, flashMs);
}

pianoCanvas.addEventListener('click', async (e) => {
  await engine.init();
  const rect = pianoCanvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) * (pianoCanvas.clientWidth / rect.width);
  const y = (e.clientY - rect.top) * (pianoCanvas.clientHeight / rect.height);
  const midi = piano.hitTest(x, y);
  onUserTriggerMidi(midi);
});

tonnetzCanvas.addEventListener('click', async (e) => {
  await engine.init();
  const rect = tonnetzCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const midi = tonnetz.hitTest(x, y);
  onUserTriggerMidi(midi);
});

// ── Live output waveform ──────────────────────────────────────
function drawOutputWaveform() {
  const data = engine.getOutputWaveform();
  if (!data) return;

  const canvas = outputCanvas;
  const ctx = outputCtx;
  const dpr = window.devicePixelRatio || 1;
  const displayW = canvas.clientWidth;
  const displayH = canvas.clientHeight;

  if (canvas.width !== displayW * dpr || canvas.height !== displayH * dpr) {
    canvas.width = displayW * dpr;
    canvas.height = displayH * dpr;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = '#0a0a0f';
  ctx.fillRect(0, 0, displayW, displayH);

  const midY = displayH / 2;
  const samplesPerPx = data.length / displayW;

  ctx.strokeStyle = '#222';
  ctx.lineWidth = 0.5;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(displayW, midY);
  ctx.stroke();

  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.strokeStyle = '#ff6b35';
  for (let px = 0; px < displayW; px++) {
    const idx = Math.floor(px * samplesPerPx);
    const v = data[idx] || 0;
    const y = midY - v * midY * 0.95;
    if (px === 0) ctx.moveTo(px, y);
    else ctx.lineTo(px, y);
  }
  ctx.stroke();

  ctx.fillStyle = '#666';
  ctx.font = '10px monospace';
  ctx.textAlign = 'left';
  ctx.fillText('live output', 4, 12);
}

// ── Cursor on static waveform ─────────────────────────────────
function drawCursor() {
  const audioData = state.structure.audioData;
  const grains = state.structure.grainMeta;
  if (!audioData || !grains.length || activeGrainIndex < 0) return;

  const grain = grains[activeGrainIndex];
  if (!grain) return;

  const canvas = waveformCanvas;
  const ctx = waveformCtx;
  const displayW = canvas.clientWidth;
  const displayH = canvas.clientHeight;

  const zoom = parseFloat(zoomSlider.value);
  const visibleSamples = Math.floor(audioData.length / zoom);
  const scrollFraction = parseFloat(scrollSlider.value) / 1000;
  const startSample = Math.floor(scrollFraction * Math.max(0, audioData.length - visibleSamples));

  const cursorSample = grain.start;
  if (cursorSample < startSample || cursorSample > startSample + visibleSamples) return;

  const px = (cursorSample - startSample) / visibleSamples * displayW;

  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(px, 0);
  ctx.lineTo(px, displayH);
  ctx.stroke();

  const grainEndPx = (grain.end - startSample) / visibleSamples * displayW;
  ctx.fillStyle = 'rgba(255, 107, 53, 0.15)';
  ctx.fillRect(px, 0, grainEndPx - px, displayH);
}

// ── Live recording waveform ────────────────────────────────────
function drawRecordingWaveform() {
  if (!recordingBuffer || !recordingBuffer.chunks.length) return;

  const canvas = waveformCanvas;
  const ctx = waveformCtx;
  const dpr = window.devicePixelRatio || 1;
  const displayW = canvas.clientWidth;
  const displayH = canvas.clientHeight;
  canvas.width = displayW * dpr;
  canvas.height = displayH * dpr;
  ctx.scale(dpr, dpr);

  ctx.fillStyle = '#0a0a0f';
  ctx.fillRect(0, 0, displayW, displayH);

  // Show the most recent ~2s of recording (96000 samples at 48kHz).
  // Walk backwards through chunks to collect enough samples.
  const maxSamples = 96000;
  const tail = [];
  let collected = 0;
  for (let i = recordingBuffer.chunks.length - 1; i >= 0 && collected < maxSamples; i--) {
    const chunk = recordingBuffer.chunks[i];
    const need = maxSamples - collected;
    if (chunk.length <= need) {
      tail.unshift(chunk);
      collected += chunk.length;
    } else {
      tail.unshift(chunk.subarray(chunk.length - need));
      collected += need;
    }
  }

  if (collected === 0) return;

  const midY = displayH / 2;
  const samplesPerPx = collected / displayW;

  // Draw waveform
  ctx.strokeStyle = '#c33';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let px = 0; px < displayW; px++) {
    let sampleOffset = Math.floor(px * samplesPerPx);
    const sEnd = Math.min(sampleOffset + Math.ceil(samplesPerPx), collected);
    let min = 1, max = -1;
    // Walk through tail chunks
    let chunkIdx = 0, chunkOff = 0;
    while (chunkIdx < tail.length && chunkOff + tail[chunkIdx].length <= sampleOffset) {
      chunkOff += tail[chunkIdx].length;
      chunkIdx++;
    }
    for (let s = sampleOffset; s < sEnd && chunkIdx < tail.length; s++) {
      const v = tail[chunkIdx][s - chunkOff];
      if (v < min) min = v;
      if (v > max) max = v;
      if (s - chunkOff + 1 >= tail[chunkIdx].length) {
        chunkOff += tail[chunkIdx].length;
        chunkIdx++;
      }
    }
    if (min <= max) {
      ctx.moveTo(px, midY - max * midY);
      ctx.lineTo(px, midY - min * midY);
    }
  }
  ctx.stroke();

  // Overlay grain boundaries from recordingGrains in visible range
  const totalSamples = recordingBuffer.totalLength;
  const visibleStart = totalSamples - collected;
  if (recordingGrains.length > 0) {
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.5;
    for (let i = recordingGrains.length - 1; i >= 0; i--) {
      const g = recordingGrains[i];
      if (g.start < visibleStart) break;
      const px = ((g.start - visibleStart) / collected) * displayW;
      ctx.strokeStyle = hueToRgb(PITCH_HUES_255[g.pitchClass]);
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, displayH);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  // Center line
  ctx.strokeStyle = '#333';
  ctx.lineWidth = 0.5;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(displayW, midY);
  ctx.stroke();

  // Label
  ctx.fillStyle = '#c33';
  ctx.font = '10px monospace';
  ctx.textAlign = 'left';
  ctx.fillText('recording', 4, 12);
}

// ── Mic recording ─────────────────────────────────────────────
let recordingBuffer = null;
let streamingSplitter = null;
let recordingGrains = [];
let recordStartTime = 0;
let recordTimerInterval = null;

// Wire up all record buttons
btnRecordSingle.addEventListener('click', () => startRecording('single'));
btnStopRecordSingle.addEventListener('click', stopRecording);
btnRecordStructure.addEventListener('click', () => startRecording('structure'));
btnStopRecordStructure.addEventListener('click', stopRecording);
btnRecordCorpus.addEventListener('click', () => startRecording('corpus'));
btnStopRecordCorpus.addEventListener('click', stopRecording);

btnRerecordStructure.addEventListener('click', () => {
  clearStructure();
  startRecording('structure');
});

function getRecordUI(target) {
  switch (target) {
    case 'single': return { btn: btnRecordSingle, stop: btnStopRecordSingle, status: recordStatusSingle };
    case 'structure': return { btn: btnRecordStructure, stop: btnStopRecordStructure, status: recordStatusStructure };
    case 'corpus': return { btn: btnRecordCorpus, stop: btnStopRecordCorpus, status: recordStatusCorpus };
  }
}

function disableAllRecordButtons() {
  [btnRecordSingle, btnRecordStructure, btnRecordCorpus].forEach(b => b.disabled = true);
}

function enableAllRecordButtons() {
  [btnRecordSingle, btnRecordStructure, btnRecordCorpus].forEach(b => b.disabled = false);
}

function disableAllStopButtons() {
  [btnStopRecordSingle, btnStopRecordStructure, btnStopRecordCorpus].forEach(b => b.disabled = true);
}

async function startRecording(target) {
  try {
    await engine.init();

    // Stop playback before recording
    if (engine.playing) {
      engine.stop();
      btnPlay.textContent = 'Play';
      tonnetz.clearActive(); piano.clearActive();
      tonnetz.render(); piano.render();
    }

    await engine.startMicCapture();

    state.isRecording = true;
    state.activeRecordTarget = target;
    recordingGrains = [];
    recordStartTime = Date.now();

    const { RecordingBuffer } = await import('./recording-buffer.js');
    const { StreamingSplitter } = await import('./streaming-splitter.js');

    recordingBuffer = new RecordingBuffer();
    streamingSplitter = new StreamingSplitter(engine.getSampleRate(), 32);

    streamingSplitter.onGrain = (grain) => {
      recordingGrains.push(grain);
      const midiSet = new Set(recordingGrains.map(g => g.midi));
      tonnetz.setAvailableGrains(midiSet);
      piano.setAvailableMidis(midiSet);
      tonnetz.setActive(grain.midi, grain.pitchClass);
      piano.setActive(grain.midi);
      state.vizDirty = true;

      // Update note display live during recording
      updateNoteDisplay(grain);
    };

    engine.onMicSamples = (chunk) => {
      recordingBuffer.append(chunk);
      streamingSplitter.push(chunk);
    };

    // Update UI
    const ui = getRecordUI(target);
    disableAllRecordButtons();
    disableAllStopButtons();
    ui.stop.disabled = false;
    ui.btn.classList.add('recording');
    waveformSection.classList.remove('hidden');
    vizSection.classList.remove('hidden');

    recordTimerInterval = setInterval(() => {
      const elapsed = ((Date.now() - recordStartTime) / 1000).toFixed(1);
      ui.status.textContent = `Recording ${elapsed}s — ${recordingGrains.length} grains`;
    }, 100);

  } catch (err) {
    console.error('Mic error:', err);
    const ui = getRecordUI(target);
    ui.status.textContent = `Error: ${err.message}`;
    enableAllRecordButtons();
  }
}

async function stopRecording() {
  if (!state.isRecording) return;

  const target = state.activeRecordTarget;
  const ui = getRecordUI(target);

  streamingSplitter.flush();
  engine.stopMicCapture();
  state.isRecording = false;

  clearInterval(recordTimerInterval);
  enableAllRecordButtons();
  disableAllStopButtons();
  ui.btn.classList.remove('recording');

  const audioData = recordingBuffer.toFloat32Array();
  const sampleRate = engine.getSampleRate();
  const grains = recordingGrains;

  if (grains.length === 0) {
    ui.status.textContent = 'No grains detected';
    return;
  }

  const stats = computeGrainStats(grains, audioData.length);
  const elapsed = ((Date.now() - recordStartTime) / 1000).toFixed(1);
  ui.status.textContent = `Recorded ${elapsed}s — ${grains.length} grains`;

  if (target === 'single') {
    // Load as both structure and corpus
    state.structure = { audioData, originalAudioData: new Float32Array(audioData), sampleRate, grainMeta: grains, stats, pitchShift: 0 };
    state.corpus.clear();
    state.corpus.addFile('mic-recording', audioData, sampleRate, grains);
    state.playbackMode = 'classic';
    engine.loadGrains(audioData, grains);
    onStructureReady();

    // Hide drop area, show file info
    dropArea.classList.add('hidden');
    fileInfo.classList.remove('hidden');
    fileName.textContent = 'mic-recording';
    fileDuration.textContent = `${elapsed}s @ ${sampleRate}Hz`;
    singlePitchShift.classList.remove('hidden');
    singlePitchSlider.value = 0;
    singlePitchValue.textContent = '0 st';

  } else if (target === 'structure') {
    state.structure = { audioData, originalAudioData: new Float32Array(audioData), sampleRate, grainMeta: grains, stats, pitchShift: 0 };
    engine.loadGrains(audioData, grains);
    onStructureReady();
    maybeLoadHarmonicMix();

    // Show structure info
    structureDropArea.classList.add('hidden');
    structureFileInfo.classList.remove('hidden');
    structureFileName.textContent = 'mic-recording';
    btnRerecordStructure.classList.remove('hidden');
    structurePitchShift.classList.remove('hidden');
    structurePitchSlider.value = 0;
    structurePitchValue.textContent = '0 st';

  } else if (target === 'corpus') {
    state.corpus.addFile(`mic-${Date.now()}`, audioData, sampleRate, grains);
    updateCorpusUI();
    maybeLoadHarmonicMix();
  }

  updateSessionButtons();

  // Clean up
  recordingBuffer = null;
  streamingSplitter = null;
  recordingGrains = [];
}

// ── ZIP Download ───────────────────────────────────────────────
btnDownloadSession.addEventListener('click', async () => {
  const JSZip = (await import('jszip')).default;
  const zip = new JSZip();

  if (state.structure.audioData) {
    const wavBlob = encodeWav(state.structure.audioData, state.structure.sampleRate);
    zip.file('structure.wav', wavBlob);
  }

  state.corpus.files.forEach((f, i) => {
    const idx = String(i + 1).padStart(2, '0');
    const wavBlob = encodeWav(f.audioData, f.sampleRate);
    zip.file(`corpus_${idx}.wav`, wavBlob);
  });

  sessionStatus.textContent = 'Generating ZIP...';
  const blob = await zip.generateAsync({ type: 'blob' });
  const now = new Date();
  const dateStr = now.toISOString().slice(0, 10);
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `granular-session-${dateStr}.zip`;
  a.click();
  URL.revokeObjectURL(url);
  sessionStatus.textContent = 'Downloaded!';
  setTimeout(() => { sessionStatus.textContent = ''; }, 2000);
});

// ── Export Individual Grains ────────────────────────────────────
btnExportGrains.addEventListener('click', async () => {
  const { audioData, sampleRate, grainMeta } = state.structure;
  if (!audioData || !grainMeta.length) return;

  const JSZip = (await import('jszip')).default;
  const zip = new JSZip();

  sessionStatus.textContent = `Exporting ${grainMeta.length} grains...`;

  for (let i = 0; i < grainMeta.length; i++) {
    const g = grainMeta[i];
    const samples = audioData.subarray(g.start, g.end);
    const buf = new Float32Array(samples);
    const wavBlob = encodeWav(buf, sampleRate);
    const pc = ((g.midi % 12) + 12) % 12;
    const noteName = NOTE_NAMES[pc];
    const octave = Math.floor(g.midi / 12) - 1;
    const idx = String(i + 1).padStart(4, '0');
    zip.file(`grain_${idx}_${noteName}${octave}_${g.midi}.wav`, wavBlob);
  }

  sessionStatus.textContent = 'Generating ZIP...';
  const blob = await zip.generateAsync({ type: 'blob' });
  const dateStr = new Date().toISOString().slice(0, 10);
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `granular-grains-${dateStr}.zip`;
  a.click();
  URL.revokeObjectURL(url);
  sessionStatus.textContent = `Exported ${grainMeta.length} grains!`;
  setTimeout(() => { sessionStatus.textContent = ''; }, 3000);
});

// ── Master Export ──────────────────────────────────────────────
btnExportMaster.addEventListener('click', async () => {
  await engine.init();

  if (engine.isExporting) {
    // Stop export
    engine.stopExport();
    btnExportMaster.textContent = 'Export Master';
    sessionStatus.textContent = 'Processing export...';
    return;
  }

  // Start export
  engine.onExportReady = async (webmBlob) => {
    try {
      const arrayBuffer = await webmBlob.arrayBuffer();
      const audioBuffer = await engine.ctx.decodeAudioData(arrayBuffer);
      const wavBlob = encodeWavStereo(audioBuffer);
      const dateStr = new Date().toISOString().slice(0, 19).replace(/[T:]/g, '-');
      const url = URL.createObjectURL(wavBlob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `granular-master-${dateStr}.wav`;
      a.click();
      URL.revokeObjectURL(url);
      sessionStatus.textContent = 'Master exported!';
      setTimeout(() => { sessionStatus.textContent = ''; }, 3000);
    } catch (err) {
      console.error('Export decode error:', err);
      // Fallback: download raw webm
      const url = URL.createObjectURL(webmBlob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `granular-master-${Date.now()}.webm`;
      a.click();
      URL.revokeObjectURL(url);
      sessionStatus.textContent = 'Exported as WebM (WAV conversion failed)';
      setTimeout(() => { sessionStatus.textContent = ''; }, 3000);
    }
  };

  engine.startExport();
  btnExportMaster.textContent = 'Stop Export';
  sessionStatus.textContent = 'Recording master output...';
});

// ── ZIP Upload ─────────────────────────────────────────────────
sessionUploadInput.addEventListener('change', async () => {
  const file = sessionUploadInput.files[0];
  if (!file) return;

  sessionStatus.textContent = 'Loading ZIP...';

  try {
    const JSZip = (await import('jszip')).default;
    await engine.init();

    const zipData = await file.arrayBuffer();
    const zip = await JSZip.loadAsync(zipData);

    // Clear current state
    engine.stop();
    state.structure = { audioData: null, sampleRate: 48000, grainMeta: [], stats: null };
    state.corpus.clear();

    // Find structure.wav
    const structureFile = zip.file('structure.wav');
    if (structureFile) {
      const wavBuffer = await structureFile.async('arraybuffer');
      const decoded = await engine.decodeAudio(wavBuffer);
      const { grains, stats } = await splitInWorker(decoded.audioData, decoded.sampleRate);
      state.structure = { audioData: decoded.audioData, originalAudioData: new Float32Array(decoded.audioData), sampleRate: decoded.sampleRate, grainMeta: grains, stats, pitchShift: 0 };
    }

    // Find corpus files (sorted)
    const corpusEntries = [];
    zip.forEach((path, entry) => {
      if (path.match(/^corpus_\d+\.wav$/)) {
        corpusEntries.push({ path, entry });
      }
    });
    corpusEntries.sort((a, b) => a.path.localeCompare(b.path));

    for (const { path, entry } of corpusEntries) {
      const wavBuffer = await entry.async('arraybuffer');
      const decoded = await engine.decodeAudio(wavBuffer);
      const result = await new Promise((resolve) => {
        const w = new Worker('splitter.js');
        w.onmessage = (e) => { if (e.data.type === 'result') { resolve(e.data); w.terminate(); } };
        w.postMessage({ type: 'split', audioData: decoded.audioData, sampleRate: decoded.sampleRate, minSamples: 32 });
      });
      state.corpus.addFile(path, decoded.audioData, decoded.sampleRate, result.grains);
    }

    // Determine mode
    const hasStructure = !!state.structure.audioData;
    const hasCorpus = state.corpus.files.length > 0;

    if (hasStructure && hasCorpus) {
      // Dual mode
      chkSameSource.checked = false;
      chkSameSource.dispatchEvent(new Event('change'));

      engine.loadGrains(state.structure.audioData, state.structure.grainMeta);
      onStructureReady();

      structureDropArea.classList.add('hidden');
      structureFileInfo.classList.remove('hidden');
      structureFileName.textContent = 'structure.wav';
      btnRerecordStructure.classList.remove('hidden');

      updateCorpusUI();
      maybeLoadHarmonicMix();
    } else if (hasStructure) {
      // Single mode — structure doubles as corpus
      chkSameSource.checked = true;
      chkSameSource.dispatchEvent(new Event('change'));

      state.corpus.addFile('structure.wav', state.structure.audioData, state.structure.sampleRate, state.structure.grainMeta);
      state.playbackMode = 'classic';
      engine.loadGrains(state.structure.audioData, state.structure.grainMeta);
      onStructureReady();

      dropArea.classList.add('hidden');
      fileInfo.classList.remove('hidden');
      fileName.textContent = 'structure.wav';
      fileDuration.textContent = `${(state.structure.audioData.length / state.structure.sampleRate).toFixed(2)}s`;
    }

    updateSessionButtons();
    sessionStatus.textContent = 'Session loaded!';
    setTimeout(() => { sessionStatus.textContent = ''; }, 2000);

  } catch (err) {
    console.error('ZIP load error:', err);
    sessionStatus.textContent = `Error: ${err.message}`;
  }

  sessionUploadInput.value = '';
});

// ── Pitch Shifting ─────────────────────────────────────────────
/**
 * Pitch-shift audio by resampling with linear interpolation.
 * Positive semitones = higher pitch (shorter output), negative = lower.
 * @param {Float32Array} audioData - Source samples
 * @param {number} semitones - Shift amount in semitones
 * @returns {Float32Array} - Resampled audio
 */
function resampleAudio(audioData, semitones) {
  if (semitones === 0) return new Float32Array(audioData);
  // ratio > 1 = higher pitch = fewer output samples
  const ratio = Math.pow(2, semitones / 12);
  const newLength = Math.round(audioData.length / ratio);
  const result = new Float32Array(newLength);
  for (let i = 0; i < newLength; i++) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const frac = srcPos - idx;
    // Linear interpolation between adjacent samples
    const s0 = audioData[idx] || 0;
    const s1 = audioData[idx + 1] || 0;
    result[i] = s0 + frac * (s1 - s0);
  }
  return result;
}

let pitchShiftTimer = null;

async function applyStructurePitchShift(semitones) {
  const original = state.structure.originalAudioData;
  if (!original) return;

  state.structure.pitchShift = semitones;
  const resampled = resampleAudio(original, semitones);
  const sampleRate = state.structure.sampleRate;
  const { grains, stats } = await splitInWorker(resampled, sampleRate);

  state.structure.audioData = resampled;
  state.structure.grainMeta = grains;
  state.structure.stats = stats;

  if (state.useSameForBoth) {
    // Update corpus too
    state.corpus.clear();
    state.corpus.addFile('pitch-shifted', resampled, sampleRate, grains);
    state.playbackMode = 'classic';
    engine.loadGrains(resampled, grains);
  } else {
    engine.loadGrains(resampled, grains);
    maybeLoadHarmonicMix();
  }

  onStructureReady();
  updateSessionButtons();
}

async function applyCorpusPitchShift(fileIndex, semitones) {
  const file = state.corpus.files[fileIndex];
  if (!file || !file.originalAudioData) return;

  file.pitchShift = semitones;
  const resampled = resampleAudio(file.originalAudioData, semitones);
  const sampleRate = file.sampleRate;

  const result = await new Promise((resolve) => {
    const w = new Worker('splitter.js');
    w.onmessage = (e) => { if (e.data.type === 'result') { resolve(e.data); w.terminate(); } };
    w.postMessage({ type: 'split', audioData: resampled, sampleRate, minSamples: 32 });
  });

  state.corpus.updateFile(fileIndex, resampled, result.grains);
  maybeLoadHarmonicMix();
  updateCorpusUI();
}

// Debounced pitch shift handlers
singlePitchSlider.addEventListener('input', () => {
  const st = parseInt(singlePitchSlider.value);
  singlePitchValue.textContent = `${st >= 0 ? '+' : ''}${st} st`;
  clearTimeout(pitchShiftTimer);
  pitchShiftTimer = setTimeout(() => applyStructurePitchShift(st), 300);
});

structurePitchSlider.addEventListener('input', () => {
  const st = parseInt(structurePitchSlider.value);
  structurePitchValue.textContent = `${st >= 0 ? '+' : ''}${st} st`;
  clearTimeout(pitchShiftTimer);
  pitchShiftTimer = setTimeout(() => applyStructurePitchShift(st), 300);
});

// ── Keyboard shortcuts ──────────────────────────────────────────
document.addEventListener('keydown', (e) => {
  // Skip when focused on form elements
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;

  if (e.code === 'Space') {
    e.preventDefault();
    if (engine.playing) {
      btnStop.click();
    } else if (!btnPlay.disabled) {
      btnPlay.click();
    }
    return;
  }

  if (e.code === 'KeyR') {
    if (state.isRecording) {
      stopRecording();
    } else {
      // Pick the appropriate record target
      if (state.useSameForBoth) {
        startRecording('single');
      } else if (!state.structure.audioData) {
        startRecording('structure');
      } else {
        startRecording('corpus');
      }
    }
    return;
  }

  if (e.code === 'Escape') {
    if (state.isRecording) {
      stopRecording();
    } else if (engine.playing) {
      btnStop.click();
    }
    return;
  }

  // Ctrl/Cmd+Z: undo
  if (e.code === 'KeyZ' && (e.ctrlKey || e.metaKey) && !e.shiftKey) {
    e.preventDefault();
    undo();
    return;
  }

  // Number keys 0-9: quick-set diffusion (0→0.00, 9→1.00, linear mapping)
  if (e.key >= '0' && e.key <= '9' && !e.ctrlKey && !e.metaKey && !e.altKey) {
    const n = parseInt(e.key);
    const v = n / 9;
    diffusionSlider.value = Math.round(v * 100);
    diffusionValue.textContent = v.toFixed(2);
    engine.setDiffusion(v);
    return;
  }
});

// ── Animation loop ─────────────────────────────────────────────
let lastActiveGrainIndex = -1;

function animate() {
  const grains = state.structure.grainMeta;

  if (engine.playing && grains.length > 0) {
    const grain = grains[activeGrainIndex];
    if (grain) {
      tonnetz.setActive(grain.midi, grain.pitchClass);
      piano.clearActive();
      piano.setActive(grain.midi);
      statActive.textContent = `#${grain.index} — ${NOTE_NAMES[grain.pitchClass]}${Math.floor(grain.midi / 12) - 1} (MIDI ${grain.midi})`;

      updateNoteDisplay(grain);
      lastActiveGrainIndex = activeGrainIndex;
    }
    tonnetz.render();
    piano.render();

    drawWaveform();
    drawCursor();
    drawOutputWaveform();
  }

  // Live recording visualization
  if (state.isRecording) {
    drawRecordingWaveform();
    if (state.vizDirty) {
      tonnetz.render();
      piano.render();
      state.vizDirty = false;
      const lastGrain = recordingGrains[recordingGrains.length - 1];
      const flashMs = lastGrain ? Math.max(50, lastGrain.duration * 1000) : 80;
      setTimeout(() => {
        tonnetz.clearActive();
        piano.clearActive();
        tonnetz.render();
        piano.render();
      }, flashMs);
    }
  }

  requestAnimationFrame(animate);
}

requestAnimationFrame(animate);
