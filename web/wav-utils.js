/**
 * wav-utils.js — 16-bit PCM WAV encoder
 *
 * Produces standard RIFF/WAVE files (format tag 1 = linear PCM).
 * Used by the session save system to pack audio into a ZIP of WAVs.
 *
 * Layout of the 44-byte header:
 *   Bytes 0-3   "RIFF"
 *   Bytes 4-7   file size - 8
 *   Bytes 8-11  "WAVE"
 *   Bytes 12-35 fmt sub-chunk (16 bytes payload)
 *   Bytes 36-43 data sub-chunk header
 *   Bytes 44+   interleaved 16-bit PCM samples
 */

/**
 * Encode a Float32Array of mono audio samples into a 16-bit PCM WAV Blob.
 * @param {Float32Array} samples    - Audio samples in the -1..1 range
 * @param {number}       sampleRate - Sample rate in Hz
 * @returns {Blob} WAV file as a Blob (MIME type audio/wav)
 */
export function encodeWav(samples, sampleRate) {
  const numChannels = 1;
  const bitsPerSample = 16;
  const bytesPerSample = bitsPerSample / 8;
  const blockAlign = numChannels * bytesPerSample;
  const dataSize = samples.length * blockAlign;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  // RIFF header
  writeString(view, 0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);     // remaining file size
  writeString(view, 8, 'WAVE');

  // fmt sub-chunk
  writeString(view, 12, 'fmt ');
  view.setUint32(16, 16, true);               // sub-chunk size (PCM = 16)
  view.setUint16(20, 1, true);                // audio format 1 = PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true); // byte rate
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);

  // data sub-chunk
  writeString(view, 36, 'data');
  view.setUint32(40, dataSize, true);

  // Convert float samples to 16-bit signed integers.
  // Asymmetric scaling: negative maps to -32768, positive to +32767.
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    offset += 2;
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

/**
 * Encode an AudioBuffer (mono or stereo) into a stereo 16-bit PCM WAV Blob.
 * Mono input is duplicated to both channels.
 * @param {AudioBuffer} audioBuffer - Source audio (1 or 2 channels)
 * @returns {Blob} Stereo WAV file as a Blob
 */
export function encodeWavStereo(audioBuffer) {
  const sampleRate = audioBuffer.sampleRate;
  const numChannels = 2;
  const bitsPerSample = 16;
  const bytesPerSample = bitsPerSample / 8;
  const length = audioBuffer.length;
  const blockAlign = numChannels * bytesPerSample;
  const dataSize = length * blockAlign;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  // RIFF header
  writeString(view, 0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeString(view, 8, 'WAVE');

  // fmt sub-chunk
  writeString(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);

  // data sub-chunk
  writeString(view, 36, 'data');
  view.setUint32(40, dataSize, true);

  const left = audioBuffer.getChannelData(0);
  // Fall back to left channel if the source is mono
  const right = audioBuffer.numberOfChannels > 1 ? audioBuffer.getChannelData(1) : left;

  // Interleave L/R samples as 16-bit signed integers
  let offset = 44;
  for (let i = 0; i < length; i++) {
    const lS = Math.max(-1, Math.min(1, left[i]));
    view.setInt16(offset, lS < 0 ? lS * 0x8000 : lS * 0x7FFF, true);
    offset += 2;
    const rS = Math.max(-1, Math.min(1, right[i]));
    view.setInt16(offset, rS < 0 ? rS * 0x8000 : rS * 0x7FFF, true);
    offset += 2;
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

/**
 * Write an ASCII string into a DataView at the given byte offset.
 * @param {DataView} view
 * @param {number}   offset
 * @param {string}   str
 */
function writeString(view, offset, str) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}
