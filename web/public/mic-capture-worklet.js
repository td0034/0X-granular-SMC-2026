/**
 * mic-capture-worklet.js — AudioWorkletProcessor for mic input capture
 *
 * Forwards mono mic input samples to main thread via postMessage.
 * No audio output — capture only.
 */

class MicCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.recording = false;
    this.port.onmessage = (e) => {
      if (e.data.type === 'startRecording') this.recording = true;
      if (e.data.type === 'stopRecording') this.recording = false;
    };
  }

  process(inputs) {
    if (!this.recording) return true;
    const input = inputs[0];
    if (!input || !input[0]) return true;

    // Copy mono channel 0 and send to main thread
    const data = new Float32Array(input[0]);
    this.port.postMessage({ type: 'samples', data }, [data.buffer]);
    return true;
  }
}

registerProcessor('mic-capture-processor', MicCaptureProcessor);
