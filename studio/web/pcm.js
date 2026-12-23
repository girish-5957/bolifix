class PCM extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0][0];
    if (input)
      this.port.postMessage(
        Int16Array.from(input, (x) => Math.max(-1, Math.min(1, x)) * 32767),
      );
    return true;
  }
}
registerProcessor("pcm", PCM);
