// This worklet lives only for the user's current press. Output is silent.
class MonoClip extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Int16Array(1280);
    this.n = 0;
    this.finished = false;
    this.port.onmessage = () => {
      this.finished = true;
      this.port.postMessage({end:true, samples:this.buf.slice(0,this.n)});
    };
  }
  process(inputs) {
    if (this.finished) return false;
    const a = inputs[0]?.[0];
    if (a) {
      for (let i=0; i<a.length; i++) {
        this.buf[this.n++] = Math.max(-32768,Math.min(32767,Math.round(a[i]*32768)));
        if (this.n===this.buf.length) {
          this.port.postMessage({end:false, samples:this.buf});
          this.n=0;
        }
      }
    }
    return true;
  }
}
registerProcessor('mono-clip',MonoClip);
