const BYTES_PER_MS = 32; // 16 kHz mono, signed 16-bit PCM.
const SILENCE_MS = 650;
const MAX_SEGMENT_MS = 7500;
const MIN_VOICE_MS = 350;
const MAX_PENDING = 3;

function hasVoice(bytes) {
    const samples = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let squared = 0;
    for (let i = 0; i + 1 < bytes.length; i += 2) {
        const sample = samples.getInt16(i, true) / 32768;
        squared += sample * sample;
    }
    return Math.sqrt(squared / (bytes.length / 2)) >= 0.008;
}

export class DeepSeekClient {
    constructor(invoke, config, onSegment, onError, onProcessing) {
        this.invoke = invoke;
        this.config = config;
        this.onSegment = onSegment;
        this.onError = onError;
        this.onProcessing = onProcessing;
        this.busy = false;
        this.previous = [];
        this.pending = [];
        this.chunks = [];
        this.duration = 0;
        this.voice = 0;
        this.silence = 0;
        this.preroll = null;
        this.processing = false;
        this.closed = false;
        this.overloaded = false;
        this.idleTimer = null;
    }

    accept(bytes) {
        if (this.closed || !bytes.length || bytes.length % 2 !== 0) return;
        const voiced = hasVoice(bytes);
        const duration = bytes.length / BYTES_PER_MS;
        if (this.chunks.length === 0) {
            if (!voiced) {
                this.preroll = bytes;
                return;
            }
            if (this.preroll) {
                this.chunks.push(this.preroll);
                this.duration += this.preroll.length / BYTES_PER_MS;
                this.preroll = null;
            }
        }
        this.chunks.push(bytes);
        this.duration += duration;
        this.silence = voiced ? 0 : this.silence + duration;
        if (voiced) this.voice += duration;
        if (this.silence >= SILENCE_MS || this.duration >= MAX_SEGMENT_MS) {
            this.commit();
        } else {
            clearTimeout(this.idleTimer);
            this.idleTimer = setTimeout(() => this.commit(), SILENCE_MS + 200);
        }
    }

    commit() {
        clearTimeout(this.idleTimer);
        if (this.voice >= MIN_VOICE_MS) {
            const pcm = new Uint8Array(this.chunks.reduce((total, chunk) => total + chunk.length, 0));
            let offset = 0;
            for (const chunk of this.chunks) {
                pcm.set(chunk, offset);
                offset += chunk.length;
            }
            if (this.pending.length >= MAX_PENDING) {
                this.pending.shift();
                if (!this.overloaded) {
                    this.onError('翻译暂时跟不上直播，已跳过积压片段。');
                    this.overloaded = true;
                }
            }
            this.pending.push(pcm);
            void this.drain();
        }
        this.chunks = [];
        this.duration = this.voice = this.silence = 0;
    }

    async drain() {
        if (this.processing) return;
        this.processing = true;
        this._setBusy(true);
        try {
            while (!this.closed && this.pending.length) {
                const pcm = this.pending.shift();
                if (this.pending.length === 0) this.overloaded = false;
                try {
                    const result = await this.invoke('deepseek_translate_segment', {
                        request: { ...this.config, pcm: Array.from(pcm), previous: this.previous },
                    });
                    if (this.closed || !result?.translated) continue;
                    this.previous = [...this.previous, [result.original, result.translated]].slice(-2);
                    this.onSegment(result.original, result.translated);
                } catch (error) {
                    if (!this.closed) this.onError(String(error));
                }
            }
        } finally {
            this.processing = false;
            this._setBusy(false);
        }
    }

    /** Notify the UI once per transition, so it can show/hide "翻译中…". */
    _setBusy(active) {
        if (this.busy === active) return;
        this.busy = active;
        this.onProcessing?.(active);
    }

    close() {
        this.closed = true;
        clearTimeout(this.idleTimer);
        this.pending.length = 0;
        this.chunks.length = 0;
        this.previous.length = 0;
        this.preroll = null;
        this._setBusy(false);
    }
}
