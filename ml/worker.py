#!/usr/bin/env python3
"""Deep mode model worker for the visualizer.

Reads live stereo audio (48 kHz float32) on stdin, runs the heavy models on a rolling window,
and writes results on stdout. Everything is labelled with absolute frame numbers, so the app
can line results up with what is being heard (Deep mode delays the audio by several seconds).

stdin packets:   <u64 start_frame> <u32 n_frames> <u32 reserved> <n_frames * 2 float32 LE>
stdout messages: <u32 json_len> <json> <u32 payload_len> <payload>
stderr:          log lines

File mode (`worker.py --file <dir> [model]`): analyzes <dir>/audio.f32 (48 kHz stereo float32,
decoded by the app) as a whole, at the highest quality, and writes <dir>/stems.i16 and
<dir>/analysis.json. Progress goes out as {"type": "progress"} messages.

Models: Demucs stem separation (htdemucs_6s by default: drums, bass, other, vocals, guitar,
piano; or htdemucs: the first four; chosen by the first command-line argument), CREPE vocal pitch on the vocal stem, Basic Pitch
notes on each tonal stem (bass, other, vocals; tagged), Beat This! beats and downbeats.
"""

import json
import os
import struct
import sys
import tempfile
import threading
import time
import traceback

import numpy as np

RATE = 48000
HOP_S = 2.0  # new region every 2 s
CTX_L = 2.0  # context before the region
CTX_R = 1.5  # context after the region (this is why Deep mode needs a delay)
BEAT_WINDOW_S = 12.0
CREPE_HOP = 480  # frames at 48 kHz = 10 ms

# Keep a private handle on the real stdout for protocol messages, then point fd 1 at stderr so
# anything libraries print (including C extensions) can't corrupt the message stream.
OUT = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
sys.stdout = sys.stderr
OUT_LOCK = threading.Lock()


def log(*args):
    print("[worker]", *args, file=sys.stderr, flush=True)


def send(msg, payload=b""):
    j = json.dumps(msg).encode()
    with OUT_LOCK:
        OUT.write(struct.pack("<I", len(j)))
        OUT.write(j)
        OUT.write(struct.pack("<I", len(payload)))
        OUT.write(payload)
        OUT.flush()


class Ring:
    """Absolute-indexed stereo audio history."""

    def __init__(self, secs=40.0):
        self.cap = int(secs * RATE)
        self.buf = np.zeros((self.cap, 2), np.float32)
        self.end = 0  # absolute index of the next frame
        self.cond = threading.Condition()
        self.closed = False

    def write(self, start, frames):
        with self.cond:
            if start != self.end:
                if start > self.end and start - self.end < self.cap:
                    self._put(self.end, np.zeros((start - self.end, 2), np.float32))
                self.end = start
            self._put(start, frames)
            self.end = start + len(frames)
            self.cond.notify_all()

    def _put(self, start, frames):
        n = len(frames)
        if n >= self.cap:
            frames = frames[-self.cap:]
            start += n - self.cap
            n = self.cap
        i = start % self.cap
        first = min(n, self.cap - i)
        self.buf[i:i + first] = frames[:first]
        self.buf[:n - first] = frames[first:]

    def read(self, a, b):
        out = np.zeros((b - a, 2), np.float32)
        with self.cond:
            lo = max(a, self.end - self.cap, 0)
            hi = min(b, self.end)
            if hi > lo:
                idx = (np.arange(lo, hi) % self.cap)
                out[lo - a:hi - a] = self.buf[idx]
        return out

    def wait_for(self, frame):
        with self.cond:
            while self.end < frame and not self.closed:
                self.cond.wait(0.5)
            return not self.closed


def reader(ring):
    inp = sys.stdin.buffer
    try:
        while True:
            head = inp.read(16)
            if len(head) < 16:
                break
            start, n, _ = struct.unpack("<QII", head)
            data = inp.read(n * 8)
            if len(data) < n * 8:
                break
            ring.write(start, np.frombuffer(data, "<f4").reshape(n, 2).copy())
    finally:
        with ring.cond:
            ring.closed = True
            ring.cond.notify_all()


def main():
    ring = Ring()
    threading.Thread(target=reader, args=(ring,), daemon=True).start()

    send({"type": "status", "text": "Loading models…"})
    import torch
    import torchaudio.functional as AF

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log("device", dev)

    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model_name = sys.argv[1] if len(sys.argv) > 1 else "htdemucs_6s"
    log("stem model", model_name)
    demucs = get_model(model_name)
    demucs.to(dev).eval()
    sources = list(demucs.sources)  # drums, bass, other, vocals[, guitar, piano]
    sr_d = demucs.samplerate

    import torchcrepe

    models = {"crepe": True}
    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model as BPModel
        from basic_pitch.inference import predict as bp_predict

        bp_model = BPModel(ICASSP_2022_MODEL_PATH)
        models["basic_pitch"] = True
    except Exception as e:  # noqa: BLE001
        log("basic pitch unavailable:", e)
        bp_model = None
    try:
        from beat_this.inference import Audio2Beats

        a2b = Audio2Beats(checkpoint_path="final0", device=dev, dbn=False)
        models["beat_this"] = True
    except Exception as e:  # noqa: BLE001
        log("beat_this unavailable:", e)
        a2b = None

    send({"type": "status", "text": "Running", "ready": True, "models": models})
    hop_n = int(HOP_S * RATE)
    ctx_l = int(CTX_L * RATE)
    ctx_r = int(CTX_R * RATE)
    shm = "/dev/shm" if os.path.isdir("/dev/shm") else None
    r0 = None

    while True:
        if r0 is None:
            if not ring.wait_for(ctx_r + hop_n):
                return
            r0 = max(0, ring.end - ctx_r - hop_n)
        r1 = r0 + hop_n
        if not ring.wait_for(r1 + ctx_r):
            return
        # Fell far behind (e.g. a stall): jump to the newest region so results stay usable.
        if ring.end - (r1 + ctx_r) > 3 * hop_n:
            r0 = ring.end - ctx_r - hop_n
            r1 = r0 + hop_n
        t_start = time.time()
        w0, w1 = r0 - ctx_l, r1 + ctx_r
        audio = ring.read(w0, w1)  # (n, 2)
        timings = {}

        # ---- Stems ----
        t = time.time()
        with torch.no_grad():
            x = torch.from_numpy(audio.T.copy()).to(dev)
            x = AF.resample(x, RATE, sr_d)
            ref = x.mean(0)
            mean, std = ref.mean(), ref.std() + 1e-8
            stems = apply_model(demucs, ((x - mean) / std)[None], device=dev, shifts=0, split=True, overlap=0.25, progress=False)[0]
            stems = stems * std + mean  # (n_stems, 2, T)
            stems = AF.resample(stems, sr_d, RATE)
            n = stems.shape[-1]
            if n < w1 - w0:
                stems = torch.nn.functional.pad(stems, (0, (w1 - w0) - n))
            stems = stems[..., : w1 - w0]
            mono = stems.mean(1)  # (n_stems, T)
        region = mono[:, ctx_l:ctx_l + hop_n].float().cpu().numpy().astype("<f4")
        timings["demucs"] = time.time() - t
        send({"type": "stems", "start": int(r0), "frames": int(hop_n), "names": sources}, region.tobytes())

        # Stems that are essentially silent in this window skip the models below (saves time;
        # e.g. no vocals in an instrumental, no piano in most rock).
        level_db = 10.0 * torch.log10(mono.pow(2).mean(-1) + 1e-12)
        active = {name: bool(level_db[i] > -50.0) for i, name in enumerate(sources)}

        # ---- Pitch lines (CREPE on the vocal and bass stems; both are usually monophonic) ----
        t = time.time()
        for kind, idx, fmin, fmax in (("vocals", sources.index("vocals"), 60.0, 1100.0), ("bass", sources.index("bass"), 33.0, 400.0)):
            # Frame k is centered at k * 10 ms from the window start.
            k0 = int(np.ceil(ctx_l / CREPE_HOP))
            k1 = int((ctx_l + hop_n) / CREPE_HOP)
            if not active[kind]:
                send({"type": kind, "start": int(w0 + k0 * CREPE_HOP), "hop": CREPE_HOP, "f0": [0.0] * (k1 - k0), "conf": [0.0] * (k1 - k0)})
                continue
            try:
                with torch.no_grad():
                    x16 = AF.resample(mono[idx][None], RATE, 16000)
                    f0, per = torchcrepe.predict(
                        x16, 16000, hop_length=160, fmin=fmin, fmax=fmax, model="full",
                        decoder=torchcrepe.decode.viterbi, return_periodicity=True, batch_size=1024, device=dev,
                    )
                    per = torchcrepe.filter.median(per, 3)
                    # Silence gate on the stem's plain level. (torchcrepe's own Silence filter is
                    # A-weighted, which wrongly mutes bass and dulls low voices.)
                    frames = torch.nn.functional.pad(x16, (512, 512)).unfold(-1, 1024, 160)[..., : per.shape[-1], :]
                    frame_db = 10.0 * torch.log10(frames.pow(2).mean(-1) + 1e-12)
                    per = torch.where(frame_db < -55.0, torch.zeros_like(per), per)
                f0 = f0[0].cpu().numpy()
                per = per[0].cpu().numpy()
                send({
                    "type": kind, "start": int(w0 + k0 * CREPE_HOP), "hop": CREPE_HOP,
                    "f0": [round(float(v), 2) for v in f0[k0:k1]],
                    "conf": [round(float(v), 3) for v in np.nan_to_num(per[k0:k1])],
                })
            except Exception:  # noqa: BLE001
                log("crepe failed:", traceback.format_exc())
        timings["crepe"] = time.time() - t

        # ---- Notes (Basic Pitch on each tonal stem, so every note knows its source) ----
        if bp_model is not None:
            t = time.time()
            try:
                import soundfile as sf

                notes = []
                # (stem, lowest Hz, highest Hz) — ranges suited to each part.
                parts = [("bass", 30.0, 400.0), ("other", 40.0, 2100.0), ("vocals", 70.0, 1300.0),
                         ("guitar", 70.0, 1400.0), ("piano", 27.0, 4200.0)]
                for name, fmin, fmax in [p for p in parts if p[0] in sources and active[p[0]]]:
                    idx = sources.index(name)
                    with tempfile.NamedTemporaryFile(suffix=".wav", dir=shm) as tmp:
                        sf.write(tmp.name, mono[idx].float().cpu().numpy(), RATE)
                        _, _, events = bp_predict(
                            tmp.name, bp_model, onset_threshold=0.5, frame_threshold=0.3,
                            minimum_note_length=80, minimum_frequency=fmin, maximum_frequency=fmax,
                            melodia_trick=True,
                        )
                    for (s, e, pitch, amp, _bends) in events:
                        fs, fe = w0 + int(s * RATE), w0 + int(e * RATE)
                        if r0 <= fs < r1:
                            notes.append([int(pitch), int(fs), int(fe), round(float(amp), 3), idx])
                send({"type": "notes", "start": int(r0), "end": int(r1), "notes": notes})
            except Exception:  # noqa: BLE001
                log("basic pitch failed:", traceback.format_exc())
            timings["basic_pitch"] = time.time() - t

        # ---- Beats (Beat This! on the last 12 s of the mix) ----
        if a2b is not None:
            t = time.time()
            try:
                b0 = max(0, w1 - int(BEAT_WINDOW_S * RATE))
                mix = ring.read(b0, w1).mean(1)
                beats, downbeats = a2b(mix, RATE)
                to_f = lambda xs: [int(b0 + x * RATE) for x in xs if r0 <= b0 + x * RATE < r1]  # noqa: E731
                send({"type": "beats", "start": int(r0), "end": int(r1), "beats": to_f(beats), "downbeats": to_f(downbeats)})
            except Exception:  # noqa: BLE001
                log("beat_this failed:", traceback.format_exc())
            timings["beat_this"] = time.time() - t

        total = time.time() - t_start
        send({"type": "timing", "total": round(total, 3), **{k: round(v, 3) for k, v in timings.items()}})
        r0 = r1


# ---------------------------------------------------------------------------------------------
# File mode: the whole song at once, best quality.

FILE_SHIFTS = 2  # Demucs passes with random time shifts, averaged (better separation)
FILE_OVERLAP = 0.25


def progress(text, fraction):
    send({"type": "progress", "text": text, "fraction": round(float(fraction), 4)})


def offline(out_dir, model_name):
    import torch
    import torchaudio.functional as AF

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    audio = np.fromfile(os.path.join(out_dir, "audio.f32"), dtype="<f4").reshape(-1, 2)
    total = len(audio)
    log("file mode:", total / RATE, "s on", dev, "with", model_name)

    # Overall progress: stage → (start, end) fractions.
    stages = {"load": (0.0, 0.05), "demucs": (0.05, 0.55), "crepe": (0.55, 0.7), "notes": (0.7, 0.94), "beats": (0.94, 1.0)}

    def stage(name, text, f=0.0):
        a, b = stages[name]
        progress(text, a + (b - a) * min(max(f, 0.0), 1.0))

    stage("load", "Loading models")
    import demucs.apply as dapply
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    demucs = get_model(model_name)
    demucs.to(dev).eval()
    sources = list(demucs.sources)
    sr_d = demucs.samplerate

    # ---- Stems: hook Demucs' progress bar (one call per shift) to report progress ----
    calls = {"n": 0}

    def tq(it, **_kw):
        items = list(it)
        k = calls["n"]
        calls["n"] += 1
        for i, x in enumerate(items):
            stage("demucs", "Separating stems", (k + i / max(len(items), 1)) / FILE_SHIFTS)
            yield x

    dapply.tqdm.tqdm = tq
    stage("demucs", "Separating stems")
    with torch.no_grad():
        x = AF.resample(torch.from_numpy(audio.T.copy()), RATE, sr_d)
        ref = x.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        stems = apply_model(demucs, ((x - mean) / std)[None], device=dev, shifts=FILE_SHIFTS, split=True,
                            overlap=FILE_OVERLAP, progress=True)[0]
        stems = stems * std + mean
        mono = AF.resample(stems.mean(1), sr_d, RATE)  # (n_stems, T)
    n = mono.shape[-1]
    if n < total:
        mono = torch.nn.functional.pad(mono, (0, total - n))
    mono = mono[:, :total].float().numpy()
    # Free the GPU for the next models (the live visualizer or a game may be using it too).
    del stems, x, demucs
    if dev == "cuda":
        torch.cuda.empty_cache()
    peak = float(max(np.abs(mono).max(), 1e-6))
    scale = max(peak, 1.0)
    (np.clip(mono.T / scale, -1.0, 1.0) * 32767.0).astype("<i2").tofile(os.path.join(out_dir, "stems.i16"))
    level_db = 10.0 * np.log10((mono ** 2).mean(-1) + 1e-12)
    active = {name: bool(level_db[i] > -50.0) for i, name in enumerate(sources)}
    result = {"names": sources, "frames": total, "stem_scale": scale, "model": model_name}

    # ---- Pitch lines: CREPE (full model, Viterbi) on the vocal and bass stems, in pieces ----
    import torchcrepe

    piece = 30 * RATE
    pad = RATE // 2
    for j, (kind, fmin, fmax) in enumerate((("vocals", 60.0, 1100.0), ("bass", 33.0, 400.0))):
        f0_all, conf_all = [], []
        sig = mono[sources.index(kind)]
        n_frames = total // CREPE_HOP
        if not active[kind]:
            result[kind] = {"hop": CREPE_HOP, "f0": [0.0] * n_frames, "conf": [0.0] * n_frames}
            continue
        for a in range(0, total, piece):
            stage("crepe", f"Tracking {kind} pitch", (j + a / total) / 2)
            lo, hi = max(0, a - pad), min(total, a + piece + pad)
            with torch.no_grad():
                x16 = AF.resample(torch.from_numpy(sig[lo:hi].copy())[None].to(dev), RATE, 16000)
                f0, per = torchcrepe.predict(x16, 16000, hop_length=160, fmin=fmin, fmax=fmax, model="full",
                                             decoder=torchcrepe.decode.viterbi, return_periodicity=True,
                                             batch_size=256, device=dev)
                per = torchcrepe.filter.median(per, 3)
                frames = torch.nn.functional.pad(x16, (512, 512)).unfold(-1, 1024, 160)[..., : per.shape[-1], :]
                frame_db = 10.0 * torch.log10(frames.pow(2).mean(-1) + 1e-12)
                per = torch.where(frame_db < -55.0, torch.zeros_like(per), per)
            f0, per = f0[0].cpu().numpy(), np.nan_to_num(per[0].cpu().numpy())
            # Keep the frames of [a, a + piece) (frame k of the piece is at lo + k * 10 ms).
            k0 = (a - lo) // CREPE_HOP
            k1 = k0 + (min(a + piece, total) - a) // CREPE_HOP
            f0_all.extend(round(float(v), 2) for v in f0[k0:k1])
            conf_all.extend(round(float(v), 3) for v in per[k0:k1])
        result[kind] = {"hop": CREPE_HOP, "f0": f0_all, "conf": conf_all}

    # ---- Notes: Basic Pitch on each tonal stem, whole length ----
    notes = []
    try:
        import soundfile as sf
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model as BPModel
        from basic_pitch.inference import predict as bp_predict

        bp_model = BPModel(ICASSP_2022_MODEL_PATH)
        parts = [("bass", 30.0, 400.0), ("other", 40.0, 2100.0), ("vocals", 70.0, 1300.0),
                 ("guitar", 70.0, 1400.0), ("piano", 27.0, 4200.0)]
        todo = [p for p in parts if p[0] in sources and active[p[0]]]
        for j, (name, fmin, fmax) in enumerate(todo):
            stage("notes", f"Finding {name} notes", j / len(todo))
            idx = sources.index(name)
            with tempfile.NamedTemporaryFile(suffix=".wav", dir=out_dir) as tmp:
                sf.write(tmp.name, mono[idx], RATE)
                _, _, events = bp_predict(tmp.name, bp_model, onset_threshold=0.5, frame_threshold=0.3,
                                          minimum_note_length=80, minimum_frequency=fmin, maximum_frequency=fmax,
                                          melodia_trick=True)
            for (s, e, pitch, amp, _bends) in events:
                notes.append([int(pitch), int(s * RATE), int(e * RATE), round(float(amp), 3), idx])
    except Exception:  # noqa: BLE001
        log("basic pitch failed:", traceback.format_exc())
    notes.sort(key=lambda v: v[1])
    result["notes"] = notes

    # ---- Beats: Beat This! on the whole mix ----
    stage("beats", "Finding beats")
    try:
        from beat_this.inference import Audio2Beats

        a2b = Audio2Beats(checkpoint_path="final0", device=dev, dbn=False)
        beats, downbeats = a2b(audio.mean(1), RATE)
        result["beats"] = [int(b * RATE) for b in beats]
        result["downbeats"] = [int(b * RATE) for b in downbeats]
    except Exception:  # noqa: BLE001
        log("beat_this failed:", traceback.format_exc())
        result["beats"], result["downbeats"] = [], []

    tmp = os.path.join(out_dir, "analysis.json.tmp")
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, os.path.join(out_dir, "analysis.json"))
    progress("Done", 1.0)
    send({"type": "done"})


if __name__ == "__main__":
    try:
        if len(sys.argv) > 2 and sys.argv[1] == "--file":
            offline(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "htdemucs_6s")
        else:
            main()
    except Exception:  # noqa: BLE001
        log(traceback.format_exc())
        send({"type": "status", "text": "Error: " + traceback.format_exc().strip().splitlines()[-1], "ready": False})
        sys.exit(1)
