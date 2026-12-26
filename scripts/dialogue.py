"""Render one dialogue timeline and restore it to a matching avatar video."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import wave

import numpy as np

RATE = 24000


def run(*args):
    return sp.check_output(list(map(str, args)))


def read(path):
    buf = run("ffmpeg", "-v", "error", "-xerror", "-i", path, "-map", "0:a:0",
              "-ar", RATE, "-ac", 2, "-f", "f32le", "-")
    a = np.frombuffer(buf, "<f4").reshape(-1, 2).copy()
    if not len(a) or not np.isfinite(a).all():
        raise ValueError(f"Empty or invalid audio: {path}")
    return a


def samples(t):
    if float(t) < 0:
        raise ValueError("Times must be nonnegative")
    return round(float(t) * RATE)


def silence(n):
    return np.zeros((n, 2), np.float32)


def write(path, a):
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, RATE, 0, "NONE", ""))
        out.writeframes(a.astype("<i2").tobytes())


def stamp(n):
    m, ms = divmod(round(n * 1000 / RATE), 1000)
    m, s = divmod(m, 60)
    h, m = divmod(m, 60)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def render(args):
    job = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    root = args.plan.parent
    sources = {k: read(root / v) for k, v in job["sources"].items()}
    parts = [silence(samples(job.get("lead", 0.06)))]
    pos = len(parts[0])
    cues, srt = [], []
    for i, item in enumerate(job["turns"], 1):
        role = item["role"]
        if role not in ("A", "B"):
            raise ValueError(f"Invalid role at turn {i}")
        key = item.get("source", role)
        y = sources[key]
        start = samples(item.get("in", 0))
        end = samples(item["out"]) if "out" in item else len(y)
        if not 0 <= start < end <= len(y):
            raise ValueError(f"Out-of-range cut at turn {i}: {len(y)/RATE:.6f}s available")
        clip = y[start:end].copy()
        if np.max(np.abs(clip)) < .0001:
            raise ValueError(f"Empty speech at turn {i}")
        clip *= 10 ** (float(item.get("gain_db", 0)) / 20)
        fade = min(samples(item.get("fade", .004)), len(clip)//2)
        if fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
            clip[:fade] *= ramp
            clip[-fade:] *= ramp[::-1]
        stop = pos + len(clip)
        text = item["text"].strip()
        if not text:
            raise ValueError(f"Missing text at turn {i}")
        cues.append(dict(role=role, source=key, start_sample=pos, end_sample=stop,
                         start=pos/RATE, end=stop/RATE, text=text))
        srt.append(f"{i}\n{stamp(pos)} --> {stamp(stop)}\n{text}\n")
        gap = samples(item.get("gap", .15))
        parts.extend((clip, silence(gap)))
        pos = stop + gap
    if {c["role"] for c in cues} != {"A", "B"}:
        raise ValueError("Both roles are required")
    full = np.concatenate(parts)
    peak = float(np.abs(full).max())
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("Check gain and source audio")
    scale = min(1., .98 / peak)
    full = np.rint(full * (scale * 32768)).astype("<i2")
    masked = full.copy()
    for c in cues:
        if c["role"] == "B":
            masked[c["start_sample"]:c["end_sample"]] = 0
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    p, q = out / "01_完整双人问答.wav", out / "02_数字人用_A原声_B静音.wav"
    write(p, full)
    write(q, masked)
    for path, ref in [(p, full), (q, masked)]:
        with wave.open(str(path)) as f:
            data = np.frombuffer(f.readframes(f.getnframes()), "<i2")
            if not np.array_equal(data, ref.reshape(-1)):
                raise RuntimeError("PCM verification failed")
    for c in cues:
        r = slice(c["start_sample"], c["end_sample"])
        if not np.any(full[r]) or (np.any(masked[r]) if c["role"] == "B"
                                   else not np.array_equal(masked[r], full[r])):
            raise RuntimeError("Invalid role mask")
    meta = dict(rate=RATE, samples=pos, seconds=pos/RATE, scale=scale, turns=cues)
    (out / "timeline.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "turns.srt").write_text("\n".join(srt), encoding="utf-8")
    print(f"Verified {len(cues)} turns, {pos} samples each, {pos/RATE:.4f}s, scale {scale:.4f}")
    print("B intervals:", [(c["start"], c["end"]) for c in cues if c["role"] == "B"])


def probe(path):
    return json.loads(run("ffprobe", "-v", "error", "-show_streams", "-of", "json", path))["streams"]


def vhash(path):
    return run("ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-c:v", "copy", "-f", "hash", "-")


def check_sync(ref, test, label):
    # Compare voiced windows across the clip. Report lag changes instead of stretching speech.
    x, y = (z.mean(axis=1, dtype=np.float64) for z in (ref, test))
    width, radius = RATE // 3, RATE
    nfft = 1 << (width + 2 * radius - 1).bit_length()
    runs = []
    count = bad = 0
    for i in range(0, len(x)-width+1, width//2):
        a = x[i:i+width]
        if np.std(a) < .004:
            continue
        count += 1
        left = max(0, i-radius)
        b = y[left:i+width+radius]
        if len(b) < width:
            bad += 1
            continue
        corr = np.fft.irfft(np.fft.rfft(b, nfft)*np.fft.rfft(a, nfft).conj(), nfft)[:len(b)-width+1]
        sq = np.r_[0, np.cumsum(b*b)]
        corr /= np.sqrt((np.maximum(0, sq[width:]-sq[:-width])+1e-12) * np.dot(a,a))
        j = int(np.argmax(corr))
        lag = left+j-i
        if corr[j] < .85:
            bad += 1
            continue
        if not runs or abs(runs[-1][0]-lag) > 12:
            runs.append([lag, round(i/RATE,3), 0, 0])
        runs[-1][2] = round((i+width)/RATE,3)
        runs[-1][3] += 1
    print(label, "lag samples / from s / to s / windows:", runs[:20], "unmatched:", bad, "/", count)
    if count == 0 or bad > .03 * count or not runs or any(abs(r[0]) > 120 for r in runs):
        raise ValueError("Sync check failed. Review source identity and pauses before replacing audio.")


def one(folder, pattern):
    files = list(folder.glob(pattern))
    if len(files) != 1:
        raise ValueError(f"Need one {pattern} in {folder}")
    return files[0]


def spans(full, muted):
    diff = (full != muted).any(axis=1)
    if not diff.any() or np.any(muted[diff]):
        raise ValueError("Expected a matched pair with B replaced by digital silence")
    nz = np.flatnonzero(diff)
    return [(int(g[0]), int(g[-1]+1)) for g in np.split(nz, np.where(np.diff(nz) > RATE*.18)[0]+1)]


def restore(args):
    full = read(one(args.audio, "01_*.wav"))
    mute = read(one(args.audio, "02_*.wav"))
    if len(full) != len(mute):
        raise ValueError("Unequal track lengths")
    spans(full, mute)
    streams = probe(args.video)
    v, a = [next(s for s in streams if s["codec_type"] == kind) for kind in ("video", "audio")]
    if any(abs(float(s.get("start_time", 0))) > .005 for s in (v,a)):
        raise ValueError("Check stream start timestamps manually")
    target = samples(v["duration"])
    # Positions given on the original time base. Insert only verified silent pauses.
    for spec in sorted(args.insert, key=lambda t: float(t.split(":")[0]), reverse=True):
        i, n = map(samples, spec.split(":"))
        if i > len(full) or not n or np.max(np.abs(full[max(i-120,0):i+120])) > .02:
            raise ValueError("Choose a quiet boundary for silence insertion")
        full, mute = (np.concatenate((z[:i], silence(n), z[i:])) for z in (full, mute))
    check_sync(mute, read(args.video), "A vs avatar")
    if abs(target-len(full)) > RATE*.1:
        raise ValueError(f"Check length difference {(target-len(full))/RATE:+.6f}s")
    if target < len(full) and np.max(np.abs(full[target:])) > .001:
        raise ValueError("Video ends during audible material")
    full, mute = (np.concatenate((z[:target], silence(max(0,target-len(z))))) for z in (full,mute))
    questions = spans(full, mute)
    if args.out.suffix.lower() != ".mp4" or args.out.exists():
        raise ValueError("Choose a new .mp4 output")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        wav, mp4 = Path(temp)/"full.wav", Path(temp)/"clean.mp4"
        write(wav, np.rint(np.clip(full*32768, -32768,32767)))
        run("ffmpeg", "-nostdin", "-n", "-v", "error", "-i", args.video, "-i", wav,
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
            "-ar", "48000", "-b:a", "256k", "-metadata:s:a:0", "language="+args.lang,
            "-movflags", "+faststart", mp4)
        run("ffmpeg", "-v", "error", "-xerror", "-i", mp4, "-f", "null", "-")
        if vhash(args.video) != vhash(mp4):
            raise ValueError("Video stream differs")
        result = read(mp4)
        if abs(len(result)-target) > RATE*.05:
            raise ValueError("Unexpected AAC length")
        check_sync(full, result, "Full mix vs output")
        for l, r in questions:
            x, y = full[l:r].flatten().astype(float), result[l:r].flatten().astype(float)
            score = np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-15)
            print(f"B {l/RATE:.3f}-{r/RATE:.3f}s: {score:.5f}")
            if score < .94:
                raise ValueError("Check restored B audio")
        with mp4.open("rb") as f, args.out.open("xb") as out:
            shutil.copyfileobj(f, out)
    print("Verified unchanged video stream and restored audio:", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("mix")
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    p.set_defaults(func=render)
    p = commands.add_parser("restore")
    p.add_argument("video", type=Path)
    p.add_argument("audio", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--lang", default="und")
    p.add_argument("--insert", action="append", default=[], metavar="AT:SECONDS")
    p.set_defaults(func=restore)
    opts = parser.parse_args()
    opts.func(opts)
