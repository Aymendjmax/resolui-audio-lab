"""Clyro v3: same events.json timing, real CC0 recordings, one shared room, far fewer layers.
usage: python clyro/mix.py <resolui repo> <results dir> <out raw.wav>"""
import json, sys, subprocess, pathlib
import numpy as np, scipy.signal as sg
from scipy.io import wavfile

repo, res, out = map(pathlib.Path, sys.argv[1:4])
SR = 48000
PICK = {  # chosen from rank.txt: strong/plausible AND "sounds most like" agrees with the role
    "whoosh_soft": ["99eb6767", "96814a80"], "whoosh_big": ["665a9616"], "click": ["ad644b44"],
    "pop": ["2ca2ac61"], "key": ["e53ccd7c", "2d12a7b1", "3c500956"], "paper": ["bdb09abd"], "chime": ["bf1dabbe"]}

def load(role, prefix):
    f = next((res / role).glob(prefix + "*.wav"))
    sr, x = wavfile.read(f)
    x = x.astype(float) / (np.iinfo(x.dtype).max if x.dtype.kind == "i" else 1)
    if x.ndim == 2: x = x.mean(1)
    x = sg.sosfilt(sg.butter(2, 70, "hp", fs=sr, output="sos"), x)
    return x if sr == SR else sg.resample_poly(x, SR, sr)
bank = {r: [load(r, p) for p in ps] for r, ps in PICK.items()}

def env(x): 
    n = int(.03 * SR); return np.sqrt(sg.fftconvolve(x * x, np.ones(n) / n, "same").clip(0))
def cut(x, start, length, fin=.003, fout=.04):
    s = x[max(start, 0):max(start, 0) + int(length * SR)].copy()
    a, b = min(int(fin * SR), len(s)), min(int(fout * SR), len(s))
    s[:a] *= np.linspace(0, 1, a); s[len(s) - b:] *= np.linspace(1, 0, b) ** 2
    return s / (env(s).max() + 1e-9) * .2
def hit(x, length, fout):
    on = int(np.argmax(np.abs(x) > .2 * np.abs(x).max()))
    return cut(x, on - int(.002 * SR), length, .002, fout)
def pitch(x, semi):
    r = 2 ** (semi / 12); return np.interp(np.arange(0, len(x) - 1, r), np.arange(len(x)), x)

proj = json.load(open(repo / "examples/clyro/events.json"))
N = int(21 * SR); mix = np.zeros((N, 2)); send = np.zeros(N)
def place(s, t, db, pan=0.0, wet=.12):
    i = int(round(t * SR))
    if i < 0: s, i = s[-i:], 0
    s = s[:N - i] * 10 ** ((db + 20) / 20)
    a = (np.clip(pan, -1, 1) + 1) * np.pi / 4
    mix[i:i + len(s), 0] += s * np.cos(a) * 1.41; mix[i:i + len(s), 1] += s * np.sin(a) * 1.41
    send[i:i + len(s)] += s * wet

rng = np.random.default_rng(3); k = 0
def key(t, db, pan=0.0):
    global k
    s = hit(bank["key"][k % 3], .09, .03); k += 1
    place(pitch(s, rng.uniform(-1, 1)), t, db + rng.uniform(-2, 1), pan, .06)
def click(t, db, pan=0.0, semi=0.0):
    place(pitch(hit(bank["click"][0], .16, .08), semi), t, db, pan)

thumps, tile, last = [], 0, {}
for e in proj["events"]:
    fx, t, db = e["fx"], e.get("t", 0), e.get("db", -25)
    if e.get("layer") == "depth" or e.get("reverse"): continue
    p = e.get("pan", 0.0); p0, p1 = p if isinstance(p, list) else (p, p)
    if fx == "whoosh":
        big = db >= -24
        x = bank["whoosh_big" if big else "whoosh_soft"][0 if big else int(t * 10) % 2]
        d, pk = e["dur"], e.get("peak", .5)
        before, after = d * pk + .08, d * (1 - pk) + .22
        c = int(np.argmax(env(x))); start = max(c - int(before * SR), 0)
        s = cut(x, start, before + after, min(.12, before * .6), after * .7)
        place(s, t + d * pk - (c - start) / SR, db - (0 if big else 2), (p0 + p1) / 2, .18)
    elif fx == "pop":
        place(hit(bank["pop"][0], .22, .1), t, db, p0); last["pop"] = t
    elif fx == "detent":
        if abs(t - last.get("pop", -9)) > .06:   # one sound per moment
            click(t, db - 1, p0)
    elif fx == "plink":
        place(pitch(hit(bank["pop"][0], .16, .08), tile * 1.2), t, db - 2, p0); tile += 1
    elif fx == "typed":
        ts = e.get("times") or np.linspace(e["t_start"], e["t_end"], e["count"])
        for x in ts: key(x, db - 2)
        click(e["lock_t"], db - 1, semi=2)
    elif fx == "text_burst":
        for j, x in enumerate(np.linspace(e["t_start"], e["t_end"], len(e["text"]))):
            key(x, db - 3 - (3 if e["text"][j] == " " else 0), -.3 + .6 * j / len(e["text"]))
    elif fx == "keytick": key(t, db - 2, p0)
    elif fx == "paper": place(cut(bank["paper"][0], int(np.argmax(np.abs(bank["paper"][0]) > .15 * np.abs(bank["paper"][0]).max())), .45, .01, .2), t, db, p0)
    elif fx == "progress":
        pts = np.array(e["points"], float)
        for pc in np.arange(5, 101, 6):
            click(float(np.interp(pc, pts[:, 1], pts[:, 0])), -31 + 7 * pc / 100, -.4 + .8 * pc / 100, 3 * pc / 100)
    elif fx == "ratchet_decel":
        tt, dt = e["end_t"], .045
        for j in range(8):
            tt -= dt; dt /= .8; click(tt, -30 + rng.uniform(-1, 1), semi=2)
    elif fx == "thump": thumps.append(e)

chime = hit(bank["chime"][0], 2.8, 1.6)
place(chime, 13.72, -26, .1, .3)
place(pitch(chime, -5), 14.87, -21, 0, .35)
place(hit(bank["pop"][0], .2, .1), 1.455, -30)

# one shared small room glues the different recordings together
n = int(.7 * SR); tail = np.arange(n) / SR
for ch in range(2):
    ir = np.random.default_rng(10 + ch).standard_normal(n) * np.exp(-tail / .11); ir[:int(.012 * SR)] = 0
    ir = sg.sosfilt(sg.butter(2, [250, 6000], "bp", fs=SR, output="sos"), ir); ir /= np.sqrt((ir ** 2).sum())
    mix[:, ch] += sg.fftconvolve(send, ir)[:N]

# thumps had no acceptable recording: keep the skill's synthesized one
tp = out.with_name("thumps.json"); tw = out.with_name("thumps.wav")
tp.write_text(json.dumps({"meta": proj["meta"], "events": thumps}))
subprocess.run([sys.executable, str(repo / "resolui/scripts/render.py"), "--project", str(tp.resolve()), "--out", str(tw.resolve())], check=True)
sr, th = wavfile.read(tw); th = th.astype(float) / (np.iinfo(th.dtype).max if th.dtype.kind == "i" else 1)
m = min(len(th), N); mix[:m] += th[:m] * .8
mix = mix[:int((proj["meta"]["duration"] + .6) * SR)]
mix = sg.sosfilt(sg.butter(4, 95, "hp", fs=SR, output="sos"), mix, axis=0)
c = np.percentile(np.abs(mix), 99.7)          # tame single peaks so the master can reach its loudness
mix = np.tanh(mix / c) * c
wavfile.write(out, SR, mix.astype(np.float32))
print("ok", len(mix) / SR)
