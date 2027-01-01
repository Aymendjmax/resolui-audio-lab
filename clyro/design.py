"""Clyro v4: every sound is sculpted for one picture gesture (length, envelope, moving filter, pitch, layers).
usage: python clyro/design.py <results dir> <out.wav>"""
import sys, pathlib
import numpy as np, scipy.signal as sg
from scipy.io import wavfile
res, out = map(pathlib.Path, sys.argv[1:3]); SR = 48000; rng = np.random.default_rng(11)

def load(role, pre):
    sr, x = wavfile.read(next((res / role).glob(pre + "*.wav")))
    x = x.astype(float) / (np.iinfo(x.dtype).max if x.dtype.kind == "i" else 1)
    if x.ndim == 2: x = x.mean(1)
    if sr != SR: x = sg.resample_poly(x, SR, sr)
    return x / np.abs(x).max()
AIR = load("whoosh_big", "665a9616"); FAST = load("whoosh_soft", "99eb6767"); POP = load("pop", "2ca2ac61")
CLK = load("click", "ad644b44"); KEYS = [load("key", p) for p in ("e53ccd7c", "2d12a7b1", "3c500956")]
PAPER = load("paper", "bdb09abd"); GLASS = load("chime", "bf1dabbe")

def filt(x, kind, f): return sg.sosfilt(sg.butter(3 if kind != "bp" else 2, f, kind, fs=SR, output="sos"), x)
def trans(x):                      # the first transient only
    on = int(np.argmax(np.abs(x) > .2 * np.abs(x).max())); return x[max(on - 96, 0):]
def pitch(x, semi):
    r = 2 ** (semi / 12); return np.interp(np.arange(0, len(x) - 1, r), np.arange(len(x)), x)
def shape(x, dur, attack=.002, decay=None):
    x = x[:int(dur * SR)].copy(); t = np.arange(len(x)) / SR
    x *= np.minimum(t / attack, 1) * np.exp(-t / (decay or dur / 3)) * np.clip((len(x) / SR - t) / .02, 0, 1)
    return x / (np.abs(x).max() + 1e-9)
def stretch(x, n, grain=.07):      # granular: any length, same colour
    g = int(grain * SR); hop = g // 4; w = np.hanning(g); y = np.zeros(n + g)
    core = x[np.abs(x) > .08].size and x[np.argmax(np.abs(x) > .08): len(x) - np.argmax(np.abs(x[::-1]) > .08)]
    for i in range(0, n, hop):
        j = int(np.clip(i / n * (len(core) - g) + rng.integers(-hop, hop), 0, len(core) - g))
        y[i:i + g] += core[j:j + g] * w
    return y[:n]
def curve(points, n): p = np.array(points, float); return np.interp(np.linspace(0, 1, n), p[:, 0], p[:, 1])
def sweep(x, cut):                  # moving low-pass, cut = points (0..1, Hz)
    f, t, Z = sg.stft(x, SR, nperseg=1024); c = curve(cut, Z.shape[1])
    Z *= 1 / np.sqrt(1 + (f[:, None] / c[None, :]) ** 6)
    return sg.istft(Z, SR, nperseg=1024)[1][:len(x)]
def gesture(src, dur, env, cut, semi=0, hp=120):
    n = int(dur * SR); y = stretch(pitch(src, semi), n)
    k = int(.03 * SR); y /= np.sqrt(sg.fftconvolve(y * y, np.ones(k) / k, "same").clip(0)) + .02   # flatten, then draw our own
    y = filt(sweep(y * curve(env, n) ** 1.6, cut), "hp", hp)
    return y / (np.abs(y).max() + 1e-9)

N = int(18.2 * SR); dry = np.zeros((N, 2)); send = np.zeros((N, 2))
def put(x, t, db, pan=0.0, wet=.1):
    i = int(round(t * SR)); 
    if i < 0: x, i = x[-i:], 0
    x = x[:N - i] * 10 ** (db / 20)
    p = curve(pan, len(x)) if isinstance(pan, list) else np.full(len(x), pan)
    a = (p + 1) * np.pi / 4; st = np.stack([x * np.cos(a), x * np.sin(a)], 1) * 1.3
    dry[i:i + len(x)] += st; send[i:i + len(x)] += st * wet

def sub(t, db, f0=110, f1=60, dur=.35):
    tt = np.arange(int(dur * SR)) / SR; f = f1 + (f0 - f1) * np.exp(-tt / .04)
    put(np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / (dur / 4)) * np.minimum(tt / .006, 1), t, db, 0, .03)
def f0(x):
    s = np.abs(np.fft.rfft(x[:SR], 1 << 17)); fr = np.fft.rfftfreq(1 << 17, 1 / SR); s[(fr < 150) | (fr > 3000)] = 0
    return fr[s.argmax()]
def tune(x, hz): return pitch(x, 12 * np.log2(hz / f0(x)))
D4, E4, Fs4, A4, B4, D5, E5, Fs5, A5, D6 = 293.7, 329.6, 370, 440, 493.9, 587.3, 659.3, 740, 880, 1174.7
glass = lambda hz, dur, att=.004: shape(filt(tune(GLASS, hz), "lp", 6500), dur, att, dur / 3.5)
def pop(t, db, hz, pan=0.0, body=True):
    put(shape(filt(tune(POP, hz), "lp", 5000), .16, .003, .04), t, db, pan, .12)
    if body: put(shape(filt(pitch(POP, -14), "lp", 900), .22, .006, .05), t, db - 5, pan, .06)
def key(t, db, pan=0.0, semi=0.0):
    k = KEYS[rng.integers(3)]
    put(shape(filt(pitch(trans(k), semi + rng.uniform(-1.5, 1.5) - 2), "lp", 4200), .07, .001, .018), t, db + rng.uniform(-3, 1), pan, .04)
def tap(t, db, semi=0.0, pan=0.0, dark=5000):
    put(shape(filt(pitch(trans(CLK), semi), "lp", dark), .14, .001, .03), t, db, pan, .08)

# 0.0  words breathe in from blur: dull -> clear air, no hit
put(gesture(AIR, .85, [(0,0),(.35,.7),(1,0)], [(0,500),(.5,3200),(1,900)], -3), 0.0, -24, 0, .25)
put(gesture(AIR, .55, [(0,0),(.5,.8),(1,0)], [(0,600),(.6,2600),(1,700)], -1), .55, -25, .15, .25)     # "that" un-blurs
pop(.90, -11, D5, .25)                                   # builds pill
pop(1.62, -13, A5, .12, False); put(glass(D6, .5), 1.63, -24, .15, .3)       # mascot wakes in the pill
put(gesture(FAST, .3, [(0,0),(.7,1),(1,0)], [(0,1500),(1,5000)], 2), 1.62, -24, [(0,0),(1,.5)])        # itself. slides
# 2.0-2.6  pill grows and swallows the frame
put(gesture(AIR, .75, [(0,0),(.45,.35),(.82,1),(1,0)], [(0,250),(.8,5500),(1,1500)], -5, 60), 1.92, -10, 0, .2)
put(shape(filt(pitch(POP, -19), "lp", 700), .5, .12, .18), 2.08, -14)                                  # elastic inflate
sub(2.46, -13, 120, 52, .5)
put(gesture(AIR, .9, [(0,1),(.15,.7),(1,0)], [(0,7000),(1,600)], 3, 300), 2.48, -19, 0, .45)           # into the sky
def word(t, hz, n, dur):                                 # letters settle one by one, then the word rings
    for i in range(n): tap(t + i * dur / n, -25 + i * .7, -3 + i * 1.2, -.25 + .5 * i / n, 3500)
    put(glass(hz, 1.0, .02), t + dur, -17, 0, .35)
word(2.58, D5, 5, .25)
for t, hz, nletters, dur in [(3.33, Fs5, 9, .36), (4.33, A5, 5, .26)]:
    put(gesture(FAST, .42, [(0,0),(.4,1),(1,0)], [(0,900),(.45,4500),(1,900)], -2), t, -17, [(0,-.1),(1,.1)], .18)  # reel scroll
    word(t + .17, hz, nletters, dur)
# 4.8-5.9  giant mascot swallows the screen, then leaves
put(gesture(AIR, .95, [(0,0),(.55,.5),(.9,1),(1,0)], [(0,180),(.9,2400),(1,500)], -9, 45), 4.62, -8, [(0,-.3),(1,.1)], .15)
put(shape(filt(pitch(POP, -22), "lp", 500), .6, .18, .2), 5.05, -11)
sub(5.30, -9, 130, 45, .6)
put(gesture(AIR, .55, [(0,1),(.3,.6),(1,0)], [(0,3500),(1,350)], -4, 80), 5.33, -15, [(0,0),(1,-.4)], .3)
# 5.5-6.2 "hire a developer" typed: dry, small, plain (the old way)
for a, b, n in [(5.50, 5.70, 6), (5.82, 6.18, 9)]:
    for t in np.linspace(a, b, n): key(t, -17, rng.uniform(-.2, .2), -2)
# 6.4 invoice unfolds and ages
put(shape(filt(pitch(PAPER, -2)[int(np.argmax(np.abs(PAPER) > .15)):], "lp", 6000), .55, .02, .25), 6.38, -13, 0, .1)
put(gesture(PAPER, .6, [(0,0),(.3,.6),(1,0)], [(0,4000),(1,700)], -7), 6.65, -22, 0, .15)
sub(6.46, -19, 95, 70, .2)
put(gesture(AIR, .45, [(0,0),(.6,1),(1,0)], [(0,600),(.6,5000),(1,2000)], 2), 6.92, -17, 0, .3)        # dissolve
for i, (hz, p) in enumerate(zip([D5, E5, Fs5, A5, B4 * 2, D6, E5 * 2], [.1, -.3, -.55, .45, .55, -.6, .3])):
    pop(7.14 + i * .052, -17 + i * .5, hz, p, False)                                                   # seven apps
for hz, d in [(D4, -21), (A4, -23), (Fs5, -25)]: put(glass(hz, 1.4, .08), 7.45, d, 0, .4)              # every month.
# 8.1 grid lands
put(gesture(AIR, .4, [(0,0),(.5,1),(1,0)], [(0,500),(.5,3000),(1,800)], -2), 7.92, -20, 0, .25)
for i, t in enumerate([8.09, 8.13, 8.17, 8.22, 8.27, 8.32]): tap(t, -22, -6 + i, rng.uniform(-.6, .6), 2500)
pop(8.18, -14, E5)
put(gesture(FAST, .45, [(0,0),(.6,.8),(1,0)], [(0,600),(.7,2200),(1,700)], -4), 9.05, -23, [(0,.8),(1,.4)])  # hand flies in
pop(9.33, -19, A5, .4, False)                                                                          # tile lights green
tap(9.60, -12, -7, .45, 2500); sub(9.60, -21, 140, 90, .15)                                            # grab
put(gesture(PAPER, .6, [(0,0),(.25,.9),(.7,.7),(1,0)], [(0,900),(.5,2600),(1,1200)], -4), 9.66, -18, [(0,.5),(1,-.25)], .1)  # drag
tap(10.24, -9, -2, -.15); pop(10.27, -12, D5, -.15); sub(10.25, -14, 110, 62, .3)                      # magnetic drop
put(glass(A5, .9), 10.31, -20, -.1, .35)
s = "bring my stuff from shopify"
for i, (c, t) in enumerate(zip(s, np.linspace(11.22, 11.96, len(s)) + rng.uniform(-.008, .008, len(s)))):
    key(t, -19 if c != " " else -22, -.3 + .6 * i / len(s), 1.5 if c == " " else 0)
tap(12.30, -15, -4)                                                                                    # send
put(gesture(FAST, .65, [(0,0),(.75,1),(1,0)], [(0,500),(.8,6000),(1,1500)], -3, 90), 12.20, -11, [(0,0),(1,-.5)], .25)
pop(12.86, -18, A4, -.2)
# 13.0-13.9 progress: one glass tone that climbs with the real percentage, plus ticks
pts = np.array([[12.95,0],[13.15,3],[13.35,13],[13.5,69],[13.75,94],[14.0,99],[14.15,100]], float)
n = int((14.15 - 12.95) * SR); pc = np.interp(12.95 + np.arange(n) / SR, pts[:,0], pts[:,1])
ph = 2 * np.pi * np.cumsum(D4 * 2 ** (pc / 100 * 2)) / SR
rise = (np.sin(ph) + .25 * np.sin(2 * ph)) * np.linspace(.25, 1, n) * np.clip(np.arange(n) / (.08 * SR), 0, 1) * np.clip((n - np.arange(n)) / (.05 * SR), 0, 1)
put(filt(rise, "lp", 3500), 12.95, -25, 0, .35)
for q in range(5, 100, 5): tap(float(np.interp(q, pts[:,1], pts[:,0])), -27 + q * .06, -4 + q * .09, -.4 + .008 * q, 3800)
put(glass(A5, 1.1), 14.15, -13, -.1, .4); put(glass(D6, 1.2), 14.23, -13, .1, .4)                       # 100%
put(gesture(AIR, .65, [(0,0),(.35,1),(1,0)], [(0,3000),(.4,1800),(1,400)], -3), 14.22, -17, [(0,.2),(1,-.8)], .25)  # bar exits
# 14.75 logo: swell that ends on the reveal, then a soft chord
rv = shape(filt(tune(GLASS, D5), "lp", 5000), .7, .003, .25)[::-1]
put(rv, 14.80 - len(rv) / SR, -18, 0, .3)
sub(14.80, -15, 100, 55, .7); pop(14.80, -15, D5); tap(14.80, -17, -5, 0, 3000)
for i, (hz, d) in enumerate([(D4, -13), (A4, -16), (D5, -16), (E5, -19), (Fs5, -18)]):
    put(glass(hz, 2.5, .012), 14.81 + i * .018, d - 3.5, (-1) ** i * .18, .5)
pop(15.72, -20, Fs5, 0, False)                                                                          # signature tag

for ch in range(2):                                      # one room
    t = np.arange(int(1.3 * SR)) / SR; ir = np.random.default_rng(20 + ch).standard_normal(len(t)) * np.exp(-t / .22); ir[:int(.018 * SR)] = 0
    ir = filt(ir, "bp", [220, 5500]); ir /= np.sqrt((ir ** 2).sum()); dry[:, ch] += sg.fftconvolve(send[:, ch], ir)[:N] * .8
mix = sg.sosfilt(sg.butter(4, 85, "hp", fs=SR, output="sos"), dry, axis=0)
mix = sg.sosfilt(sg.butter(2, 11000, "lp", fs=SR, output="sos"), mix, axis=0)
c = np.percentile(np.abs(mix), 99.8); mix = np.tanh(mix / c) * .8
mix[-int(.4 * SR):] *= np.linspace(1, 0, int(.4 * SR))[:, None]
wavfile.write(out, SR, mix.astype(np.float32)); print("ok")
