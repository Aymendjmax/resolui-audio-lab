"""Openverse (CC0 only) -> download -> Earshot rank -> results/"""
import json, pathlib, subprocess, time, urllib.parse, urllib.request

UA = {"User-Agent": "resolui-audio-lab/0.1"}
out = pathlib.Path("results"); out.mkdir(exist_ok=True)

def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
        return r.read()

for q in json.load(open("cloud/queries.json")):
    folder = out / q["name"]; folder.mkdir(exist_ok=True)
    found = {}
    for term in q["search"]:
        url = "https://api.openverse.org/v1/audio/?" + urllib.parse.urlencode(
            {"q": term, "license": "cc0", "page_size": 20})
        for it in json.loads(get(url))["results"]:
            if it.get("duration") and it["duration"] <= q["max_ms"]:
                found.setdefault(it["id"], it)
        time.sleep(4)
    items = []
    for it in list(found.values()):
        if len(items) == 14:
            break
        path = folder / (it["id"] + ".audio")
        try:
            path.write_bytes(get(it["url"]))
            wav = path.with_suffix(".wav")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ar", "48000", str(wav)], check=True)
            path.unlink()
        except Exception as e:
            print("skip", it["id"], e); continue
        items.append({"file": wav.name, "title": it["title"], "creator": it.get("creator"),
                      "license": it["license"], "page": it.get("foreign_landing_url"), "ms": it["duration"]})
        time.sleep(1)
    (folder / "sources.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    if not items:
        raise SystemExit("no candidates for " + q["name"])
    r = subprocess.run(["earshot", "rank", q["describe"], *[str(folder / i["file"]) for i in items]],
                       capture_output=True, text=True)
    (folder / "rank.txt").write_text(r.stdout + r.stderr)
    print(q["name"], r.stdout, r.stderr)
    if r.returncode:
        raise SystemExit(r.returncode)
