"""One fixed claim, four controlled images. Run from the pilot directory."""
import argparse
import base64
import json
from pathlib import Path
import struct
from urllib import error, request
import zlib

from audit import BLUE, RED, SCENE, claim, margin, toy

MODEL = "qwen2.5vl:3b"
CASES = {
    "original": SCENE,
    "target": (BLUE, BLUE, BLUE, BLUE),
    "control": (RED, RED, BLUE, BLUE),
    "swap": (BLUE, RED, BLUE, BLUE),
}
PROMPT = ("Does the image support this claim? " + claim(RED) +
          " Answer yes if supported, no if contradicted, uncertain if unclear.")


def png(scene):
    """Match the 336px RGB stimulus in qwen.py without requiring Pillow."""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data)))

    white = b"\xff" * 3
    blank = b"\x00" + white * 336
    pixels = bytearray()
    for a, b in (scene[:2], scene[2:]):
        row = (b"\x00" + white * 14 + bytes(a) * 140 + white * 28 +
               bytes(b) * 140 + white * 14)
        pixels.extend(blank * 14 + row * 140 + blank * 14)
    header = struct.pack(">IIBBBBB", 336, 336, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
            chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def ollama(image):
    body = {"model": MODEL, "stream": False, "keep_alive": "5m",
            "options": {"temperature": 0, "num_predict": 32},
            "messages": [{"role": "user", "content": PROMPT,
                          "images": [base64.b64encode(image).decode("ascii")]}]}
    req = request.Request("http://127.0.0.1:11434/api/chat",
                          data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
    try:
        with request.urlopen(req, timeout=180) as response:
            result = json.load(response)
    except error.HTTPError as exc:
        raise SystemExit(f"Ollama HTTP {exc.code}: {exc.read().decode(errors='replace')}\n"
                         f"Check ollama list and run ollama pull {MODEL} if missing.") from exc
    except (error.URLError, TimeoutError) as exc:
        raise SystemExit(f"Start or check Ollama on port 11434. {exc}") from exc
    if "error" in result:
        raise SystemExit(result["error"])
    return result["message"]["content"]


def run(backend):
    score = toy
    if backend == "qwen":
        from qwen import load
        score = load()

    rows = {}
    print(PROMPT)
    for name, scene in CASES.items():
        row = {"scene": scene, "expected": "yes" if scene[0] == RED else "no"}
        if backend == "ollama":
            answer = ollama(png(scene))
            row["raw_answer"] = answer
            detail = repr(answer)
        else:
            scores = score(scene, RED)
            row.update(scores=scores, margin=margin(*scores))
            detail = f"margin={row['margin']:+.4f}"
        print(f"{name:9} expected={row['expected']:3} {detail}", flush=True)
        rows[name] = row
    report = dict(backend=backend, prompt=PROMPT, cases=rows)
    if backend == "ollama":
        report["model"] = MODEL
    else:
        def drop(name):
            return rows["original"]["margin"] - rows[name]["margin"]
        report["color_drop"] = {name: drop(name) for name in ("target", "control", "swap")}
        report["adjusted"] = drop("target") - drop("control")
        print(f"Target drop minus control drop: {report['adjusted']:+.4f}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("toy", "ollama", "qwen"))
    args = parser.parse_args()
    report = run(args.backend)
    path = Path(f"probe_{args.backend}.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {path}")
