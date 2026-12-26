"""Controlled oracle-claim experiment, proposal sections 4–5.3."""
import argparse
import json
import math
from statistics import fmean


def margin(yes, no, uncertain):
    """Eq. 3, using mean token log probabilities for each answer."""
    peak = max(no, uncertain)
    return yes - peak - math.log1p(math.exp(min(no, uncertain) - peak))


def effects(original, removed, control, kept, baseline):
    """Eqs. 5–7. Preserve signs even for contradicted claims."""
    if not removed or len({len(v) for v in (removed, control, kept, baseline)}) != 1:
        raise ValueError("Expected equal, nonempty replacement batches")
    drop = original - fmean(removed)
    return dict(D=drop, A=drop - (original - fmean(control)),
                N=drop, U=fmean(kept) - fmean(baseline))


# Four equal quadrants. Each contains a colored square or a gray patch.
RED, BLUE = (220, 30, 30), (30, 30, 220)
SCENE = (RED, BLUE, BLUE, BLUE)


def toy(scene, color):
    """An intentionally perfect left-square reader for checking signs only."""
    left = scene[0]
    answer = 2 if left[0] == left[2] else int(left != color)
    return [math.log(.8 if i == answer else .1) for i in range(3)]


def audit(score, color):
    cache = {}

    def measure(scene):
        if scene not in cache:
            cache[scene] = score(scene, color)
        return margin(*cache[scene])

    original = measure(SCENE)
    rows = []
    for i in range(4):
        batches = [[], [], [], []]
        for gray in (100, 128, 156):
            blank = (gray,) * 3
            def mask(indices):
                return tuple(c if j in indices else blank for j, c in enumerate(SCENE))
            all_ids = set(range(4))
            # Horizontal neighbor is an equal-area control.
            for batch, ids in zip(batches, (all_ids-{i}, all_ids-{i ^ 1}, {i}, set())):
                batch.append(measure(mask(ids)))
        rows.append(dict(region=i, **effects(original, *batches), margins=batches))
    return dict(claim=claim(color), label=int(color != RED), original=original,
                scores=cache[SCENE], regions=rows, unique_images=len(cache), raw=[dict(scene=s, scores=v) for s,v in cache.items()])


def claim(color):
    return "The top-left square is " + ("red." if color == RED else "blue.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", action="store_true")
    args = parser.parse_args()
    score = toy
    if args.qwen:
        from qwen import load
        score = load()
    print(json.dumps(dict(backend="qwen" if args.qwen else "toy",
                          trials=[audit(score, c) for c in (RED, BLUE)]),
                     indent=2, allow_nan=False))
