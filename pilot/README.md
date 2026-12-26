# First audit · controlled color claims

## Start here for Qwen on Windows

Run inside pilot using PowerShell. Use Python 3.11 or 3.12. Start the
Ollama desktop app before running the local vision test.

    python -m unittest -v
    python probe.py toy
    nvidia-smi
    ollama --version
    ollama pull qwen2.5vl:3b
    python probe.py ollama
    ollama ps

The first two Python commands work offline. The Ollama probe sends four
generated PNGs and a fixed prompt to 127.0.0.1:11434 using Python's standard
library. Check PROCESSOR in ollama ps while the model is loaded. A refused
connection means you should check that the app is running on the default port.

The claim is “The top-left square is red.” Both bottom squares are blue.

| Case | Top left | Top right | Expected |
| --- | --- | --- | --- |
| original | red | blue | yes |
| target | blue | blue | no |
| control | red | red | yes |
| swap | blue | red | no |

Original and swap have the same colors in different positions. If Qwen
answers yes for both, it may respond to red anywhere. More examples would
be needed to establish that pattern. The control changes only the other
square, so the correct answer should stay the same.

Each run replaces probe_<backend>.json. Save a copy before repeating a run
you want to keep. Ollama returns free-text answers. We preserve them as
written because they do not supply the three forced scores of Eq. 3.

For numerical measurements, run the GPU setup below after unloading Ollama.
The Transformers model is a separate download. Its precision and chat template
may differ from Ollama's, so compare interventions within each backend.

For scored runs, the output contains mean token log scores in yes, no,
uncertain order and the Eq. 3 margin. Each color drop is original margin
minus edited margin. The adjusted contrast subtracts the control drop from
the target drop. This tests color changes with a known answer. The gray
replacement experiment below implements the repeated edits in Eq. 5.

## Repeated gray replacements

Run from the pilot directory in your activated Python 3.11 or 3.12 environment.

    python -m unittest -v
    python audit.py > toy.json

No packages needed. The toy backend is a deterministic check of the math.
Open toy.json and compare trials[0] and trials[1]. The upper-left square is red.
The first claim says red (label 0), the second says blue (label 1).
These are manually specified claims. We skip generation, extraction and Eq. 2
to isolate verifier behavior. No benchmark accuracy can be inferred.

## Read the experiment in order

1. Section 4, Eq. 3. Scores are mean token log probabilities in yes, no,
   uncertain order. The margin compares yes against the combined alternatives.
   For the toy reader, red gives log(4), blue gives log(1/9).
2. Section 5.2. Regions 0–3 run in reading order. Replace a square with gray
   at three intensities. Each row stores batches in remove, remove horizontal
   neighbor, keep only, all-gray order. D is the original margin minus mean
   removal margin. A subtracts the neighbor's D. The neighbor matches area
   only and can itself contain evidence. Inspect D alongside A.
3. Section 5.3. N equals D here. U compares keep-only against all-gray.
   For red, region 0 gives N and U near 3.5835. For blue, the toy reader
   switches from no to uncertain when red disappears. Both give the same
   margin. Compare raw scores for the original and gray replacements.
   Negating the margin for counter-evidence still gives zero change.
   Gray is a visible color, so a real model may reasonably reject both
   claims. These edits are sensitivity checks, not ideal evidence removal.

## Optional GPU test on Windows PowerShell

Use a CUDA-enabled PyTorch build compatible with your driver. Example for CUDA 12.6

    ollama stop qwen2.5vl:3b
    python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
    python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
    python -m pip install transformers==4.53.3 accelerate pillow
    python probe.py qwen

Inspect the four margins first (12 forward passes). Then run the full pilot.

    python audit.py --qwen > qwen.json

Proceed only if CUDA reports True. First run downloads several GB of weights.
The model uses BF16 and one image at a time. Two claims × 28 inputs × three
forced answers gives 168 forward passes. Expect two trials and four regions
per trial. Check original margins, then region 0 against the other regions.
Keep unexpected results. Record driver, package versions and model revision
before scaling up. GPU execution and memory fit remain unverified.

## This week's test

Start with the two claims. Next vary target position and color, add genuinely
occluded examples with independent labels, and measure runtime and peak VRAM.
Then try one generated caption with manually aligned token spans for Eq. 2.
Defer classification, region certification and calibration until there are
independent labeled splits.
