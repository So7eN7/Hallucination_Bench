# First audit · controlled color claims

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

    python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
    python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
    python -m pip install transformers==4.53.3 accelerate pillow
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
