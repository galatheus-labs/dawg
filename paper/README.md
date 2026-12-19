# DAWG — Can we generate transformer layers instead of storing them?

Open the [interactive tutorial](tutorial.html) in a browser. The diagrams and calculations work offline. Keep the [paper](main.pdf) alongside it for links to the experiments.

[Try DAWG Sketchbook](https://galatheus-labs.github.io/dawg/paper/demo/) or select **Try it!** at the top of the [online tutorial](https://galatheus-labs.github.io/dawg/paper/tutorial.html). Try “Draw a horse” or “A yellow sun above a teal sailboat.” DAWG chooses Logo procedures, colors, sizes and repeat counts. Your browser arranges the subjects and runs the turtle program locally. You can also try [point-by-point drawing](https://galatheus-labs.github.io/dawg/paper/demo/freehand.html) or [canvas chat](https://galatheus-labs.github.io/dawg/paper/demo/chat.html).

Phones start with [Tiny DAWG](https://huggingface.co/galatheuslabs/dawg-logo-244k), a two-layer classifier with 488 KB of weights. It runs on the CPU and works best with short requests that name an object. Desktops start with [DAWG 1.3B](https://huggingface.co/galatheuslabs/dawg-1.3b-d8), which handles more conversational phrasing. Both use the same Logo library. Select either model on any device or choose **Library** for instant drawing without a model. Only the selected model loads when you press **Draw**.

DAWG 1.3B uses a 146.11 MB base plus an 8.39 MB drawing adapter. It runs on WebGPU or one layer at a time on the CPU. The [text completion demo](https://galatheus-labs.github.io/dawg/paper/demo/complete.html) shares the same base. The browser saves verified model files locally when space allows. Clearing site data or storage eviction can trigger a new download.

To run the demo from this checkout, serve the repository over localhost with `python3 -m http.server 8000 --bind 127.0.0.1` and open [the tutorial](http://127.0.0.1:8000/paper/tutorial.html).

## Follow one code through the model

Start with [two networks and one task](tutorial.html#hypernetwork). Move a light to change a robot’s decision, then train its hypernetwork for one step to see how the robot gets new weights.

1. [Generate one tile](tutorial.html#generate). Choose a weight and trace its dot product. Place several tiles in a row and see which positions share a decoder.
2. [Build a transformer layer](tutorial.html#block). Follow a code through the attention output matrix. Expand the block diagram to see where the other eleven tensors enter the computation.
3. [Generate the next layer](tutorial.html#stack). Follow a code through 24 layers. Compare storage and prediction against independent layers and one repeated block.
4. [Add a correction](tutorial.html#corrections). Compare tied weights, fixed codes with adapters and evolving codes with adapters. [Inspect adjacent layers](tutorial.html#weight-similarity) to see how weight similarity varies by projection.
5. [Shorten the code](tutorial.html#short-codes). Test a local MLP, [compare training budgets](tutorial.html#training-budget) and see what happens when two different changes restore full matrix rank.
6. [Choose an embedding representation](tutorial.html#embeddings). Compare a stored table, two factors and generated tiles. The model uses one token table for both input and output.
7. [Compare whole models](tutorial.html#whole-model). Change the two tables independently. See how much space token factorization saves and how generating positions affects the loss. Compare [prediction quality across training settings](tutorial.html#prediction-quality), then [try a memory budget](tutorial.html#weight-memory).

## Inspect the evidence

[Generator only](tutorial.html#architecture-generator-only) · [Main](tutorial.html#architecture-main) · [Compact](tutorial.html#architecture-compact) · [Tied](tutorial.html#architecture-tied) · [Dense](tutorial.html#architecture-dense)

The architecture pages show the forward pass, tensor shapes and stored parameters. The diagrams can be enlarged or saved as SVGs.

[Decoder tradeoffs](tutorial.html#tradeoffs) · [Tile attention](tutorial.html#tile-attention) · [Depth controls](tutorial.html#transition) · [Paired seeds](tutorial.html#seeds) · [Parameter allocation](tutorial.html#allocate) · [Quantization](tutorial.html#storage) · [Memory probes](tutorial.html#gpu)

## Paper and supporting files

[LaTeX source](main.tex) · [Paper (PDF)](main.pdf) · [Reproduction instructions](analysis/README.md)
