# What is inside a Text-to-LoRA adapter?

[Text-to-LoRA](https://github.com/SakanaAI/text-to-lora) (Charakorn, Cetin, Tang and Lange, ICML 2025) is a
network that reads a sentence describing a task and writes a LoRA adapter for a language model. No
training on the task is needed. This was my introductory project when I started my PhD: take the released
checkpoints and find out what the generator learned. There is no new method here, only measurements.

The checkpoint is the released generator for Gemma-2-2B-it. The tasks are 69 text tasks from the
Lots-of-LoRAs collection, scored with ROUGE. The generator saw 58 of them in training and 11 are new to it.

## Does the description matter?

If the generator uses the description, an adapter made from the right description should beat one made from
the wrong one. It should also beat a single average adapter used for every task.

![Gain over the base model by what the adapter was made from](figures/gains.png)

On the tasks seen in training both hold. Rewording the description changes little, so the generator reacts
to the task and not to the exact wording. More than half of the gain is still there with one average
adapter that ignores the description.

On the 11 unseen tasks I found no gain from any version, including the right description.

<!-- begin:gains -->
| adapter made from | 58 tasks seen in training | 11 unseen tasks |
|---|---|---|
| the right description | +23.9 (+19.0 to +28.7) | -0.9 (-8.5 to +6.5) |
| another description of the task | +23.6 (+18.7 to +28.4) | -1.6 (-8.0 to +4.4) |
| one average adapter for all tasks | +14.7 (+10.8 to +18.8) | +0.7 (-7.0 to +7.8) |
| an empty description | +13.9 (+10.3 to +17.8) | +0.6 (-5.5 to +7.3) |
| random characters | +10.9 (+7.2 to +14.9) | -0.5 (-8.0 to +6.8) |
| a description of another task | +7.9 (+3.7 to +12.4) | -1.9 (-11.4 to +6.3) |
<!-- end:gains -->

Mean ROUGE points over the base model, with 95% bootstrap intervals over tasks.

The unseen tasks do have room for improvement. For six of them I trained a LoRA directly:

<!-- begin:direct -->
| on the six unseen tasks with a trained adapter | points gained over the base model |
|---|---|
| adapter generated from the description | -0.3 |
| adapter trained directly on the task | +25.6 |
<!-- end:direct -->

## What does an adapter look like?

Adapters for the same task are close to each other and adapters for different tasks are not, so the
description does shape the weights. At the same time all adapters share a large common part.

<!-- begin:facts -->
| quantity | value |
|---|---|
| share of the variance between adapters that lies between tasks (intraclass correlation) | 0.82 |
| the same with task labels shuffled | 0.000 ± 0.010 |
| typical distance of an adapter from the average adapter, relative to the average's size | 0.67 |
| size of the weight change relative to the weight itself, median | 0.38 |
| cosine between the average adapter and the output for the average input of the decoder's last layer, median | 0.996 |
<!-- end:facts -->

The common part is not spread evenly. Adapters differ most in the early layers. In the last layers
they make mostly the same change.

![Distance from the average adapter by layer](figures/layers.png)

The last row of the table gives a simple description of the common part. Feeding the decoder's last layer
its average input gives almost exactly the average adapter.

## Does it find the same solution as training does?

For six tasks I trained two LoRAs that differ only in the random seed, and compared them with the
generated one. The overlap measures how far two adapters write into the same directions. Chance is the
overlap of two random subspaces of the same size.

<!-- begin:overlap -->
| pair of adapters for the same task | overlap, as a multiple of chance |
|---|---|
| two trained adapters, different seeds | 41.0 |
| generated and trained, first seed | 1.8 |
| generated and trained, second seed | 1.8 |
<!-- end:overlap -->

Two separate training runs share far more directions than chance. The generated adapter shares almost none
with either of them. Three of the six tasks were in the generator's training list and three were not, and
both groups look the same.

## What these results do not say

- They do not contradict the paper. It reports ten benchmarks that I did not rerun, and I did not first
  reproduce its published scores. Absolute numbers here should not be compared with its tables.
- With 11 unseen tasks the interval is wide. A real gain of a few points would fit these data.
- Generation was cut at 128 new tokens, against 512 upstream. All versions were treated the same way.
- "Seen" means that the task is in the checkpoint's own training list.
- This is one checkpoint of one model size. The comparison with trained adapters covers six tasks.

## Repository

| path | contents |
|---|---|
| `src/t2l_analysis/` | generating adapters, comparing them, and scoring them |
| `experiments/` | one script per experiment, with the design in its docstring |
| `results/` | the tables behind this page |
| `scripts/readme_assets.py` | builds the figures and tables above from `results/` |
| `tests/` | the tests |

`exp00_*` holds the description experiments, `level1_single_adapter.py` looks at single adapters,
`oracle_vs_oracle.py` compares trained adapters, and `exp06_head_decomposition.py` finds the common part.

An adapter is a product of two matrices, and the same product can be written in many ways. The class in
`deltaw.py` therefore only offers quantities that do not depend on the factorisation, and computes them
without ever building the full matrix.

## Running it

Rebuilding this page needs only the saved tables:

```bash
pip install -e .
python scripts/readme_assets.py
```

Running the experiments needs the upstream repository, its checkpoints, access to Gemma, and a GPU for
the scoring:

```bash
git clone https://github.com/SakanaAI/text-to-lora
bash scripts/bootstrap.sh
python experiments/exp00_level0_parametric.py --help
```

No model weights are included, and neither are the adapters.

## Credits

The method, the checkpoints and the task descriptions come from the Text-to-LoRA authors (Apache-2.0).
The tasks come from Lots-of-LoRAs and Super-NaturalInstructions. I used AI assistants (Claude) for much
of the code and for editing the text. Errors are mine.

Michal Bělohlávek, 2026. MIT licence for the code in this repository.
