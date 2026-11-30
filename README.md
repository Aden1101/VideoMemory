# Fast-weight memory for long video generation

A test-time-training memory for streaming video diffusion, built on [Anchor-Forcing](https://github.com/vivoCameraResearch/Anchor-Forcing) and LongLive (Wan2.1-T2V-1.3B, causal generation, DMD distillation). The goal is to keep the identity of a subject over minutes of video, after it has left the attention window.

## Method

The model generates 3 latent frames at a time and only attends to 3 sink frames and a rolling window of 9. When a chunk leaves the window, it is written into a fast-weight memory, so the memory only stores what attention can no longer see.

![Which chunks are written to the memory](assets/arch_context.png)

**Intuition.** The memory reduces to linear attention. Take a linear memory $f_W(k) = Wk$, starting from $W = 0$. One write step on $\sum_i \langle W k_i, v_i\rangle$ adds its gradient:

$$W = \sum_i v_i\, k_i^\top$$

Reading it with a query then gives

$$W q = \sum_i \langle q, k_i\rangle\, v_i$$

which is attention without the softmax, over every token ever written. So the past fits in a matrix of fixed size, and writing to it is a gradient step, that is, training a small model at test time. The memory used here replaces the matrix by a small MLP.

The memory is a SwiGLU MLP whose weights are rewritten during generation, as in LaCT. It sits in a few blocks and is read by the current chunk:

$$o = f_W(q) = \big(\mathrm{SiLU}(q W_0) \odot q W_2\big)\, W_1$$

Each write is one gradient-ascent step on the evicted keys and values, orthogonalized with Muon, with each column kept at its initial norm:

$$W \leftarrow \Pi\Big(W + \mathrm{Muon}\Big(\nabla_W \sum_i \big\langle f_W(k_i), v_i \big\rangle\Big)\Big)$$

The read goes back into the residual stream through a bounded gate. Training backpropagates through the memory state across chunks, with DMD distillation from a frozen teacher and a LoRA on the backbone.

**Multi-GPU training.** DMD needs three copies of the model (generator, teacher and critic), and backpropagating through the memory keeps several chunks in the graph. Training uses FSDP to split the models across GPUs and gradient checkpointing to save memory.

## Findings

**Evaluation.** Each checkpoint is run twice on the same prompts and seed, with the memory on and with it zeroed, and scored on identity (DINOv2, first against last frame) and motion. The usual metric, VBench subject consistency, is not enough on its own: a static video gets its maximum score, so a model that stops moving looks consistent.

$$\mathrm{SC} = \frac{1}{T-1} \sum_{t=2}^{T} \frac{1}{2}\Big(\langle d_1, d_t\rangle + \langle d_{t-1}, d_t\rangle\Big)$$

**Write rule.** The learned dot-product write does not yet improve identity. It has no error term, since it ignores $\|f_W(k)\|^2$ in

$$\|f_W(k) - v\|^2 = \|f_W(k)\|^2 - 2\big\langle f_W(k), v\big\rangle + \|v\|^2$$

The delta rule, linear attention with an error correction, fixes this. It is implemented as `state_type="linear_delta"`, and in an offline test its state already tells different subjects apart.

$$W \leftarrow W + \beta\,(v - Wk)\,k^\top$$

**Related work.** [World-T3](https://arxiv.org/abs/2610.17434) (Meta, 2026) uses the same kind of memory for a video world model, with a least-squares write, camera poses as keys and videos built to revisit places. A memory addressed by content, which identity needs in text-to-video, is still open.

## Usage

```
pip install -r requirements.txt
python scripts/download_weights.py

# inference
python scripts/encode_prompts.py --file ckpt/prompts/bench/vbench_all_dimension_extended.txt --limit 1
AF_LAZY_TEXT_ENCODER=1 PYTHONPATH=. python inference/inference.py --config_path configs/inference.yaml

# training (config, number of GPUs)
bash train.sh configs/runs/run3_write_evicted_stable.yaml

# tests
python -m pytest tests
```

## Files

| File | Content |
|---|---|
| `wan/modules/video_memory.py` | memory cell: read, write, Muon, gate, delta rule |
| `wan/modules/memory_inject.py` | memory branch in a transformer block |
| `trainer/memory_training.py` | training through the memory writes |
| `pipeline/memory_rollout.py` | rollout with the memory |
| `pipeline/switch/` | recall test with a prompt that switches subject and back |
| `scripts/eval_metrics.py` | identity and motion evaluation |
| `configs/runs/`, `results/` | training configs and measurements |

## Credits

Backbone, DMD distillation and streaming pipeline from [Anchor-Forcing](https://github.com/vivoCameraResearch/Anchor-Forcing), itself built on LongLive (original README in `UPSTREAM_README.md`). License CC BY-NC-SA 4.0.
