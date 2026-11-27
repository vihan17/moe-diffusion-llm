# moe-diffusion-llm

Language modelling that drops two standard assumptions at once: dense feed-forward layers become a **Mixture-of-Experts** router, and left-to-right decoding becomes **iterative diffusion denoising**.

## The two ideas

**Sparse MoE.** Each token routes to a small subset of experts through a top-k gate. Capacity grows without a proportional FLOP increase. An auxiliary load-balancing loss keeps experts from collapsing into a handful of winners.

**Diffusion LM.** Instead of predicting the next token, the model learns to denoise a noised or masked sequence over T steps and generate whole blocks in parallel — trading sequential latency for iteration count.

## Roadmap

- [ ] Top-k router with auxiliary load-balancing loss
- [ ] Expert feed-forward blocks
- [ ] Discrete diffusion forward process (absorbing / uniform masking)
- [ ] Denoising objective with timestep-dependent loss weighting
- [ ] Sampler: ancestral and confidence-based remasking
- [ ] Baseline: dense autoregressive model at matched parameter count
- [ ] Ablations — experts vs. width, diffusion steps vs. sample quality

## Open questions

- Does sparse routing still help when the denoiser already sees the full sequence?
- How does expert collapse behave under a non-autoregressive objective?

## Stack

`Python` · `PyTorch`

## Status

Design and scaffolding. Implementation in progress.
