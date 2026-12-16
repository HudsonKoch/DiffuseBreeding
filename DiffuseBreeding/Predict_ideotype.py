"""Trait-guided generation of an ideotype from the trained diffusion model + predictor."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .DNADiffusion import MASK_TOKEN_ID, bp_combos, get_device


@dataclass
class IdeotypeResult:
    tokens: torch.Tensor            # (n_candidates, SEQ_LENGTH) token IDs, on CPU
    genotypes: pd.DataFrame         # all candidates as genotype strings
    predicted: np.ndarray           # predicted phenotype, original scale
    best_index: int
    best_predicted: float
    best_individual: pd.Series      # the ideotype (genotype strings)
    top_candidates: pd.DataFrame    # top_k ranked by predictor


def generate_ideotype(diffusion_model, predictor, num_candidates=500,
                      generation_batch_size=25, guidance_scale=1.0, target_trait=None,
                      top_k=10, seed=None, device=None, verbose=True):
    """Start from fully masked genotypes, fill them with the diffusion model while
    steering with the predictor's gradient, and return the best candidate.

    target_trait: None = maximize predictor output; number = aim for that value
                  (original phenotype units).
    """
    device = get_device(device) if device is not None else next(diffusion_model.parameters()).device
    seq_length = predictor.max_length
    timesteps = diffusion_model.timesteps
    n_real = diffusion_model.vocab_size - 1

    if diffusion_model.max_length < seq_length:
        raise ValueError("diffusion_model.max_length is shorter than the predictor's sequence length")
    if predictor.embedding.num_embeddings != n_real:
        raise ValueError(f"predictor vocab ({predictor.embedding.num_embeddings}) must equal the "
                         f"diffusion model's genotype vocab ({n_real})")
    if seed is not None:
        torch.manual_seed(seed)

    diffusion_model.to(device).eval()
    predictor.to(device).eval()
    saved_flags = [p.requires_grad for p in predictor.parameters()]
    for p in predictor.parameters():
        p.requires_grad_(False)

    y_mean, y_std = predictor.y_mean.to(device), predictor.y_std.to(device).clamp(min=1e-6)

    if verbose:
        print(f"Generating {num_candidates} candidates across full sequence length "
              f"{seq_length}; selecting the maximum predicted phenotype.")

    try:
        batches = []
        for start in range(0, num_candidates, generation_batch_size):
            batch_n = min(generation_batch_size, num_candidates - start)
            x = torch.full((batch_n, seq_length), MASK_TOKEN_ID, dtype=torch.long, device=device)

            for step in reversed(range(1, timesteps + 1)):
                t = torch.full((batch_n,), step, dtype=torch.long, device=device)

                # Denoiser logits (no graph needed: guidance is taken w.r.t. the logits only)
                with torch.no_grad():
                    logits = diffusion_model(x, t)

                # Gradient-based guidance through predictor probabilities back to logits.
                with torch.enable_grad():
                    logits_g = logits.detach().requires_grad_(True)
                    probs = torch.softmax(logits_g, dim=-1)
                    pred_std = predictor.forward_soft(probs)
                    if target_trait is None:
                        objective = pred_std.sum()
                    else:
                        target_std = (float(target_trait) - y_mean) / y_std
                        objective = -((pred_std - target_std) ** 2).sum()
                    grad_logits = torch.autograd.grad(objective, logits_g)[0]

                # Per-individual normalize guidance magnitude
                grad_scale = grad_logits.abs().mean(dim=(1, 2), keepdim=True).clamp(min=1e-8)
                guided_logits = logits + guidance_scale * (grad_logits / grad_scale)
                guided_probs = torch.softmax(guided_logits, dim=-1)

                sampled = torch.multinomial(guided_probs.reshape(-1, n_real), 1
                                            ).reshape(batch_n, seq_length)

                masked = x == MASK_TOKEN_ID
                # Reveal a fraction of the remaining sites; ensure progress for each row.
                fill_now = masked & (torch.rand((batch_n, seq_length), device=device) < 1.0 / step)
                needs_fill = masked.any(dim=1) & ~fill_now.any(dim=1)
                if needs_fill.any():
                    scores = torch.rand((batch_n, seq_length), device=device)
                    scores = scores.masked_fill(~masked, -1.0)
                    pos = scores.argmax(dim=1)
                    rows = torch.where(needs_fill)[0]
                    fill_now[rows, pos[rows]] = True

                x[fill_now] = sampled[fill_now]

            # Resolve any rare leftover mask tokens with final denoiser probabilities.
            remaining = x == MASK_TOKEN_ID
            if remaining.any():
                with torch.no_grad():
                    final_t = torch.ones(batch_n, dtype=torch.long, device=device)
                    final_tokens = torch.softmax(diffusion_model(x, final_t), dim=-1).argmax(-1)
                x[remaining] = final_tokens[remaining]

            batches.append(x.detach().cpu())
    finally:
        for p, flag in zip(predictor.parameters(), saved_flags):
            p.requires_grad_(flag)

    tokens = torch.cat(batches, dim=0)
    predicted = predictor.predict(tokens)                      # original phenotype scale

    best_idx = int(np.argmax(predicted))
    genotypes = pd.DataFrame([[bp_combos[int(tok)] for tok in row] for row in tokens.numpy()])
    top_idx = np.argsort(predicted)[::-1][:min(top_k, len(predicted))]
    top = genotypes.iloc[top_idx].copy()
    top.insert(0, "predicted_phenotype", predicted[top_idx])
    top.insert(0, "candidate_index", top_idx)

    if verbose:
        print("\n=== PREDICTOR-MAXIMIZATION RESULTS ===")
        print(f"Candidates generated: {num_candidates}")
        print(f"Mean predicted phenotype: {predicted.mean():.3f}")
        print(f"SD of predicted phenotype: {predicted.std():.3f}")
        print(f"Best predicted phenotype: {predicted[best_idx]:.3f}")
        print(f"Best candidate index: {best_idx}")

    return IdeotypeResult(tokens=tokens, genotypes=genotypes, predicted=predicted,
                          best_index=best_idx, best_predicted=float(predicted[best_idx]),
                          best_individual=genotypes.iloc[best_idx].copy(), top_candidates=top)
