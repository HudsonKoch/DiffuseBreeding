# Diffuse Prediction

This guide covers preparing genotype data, training a discrete diffusion model and phenotype predictor, generating ideotype candidates, and reviewing the results.

## Data Needed

Provide a genotype table with one individual per row and one SNP per column. Each genotype entry must be one of the ten supported diploid base-pair combinations:

```text
AG, AT, AC, AA, CC, GG, TT, TC, TG, CG
```

Provide one phenotype value for each individual in the same row order as the genotype table. The current predictor supports one phenotype at a time.

## Prepare Genotype Data

Convert the genotype table to token tensors and obtain the sequence length:

```python
import DiffuseBreeding as db

prepared = db.encoder_and_tensor(genotypes)
sequence_length = prepared.seq_length
```

`prepared.token_tensor` contains the integer genotype tokens used to train both models. `prepared` can be passed directly to the training functions.

## Train the Diffusion Model

Create and train a Transformer denoiser. Set `max_length` to the number of SNPs in each individual:

```python
diffusion = db.DNATransformer(
    timesteps=200,
    d_model=256,
    n_heads=8,
    n_layers=6,
    max_length=sequence_length,
)
diffusion_history = db.train_diffusion(diffusion, prepared, epochs=10)
```

The model learns to reconstruct masked or corrupted genotype sites from the training population.

## Train the Phenotype Predictor

Train an attention-based predictor using the genotype data and aligned phenotype values:

```python
predictor, training_info = db.train_prediction_head(prepared, phenotypes)
```

The returned predictor stores the phenotype scaling statistics learned from the training split. `training_info` includes validation metrics and the training history.

## Generate Ideotypes

Generate candidate genotypes guided by the predictor:

```python
results = db.generate_ideotype(
    diffusion,
    predictor,
    num_candidates=500,
    guidance_scale=0.5,
    target_trait=None,
)
```

With `target_trait=None`, generation aims to maximize the predicted phenotype. Set `target_trait` to a numeric value to guide generation toward that value, in the original phenotype units. `guidance_scale` controls how strongly the predictor influences generation; stronger guidance may reduce genotype realism. Use `seed` for repeatable sampling.

`results` includes the generated genotype table, predicted phenotypes, the best candidate, and a ranked table of top candidates.

## Visualize the Results

Compare generated candidates with the observed population:

```python
summary, figure = db.plot_ideotype_results(
    results,
    population_phenotypes=phenotypes,
)
```

The function returns a summary table and a Matplotlib figure. It can also compare generated predictions with known true scores for simulated data by passing `true_generated`.

## Related Pages

- [Selection and Breeding](Selection-and-Breeding.md)
- [Theory Behind This Page](Theory-Behind-this-Page.md)
