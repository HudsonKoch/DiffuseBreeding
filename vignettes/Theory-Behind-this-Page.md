# Theory Behind This Page

DiffuseBreeding combines a discrete diffusion denoiser with a learned phenotype predictor. The denoiser learns patterns in observed genotype sequences; the predictor scores genotypes for one phenotype; and predictor gradients guide candidate generation toward a desired score.

## Genotype Representation

Each SNP call is represented by one of ten diploid base-pair tokens (`AG`, `AT`, `AC`, `AA`, `CC`, `GG`, `TT`, `TC`, `TG`, `CG`). A sequence is one individual's ordered genotype calls across SNP positions. An additional mask token is used while training and generating.

## Discrete Diffusion Training

For each training sequence, the model samples a timestep and selects SNP positions for corruption. The selection rate grows with the timestep. Selected positions are replaced using a BERT-style mixture: 80% become the mask token, 10% become a random genotype token, and 10% remain unchanged. The model receives the corrupted sequence and timestep, then predicts the original genotype token at selected positions. Cross-entropy loss trains the denoiser.

The model is a Transformer encoder conditioned on timestep embeddings. Its output at each SNP position is a probability distribution over the ten genotype tokens.

## Phenotype Prediction

An attention-based neural network maps genotype tokens to a standardized phenotype prediction. During training, the phenotype is standardized using the training split's mean and standard deviation; the predictor retains those statistics so predictions can be returned in the original phenotype units.

## Predictor-Guided Generation

Generation starts with every SNP position masked. At each reverse timestep, the diffusion model predicts genotype-token probabilities. The predictor evaluates a differentiable, soft genotype representation formed from those probabilities and its token embeddings. The gradient of the prediction objective with respect to the denoiser's logits adjusts the sampling distribution:

- With no target phenotype, the objective increases the predictor's output.
- With a numeric target, the objective favors predictions close to that target.

The adjusted distributions are sampled, and a growing portion of masked SNP positions is revealed at each step. After all steps, the predictor scores the generated token sequences and the candidates are ranked.

## Limitations

Guidance optimizes the learned predictor, not a directly observed biological outcome. Prediction errors, population bias, and generated sequences outside the training distribution can all affect results. The current implementation predicts one phenotype and does not model explicit multi-trait trade-offs, marker LD with candidate genes, inheritance, ect. Candidate results should therefore be treated as computational proposals and independently validated.

For usage and workflow guidance, see [Diffuse Prediction](Diffuse-Prediction.md) and [Selection and Breeding](Selection-and-Breeding.md).
