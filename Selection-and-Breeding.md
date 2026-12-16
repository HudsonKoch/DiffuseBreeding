# Selection and Breeding

DiffuseBreeding generates and ranks candidate genotypes for a single phenotype. This page outlines how those predictions can fit into a breeding workflow and what should be checked before using them to guide selection.

## A Prediction-Guided Workflow

1. Prepare genotype data and aligned phenotype measurements as described in [Diffuse Prediction](Diffuse-Prediction.md).
2. Train the diffusion model on the available genotypes and train the predictor on genotypes paired with the target phenotype.
3. Generate a sufficiently large pool of candidate genotypes. Use `target_trait=None` to seek high predicted values, or set a numeric target to seek candidates near a desired phenotype.
4. Review the ranked candidates in `results.top_candidates` and use the full `results.genotypes` and `results.predicted` outputs for further analysis.
5. Validate promising candidates with independent data, domain expertise, and—where possible—experimental evaluation before making breeding decisions.

For example:

```python
results = db.generate_ideotype(
    diffusion,
    predictor,
    num_candidates=500,
    guidance_scale=0.5,
    target_trait=None,
)

shortlist = results.top_candidates
```

`top_candidates` contains candidate indices, predicted phenotypes, and genotype calls, ranked from highest to lowest predicted phenotype.

## Interpretation and Cautions

- The ranking reflects the trained predictor, not experimentally confirmed performance.
- A predictor may be inaccurate for genotypes unlike those in its training data. Treat novel or high-scoring genotypes as hypotheses to validate.
- Stronger guidance may improve the desired predicted value while producing less realistic genotypes. Compare settings and inspect candidates rather than relying on a single setting.
- The package currently handles one phenotype at a time; it does not implement simultaneous multi-trait selection or a breeding-cost objective.
- The software generates genotype sequences but does not model crossing plans, inheritance across generations, linkage constraints, or operational breeding logistics.

The prediction and selection methodology is described in [Theory Behind This Page](Theory-Behind-this-Page.md).
