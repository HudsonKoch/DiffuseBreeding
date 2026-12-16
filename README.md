# DiffuseBreeding

**Genomic breeding simulation and multi-criteria optimization for ideotype design and genetic improvement.**

DiffuseBreeding is a software framework for simulating ideotypes using genomic and phenotypic data for target traits. It also provides multi-criteria optimization tools to support breeding selection and genetic improvement guided by an ideotype.

This software is currently intended for use with GBS data, although later versions may be better optimized for larger datasets. The required inputs are GBS data in the format displayed below and corresponding phenotypic data. The current version of this model can only optimize for a single phenotype at a time. However, future versions will include a cost function that allows for the simultaneous optimization of multiple traits.

## Features

- **Ideotype Simulation:** Using the combined models, you will be able to generate an ideotype through diffusion.
- **Breeding Selection:** The package also allows you to guide selection decisions to consistently and reproducibly generate the predicted ideotype.

## Why Use This?

This software shifts the breeding paradigm from selecting individuals based on a trait of interest to generating an ideal genotype and then selecting individuals based on how efficiently they can reach that target genotype.

## Installation

Clone the repository from GitHub:

```bash
git clone https://github.com/HudsonKoch/DiffuseBreeding.git
cd DiffuseBreeding
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Import DiffuseBreeding into your Python environment:

```python
import DiffuseBreeding as db
```

## Data Needed 

The package requires you have some sort of sequencing data in its BASE PAIR combination an example is displayed below, phenotypes for each individual are also needed:



## Preparing Data

Convert a list of genotypes into dataloaders that can be passed into the model:

```python
prepared = db.encoder_and_tensor(data)
SEQ_LENGTH = data.shape[1]

```

## Load the Diffusion Model

Load a diffusion model using the length of your genomic data. The model also allows you to customize its architecture:

```python
DNA_Diffusion = db.DNATransformer(timesteps=200,d_model=256,n_heads=8,n_layers=6,max_length=SEQ_LENGTH)
```

## Training the Diffusion Model

Train a diffusion model to learn to generate realistic genotypes using your chosen GBS data:

```python
history = db.train_diffusion(DNA_Diffusion, prepared, epochs=10)
```

## Training the Prediction Head

Train an attention model to predict your trait. Later iterations will include multiple models, allowing for additional modes of prediction:

```python
predictor, info = db.train_prediction_head(prepared, phenotypes)
```

## Generate Ideotypes

Generate ideotypes along with their predicted phenotypes.

`target_trait` specifies the desired value for the target trait. If you set it to `None`, the model will maximize the trait.

`guidance_scale` determines how strongly the prediction head influences the generation process, with values ranging from 0 to 1. Higher values give the prediction head more influence over the generated trait, but may come at the cost of generating less realistic genotypes.

```python
results = db.generate_ideotype(DNA_Diffusion, predictor, num_candidates=500,guidance_scale=0.5, target_trait=None)
```
## Visualize the Results

Visualize the results and view the genotypes and there expected phenotypes which are the breeding targets 

```python
summary, fig = db.plot_ideotye_results(results, population_phenotype = phenotype)
```


## Documentation

Additional documentation and examples will be provided here.

## License

This project is licensed under the MIT License.
