
# DiffuseBreeding

**Genomic breeding simulation and multi-criteria optimization for ideotype design and genetic improvement.**

DiffuseBreeding is a software framework for simulating ideotypes using genomic and phenotypic data for target traits. It also provides multi-criteria optimization tools to support breeding selection and genetic improvement guided by ideotype. This software is meant for the use of GBS data although later verision may become better optimized for larger datasets. The inputs of this data will be GBS data in the formate displayed below and phenotypes. The current version of this model is only able to optimize for a single phenotype at a time, however later version will contain a cost function which allows for the optimization of several traits at once. 

## Features

- **Ideotype simulation** Using the combined models you will be able generate and ideotype via diffusion. 
- **Breeding Selection** Using the package you will also be able to guide selection decisions to consistently and reproducible be able to create the predicted ideotype.

## Why Use This 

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

## Preparing Data 

Convert from a list of genotypes into dataloaders which can be passed into the model:

```python
prepared = db.encoder_and_tensor(data)
SEQ_LENGTH = data.shape[1]

```

## Load in the Diffusion Model 

Load in a diffusion model using with the length of the genomic data and allows you to customize the model

```python
DNA_Diffusion = db.DNATransformer(timesteps=200,d_model=256,n_heads=8,n_layers=6,max_length=SEQ_LENGTH)
```


## Training the Diffusion Model 

Trains a diffusion model to learn to generate realistic looking genotypes of your choice of GBS data:

```python
history = db.train_diffusion(DNA_Diffusion, prepared, epochs=10)
```

## Training the Prediction Head 

Trains a attnetion model to predicted your trait. In later iterations there will be multiple models allowing you more modes of prediction: 

```python
predictor, info = db.train_prediction_head(prepared)
```

## Generate Ideotypes

Generates ideotypes and the predicted phenotype going along with them, 
Target_trait is the value you would like for the target trait if you pick None it maximizes the trait.
Guidance scale is how strong you would like the prediction head to govern the next prediction from 0 to 1 the higher the more the prediction head governs the trait but at the cost of more unrealistic genotypes:

```python
result = db.generate_ideotype(DNA_Diffusion, predictor, num_candidates=500,guidance_scale=0.5, target_trait=None)
```





## Documentation

Additional documentation and examples will be provided here.

## License

This project is licensed under the MIT License.
