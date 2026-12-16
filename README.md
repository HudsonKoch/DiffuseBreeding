# DiffuseBreeding

**Genomic breeding simulation and multi-criteria optimization for ideotype design and genetic improvement.**

DiffuseBreeding is a Python framework for simulating ideotypes from genomic and phenotypic data. It combines a discrete diffusion model with a phenotype predictor to generate candidate genotypes for a target trait.

The current implementation is intended for genotype-by-sequencing (GBS) data and supports one phenotype at a time. The genotype input is a table with one individual per row and one SNP per column; phenotype values must be in the same individual order.

## Features

- **Ideotype prediction:** Generate candidate genotypes guided by a trained phenotype predictor.
- **Breeding selection:** Rank generated candidates by predicted phenotype to support selection decisions.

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

## Documentation

| Page | Description |
| --- | --- |
| [Diffuse Prediction](vignettes/Diffuse-Prediction.md) | Prepare data, train the diffusion model and predictor, generate ideotypes, and visualize results. |
| [Selection and Breeding](vignettes/Selection-and-Breeding.md) | Use generated candidates to inform breeding selection and consider practical limitations. |
| [Theory Behind This Page](vignettes/Theory-Behind-this-Page.md) | Learn how discrete diffusion and predictor-guided generation work. |

## Example Notebook 

This contains the example notebook with some proof of concept:

[![Open In Colab](https://google.com)](https://colab.research.google.com/drive/1z7YJCGWU1R3AnrM6Osayu1yh5DDAF4Yk#scrollTo=sUImu0mw7xXg)


## Contributing

Contributions are welcome. Open an issue to report a problem or suggest an improvement, or submit a pull request with your changes.

## License

This project is licensed under the MIT License. See the [MIT License](https://opensource.org/licenses/MIT) for details.
