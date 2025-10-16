# Code for variance-reduced ratio of means estimators using control variates
This repository contains the Python code used for the simulations in the paper:

> [**Control variates for variance-reduced ratio of means estimators**](https://arxiv.org/abs/2510.13504)
> [Louison Bocquet--Nouaille, Jérôme Morio, Benjamin Bobbia - 2025](https://arxiv.org/abs/2510.13504)


## Requirements

Install dependencies with:
```bash
pip install -r requirements.txt
```


## Repository structure

The *src/create_variables.py* file provides the function to create four-dimensional Gaussian variables.

The *src/estimators.py* file provides the functions to compute the CV/MC and CV/CV estimators, with different choices of parameters including the optimal ones presented in the article.

The *src/experiment.py* file provides the code to run experiments presented in the article and reproduce figures.

The *src/optimize_covariance.py* file provides functions to find the covariance values yielding minimal or maximal variance reduction, with Gaussian variables.

The *src/plot.py* files provides the function to create boxplots, with the associated RVR values.

The *src/variance_reduction.py* file provides the function to compute the possible variance reduction based on analytical formulas described in the appendices of the article.


## License

This code is released under the MIT license (see file LICENSE).
