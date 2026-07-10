# Code for variance-reduced ratio of means estimators using control variates
This repository contains the Python code used for the simulations in the paper:

> **Control variates for variance-reduced ratio of means estimators**  

> Louison Bocquet--Nouaille, Jérôme Morio, Benjamin Bobbia 

> [https://arxiv.org/abs/2510.13504](https://arxiv.org/abs/2510.13504)



## Setup Virtual Environment (Optional)
It is recommended to use a virtual environment to isolate project dependencies.

> **Note:** These commands are suited for Windows.

To create a virtual environment named "env":
```bash
python -m venv env
```

To activate the virtual environment:
```bash
.\env\Scripts\activate
```

To deactivate the virtual environment:
```bash
deactivate
```



## Requirements

> **Note:** This project was developed and tested using **Python 3.12.7**.

Install dependencies with:
```bash
pip install -r requirements.txt
```



## Run code

Execute these commands from the main project folder:

* **Run simulation experiments:**
    ```bash
    python -m src.experiment
    ```

* **Run the application on aircraft design data:**
    ```bash
    python -m src.applications.aircraft
    ```

* **Run the application on electromagnetic data:**
    ```bash
    python -m src.applications.electromagnetic
    ```

The results will be saved in the `results` directory as `.png` (for quick preview) and `.eps` (as vector format).



## Repository structure

The *src/create_variables.py* file provides the function to create four-dimensional Gaussian variables.

The *src/estimators.py* file provides the functions to compute the CV/MC and CV/CV estimators, with different choices of parameters including the optimal ones presented in the article.

The *src/ellipse_condition.py* file provides the function to plot the ellipse condition presented in Theorem 1 of the article.

The *src/experiment.py* file provides the code to run experiments presented in the article and reproduce figures.

The *src/optimize_covariance.py* file provides functions to find the covariance values yielding minimal or maximal variance reduction, with Gaussian variables.

The *src/plot.py* files provides the function to create boxplots, with the associated RVR values.

The *src/applications/data* folder stores the aircraft design and electromagnetic dataset used as application in the article.

The *src/applications/electromagnetic.py* file provides the code to reproduce all figures for strut mass fraction on the aircraft design dataset, and for conditional value-at-risk (CVaR) estimation on the electromagnetic dataset.


## License

This code is released under the MIT license (see file LICENSE).
