# This script computes ratio estimators on a multi-fidelity aicraft design dataset.
# The dataset was kindly provided by Eric Nguyen Van (ONERA/DTIS), whose contribution we gratefully acknowledge.

import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from src.estimators import MC_MC_estimator, CV_CV_estimator
from src.plot import plot
from src.ellipse_condition import ellipse_condition
import os
plt.set_loglevel("ERROR")


def create_variable_strut_tot(n):  
    """
    Create variables A, B, C and D from dataset.
    A : High-fidelity strut mass
    B : Low-fidelity strut mass
    C : High-fidelity total mass (strut+wing)
    D : Low-fidelity total mass (strut+wing)

    Parameters
    ----------
    n : integer
        Number of coupled samples to consider (at random to bootstrap).
    """
    A = dataset["strut mass HF"]
    C = dataset["total mass HF"]
    B = dataset["strut mass LF"]
    D = dataset["total mass LF"]
    indices = random.sample(range(dataset.shape[0]), n)
    return A[indices], C[indices], B[indices], np.mean(B), D[indices], np.mean(D)


# importing dataset
dataset = pd.read_csv("src/applications/data/aircraft_data.csv")

# compute reference value
reference_val = MC_MC_estimator(dataset["strut mass HF"], dataset["total mass HF"])

# covariance estimates on total dataset
A, C, B, mean_B, D, mean_D = create_variable_strut_tot(1252)
mean_A = np.mean(A)
mean_C = np.mean(C)
data = np.vstack((A, B, C, D))
cov_matrix = np.cov(data, bias=False)
std_devs = np.sqrt(np.diag(cov_matrix))
corr_matrix = cov_matrix / np.outer(std_devs, std_devs)
print("Covariance matrix:")
print(cov_matrix)
print("\nCorrelation matrix:")
print(corr_matrix)
print("\nMean vector")
print(mean_A, mean_B, mean_C, mean_D)

# estimations 
n = 200
est_monte_carlo = []
est_classical, alpha_classical, beta_classical = [], [], []
est_gordon, alpha_gordon, beta_gordon = [], [], []
est_opti, alpha_opti, beta_opti = [], [], []
for i in range(1000):
    random.seed(i)
    A, C, B, mean_B, D, mean_D = create_variable_strut_tot(n)
    # compute estimations and coefficients
    est_mc_mc = MC_MC_estimator(A, C)
    est_c, alpha_c, beta_c = CV_CV_estimator(A, C, B, mean_B, D, mean_D, coef="classical")
    est_g, alpha_g, beta_g = CV_CV_estimator(A, C, B, mean_B, D, mean_D, coef="Gordon et al.")
    est_o, alpha_o, beta_o = CV_CV_estimator(A, C, B, mean_B, D, mean_D, coef="optimal")
    # store results
    est_monte_carlo.append(est_mc_mc)
    est_classical.append(est_c); alpha_classical.append(alpha_c); beta_classical.append(beta_c)
    est_gordon.append(est_g); alpha_gordon.append(alpha_g); beta_gordon.append(beta_g)
    est_opti.append(est_o); alpha_opti.append(alpha_o); beta_opti.append(beta_o)

# to plot
plot(np.mean(dataset["strut mass HF"]), np.mean(dataset["total mass HF"]), est_monte_carlo, est_classical, est_gordon, est_opti, save_as=f"aircraft_n_{n}", approximate=True)

# Ellipse condition
ellipse_condition(np.mean(alpha_classical), np.mean(beta_classical), np.mean(alpha_gordon), np.mean(beta_gordon), np.mean(alpha_opti), np.mean(beta_opti),
                mean_A, mean_C, cov_matrix[1, 1], cov_matrix[3, 3], cov_matrix[0, 1], cov_matrix[0, 3], cov_matrix[1, 2], cov_matrix[1, 3], cov_matrix[2, 3],
                save_as=f"ellipse_aircraft_n_{n}", est=True)


# scatter plots
plt.figure(figsize=(10, 6), dpi=1200)
plt.subplot(2, 2, 1)
plt.scatter(dataset["total mass HF"], dataset["strut mass HF"], s=0.6)
plt.xlabel("Total mass HF (C)")
plt.ylabel("Strut mass HF (A)")
plt.subplot(2, 2, 2)
plt.scatter(dataset["total mass LF"], dataset["strut mass LF"], s=0.6)
plt.xlabel("Total mass LF (D)")
plt.ylabel("Strut mass LF (B)")
plt.subplot(2, 2, 3)
plt.scatter(dataset["strut mass LF"], dataset["strut mass HF"], s=0.6)
plt.xlabel("Strut mass LF (B)")
plt.ylabel("Strut mass HF (A)")
plt.subplot(2, 2, 4)
plt.scatter(dataset["total mass LF"], dataset["total mass HF"], s=0.6)
plt.xlabel("Total mass LF (D)")
plt.ylabel("Total mass HF (C)")
plt.tight_layout(pad=1.0)
os.makedirs("results", exist_ok=True) # create folder results if necessary
plt.savefig("results/data_aircraft.eps", bbox_inches='tight') # vector format
plt.savefig("results/data_aircraft.png", bbox_inches='tight') # for quick preview

print(f"Experiment completed successfully! Results have been saved to the 'results/' folder.")
