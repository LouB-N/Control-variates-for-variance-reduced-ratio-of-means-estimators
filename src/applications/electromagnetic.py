# This script computes conditional value-at-risk estimators on a multi-fidelity electromagnetic dataset.
# The dataset was kindly provided by Isabelle Junqua (ONERA/DEMR), whose contribution we gratefully acknowledge.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.estimators import MC_MC_estimator, CV_CV_estimator
from src.variance_reduction import variance_reduction_CV_CV
from matplotlib.ticker import FuncFormatter

def to_percent(y, _):
    return f"{100 * y:.0f}%"

def variance_MC_MC(mean_A, mean_C, var_A, var_C, cov_A_C, n):
    """
    Computes the variance of the MC/MC estimator of the ratio R=E[A]/E[C].

    Parameters
    ----------
    mean_A, mean_C : floats
        Expectations of variables A and C.
    var_A, var_C : floats
        Variances of variables A and C.
    cov_A_C : float
        Covariance.
    n : integer
        Number of observations in the samples A, B, C and D.
    """
    R = mean_A / mean_C
    return (var_A + (R**2)*var_C - 2*R*cov_A_C) / (n*(mean_C**2))

def create_variables_superquantile(sample_HF, sample_LF, sample_LF_nm, quantile_order):
    """
    Create variables A, B, C and D from dataset.
    A : High-fidelity strut mass
    B : Low-fidelity strut mass
    C : High-fidelity total mass (strut+wing)
    D : Low-fidelity total mass (strut+wing)

    Parameters
    ----------
    sample_HF : numpy array
        Array of n HF values.
    sample_LF : numpy array
        Array of n LF values.  
    sample_LF_nm : numpy array
        Array of n+m LF values.      
    quantile_order : float
        Order of quantile to compute.
    """
    threshold_HF = np.quantile(sample_HF, quantile_order)
    threshold_LF = np.quantile(sample_LF, quantile_order)
    A = np.where(sample_HF > threshold_HF, sample_HF, 0)
    C = np.where(sample_HF > threshold_HF, 1, 0)
    B = np.where(sample_LF > threshold_LF, sample_LF, 0)
    E_B = np.mean(np.where(sample_LF_nm > threshold_LF, sample_LF_nm, 0))
    D = np.where(sample_LF > threshold_LF, 1, 0)
    E_D = np.mean(np.where(sample_LF_nm > threshold_LF, 1, 0))
    return A, B, C, D, E_B, E_D


# importing dataset
dataset = pd.read_csv("src/applications/data/electromagnetic_data.csv")
n = 51 # coupled HF-LF samples
m = 5000 # additional LF samples
sample_HF_n, sample_LF_n, sample_LF_nm = dataset["HF"][:n].values, dataset["LF"][:n].values, dataset["LF"].values

# scatter plot
plt.figure(figsize=(7,4), dpi=1200)
plt.scatter(dataset["LF"][:n], dataset["HF"][:n])
plt.xlabel("data BF")
plt.ylabel("data HF")
plt.savefig("data_electromag.png", bbox_inches = 'tight')


# compute superquantiles
quantile_orders = np.arange(0.6, 1, 0.05)

rvr_classical, rvr_gordon, rvr_optimal = [], [], []
for quantile_order in quantile_orders :
    A, B, C, D, E_B, E_D = create_variables_superquantile(sample_HF_n, sample_LF_n, sample_LF_nm, quantile_order)

    mean_A, mean_C = np.mean(A), np.mean(C)
    var_A = np.mean((A-np.mean(A))**2)
    var_B = np.mean((B-E_B)**2)
    var_C = np.mean((C-np.mean(C))**2)
    var_D = np.mean((D-E_D)**2)
    cov_A_B = np.mean((A-np.mean(A))*(B-E_B))
    cov_B_C = np.mean((B-E_B)*(C-np.mean(C)))
    cov_C_D = np.mean((C-np.mean(C))*(D-E_D))
    cov_A_D = np.mean((A-np.mean(A))*(D-E_D))
    cov_B_D = np.mean((B-E_B)*(D-E_D))
    cov_A_C = np.mean((A-np.mean(A))*(C-np.mean(C)))

    var_mc = variance_MC_MC(mean_A, mean_C, var_A, var_C, cov_A_C, n)

    red_var = -variance_reduction_CV_CV(mean_A, mean_C, var_B, var_D, cov_A_B, cov_A_D, cov_B_C, cov_B_D, cov_C_D, n, coef="classical")
    rvr_classical += [(m/(n+m))*red_var/var_mc]

    red_var = -variance_reduction_CV_CV(mean_A, mean_C, var_B, var_D, cov_A_B, cov_A_D, cov_B_C, cov_B_D, cov_C_D, n, coef="Gordon et al.")
    rvr_gordon += [(m/(n+m))*red_var/var_mc]

    red_var = -variance_reduction_CV_CV(mean_A, mean_C, var_B, var_D, cov_A_B, cov_A_D, cov_B_C, cov_B_D, cov_C_D, n, coef="optimal")
    rvr_optimal += [(m/(n+m))*red_var/var_mc]

# plot RVR
plt.figure(figsize=(5,4), dpi=1200)
plt.scatter(quantile_orders, rvr_classical, label="classical coefficients", color="#1f77b4")
plt.plot(quantile_orders, rvr_classical, color="#1f77b4")
plt.scatter(quantile_orders, rvr_gordon, label="Gordon et al. coefficients", color="green")
plt.plot(quantile_orders, rvr_gordon, color="green")
plt.scatter(quantile_orders, rvr_optimal, label="optimal coefficients", color="red")
plt.plot(quantile_orders, rvr_optimal, color="red")
plt.axhline(y=0, color='black', linestyle='--', linewidth=1)
plt.xlabel(r"$\alpha$")
plt.ylabel("estimated RVR")
plt.gca().yaxis.set_major_formatter(FuncFormatter(to_percent))
plt.legend(loc="lower left")
plt.savefig("electromag_RVR.png", bbox_inches = 'tight')

# plot cVaR estimates
est_monte_carlo, est_classical, est_gordon, est_opti = [], [], [], []
for quantile_order in quantile_orders :
    A, B, C, D, E_B, E_D = create_variables_superquantile(sample_HF_n, sample_LF_n, sample_LF_nm, quantile_order)
    est_monte_carlo += [np.mean(A)/np.mean(C)]
    est_classical += [CV_CV_estimator(A, C, B, E_B, D, E_D, coef="classical")]
    est_gordon += [CV_CV_estimator(A, C, B, E_B, D, E_D, coef="Gordon et al.")]
    est_opti += [CV_CV_estimator(A, C, B, E_B, D, E_D, coef="optimal")]

plt.figure(figsize=(5,4))
plt.scatter(quantile_orders, est_monte_carlo, label="Monte Carlo", color="black")
plt.plot(quantile_orders, est_monte_carlo, color="black")
plt.scatter(quantile_orders, est_classical, label="Control variates\nclassical coefficients", color="#1f77b4")
plt.plot(quantile_orders, est_classical, color="#1f77b4")
plt.scatter(quantile_orders, est_gordon, label="Control variates\nGordon et al. coefficients", color="green")
plt.plot(quantile_orders, est_gordon, color="green")
plt.scatter(quantile_orders, est_opti, label="Control variates\noptimal coefficients", color="red")
plt.plot(quantile_orders, est_opti, color="red")
plt.legend(loc="upper left")
plt.xlabel(r"$\alpha$")
plt.ylabel("estimated cVaR")
plt.savefig("electromag_estimates.png", bbox_inches = 'tight')
