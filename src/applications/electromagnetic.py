# This script computes conditional value-at-risk estimators on a multi-fidelity electromagnetic dataset.
# The dataset was kindly provided by Isabelle Junqua (ONERA/DEMR), whose contribution we gratefully acknowledge.

import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from src.estimators import MC_MC_estimator, CV_CV_estimator
from src.plot import plot
from src.ellipse_condition import ellipse_condition
from matplotlib.ticker import FuncFormatter

def to_percent(y, _):
    return f"{100 * y:.0f}%"

def create_variables_superquantile(quantile_order, n):
    """
    Create variables A, B, C and D from dataset.
    A : High-fidelity samples above quantile.
    B : Low-fidelity samples above quantile.
    C : High-fidelity indicator of being above the threshold.
    D : Low-fidelity indicator of being above the threshold.

    Parameters
    ----------    
    quantile_order : float
        Order of quantile to compute.
    n : integer
        Number of coupled samples to consider (at random to bootstrap).
    """
    indices = random.sample(range(n_tot), n) # choose between the first n_tot samples, the ones coupled.
    sample_HF = dataset["HF"][indices]
    sample_LF = dataset["LF"][indices]
    sample_LF_nm = dataset["LF"]

    threshold_HF = np.quantile(sample_HF, quantile_order)
    threshold_LF_B = np.quantile(sample_LF, quantile_order)
    threshold_LF_D = np.quantile(sample_LF, quantile_order-0.05)

    A = np.where(sample_HF > threshold_HF, sample_HF, 0)
    C = np.where(sample_HF > threshold_HF, 1, 0)
    B = np.where(sample_LF > threshold_LF_B, sample_LF, 0)
    E_B = np.mean(np.where(sample_LF_nm > threshold_LF_B, sample_LF_nm, 0))
    D = np.where(sample_LF > threshold_LF_D, 1, 0)
    E_D = np.mean(np.where(sample_LF_nm > threshold_LF_D, 1, 0))
    return A, C, B, E_B, D, E_D


# importing dataset
dataset = pd.read_csv("src/applications/data/electromagnetic_data.csv")
n_tot = 500 # total coupled HF-LF samples
n = 50 # experiment on 50 coupled HF-LF samples

# scatter plot
plt.figure(figsize=(6,3), dpi=1200)
plt.scatter(dataset["LF"][:n_tot], dataset["HF"][:n_tot])
plt.xlabel("data LF")
plt.ylabel("data HF")
plt.savefig("data_electromag.eps", bbox_inches = 'tight')


# compute superquantiles
# quantile_orders = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
quantile_orders = [0.6, 0.9]
rvr_classical, rvr_gordon, rvr_optimal = [], [], []
mean_est_monte_carlo, mean_est_classical, mean_est_gordon, mean_est_opti = [], [], [], []
for quantile_order in quantile_orders :
    # covariance estimates on total dataset
    A, C, B, mean_B, D, mean_D = create_variables_superquantile(quantile_order, n_tot)
    mean_A = np.mean(A)
    mean_C = np.mean(C)
    data = np.vstack((A, B, C, D))
    cov_matrix = np.cov(data, bias=False)
    std_devs = np.sqrt(np.diag(cov_matrix))
    corr_matrix = cov_matrix / np.outer(std_devs, std_devs)
    # print("Covariance matrix:")
    # print(cov_matrix)
    # print("\nCorrelation matrix:")
    # print(corr_matrix)
    # print("\nMean vector")
    # print(mean_A, mean_B, mean_C, mean_D)

    # estimations
    est_monte_carlo = []
    est_classical, alpha_classical, beta_classical = [], [], []
    est_gordon, alpha_gordon, beta_gordon = [], [], []
    est_opti, alpha_opti, beta_opti = [], [], []
    for i in range(1000):
        random.seed(i)
        A, C, B, mean_B, D, mean_D = create_variables_superquantile(quantile_order, n)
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
    # store results
    mean_est_monte_carlo.append(np.mean(est_monte_carlo))
    mean_est_classical.append(np.mean(est_classical))
    mean_est_gordon.append(np.mean(est_gordon))
    mean_est_opti.append(np.mean(est_opti))
    var_mc_mc = np.var(est_monte_carlo)
    rvr_classical.append((var_mc_mc-np.var(est_classical))/var_mc_mc)
    rvr_gordon.append((var_mc_mc-np.var(est_gordon))/var_mc_mc)
    rvr_optimal.append((var_mc_mc-np.var(est_opti))/var_mc_mc)

    # boxplot for one quantile order
    plot(mean_A, mean_C, est_monte_carlo, est_classical, est_gordon, est_opti, save_as=f"electromag_sigma_{quantile_order}.eps")

    # Ellipse condition for one quantile order
    ellipse_condition(np.mean(alpha_classical), np.mean(beta_classical), np.mean(alpha_gordon), np.mean(beta_gordon), np.mean(alpha_opti), np.mean(beta_opti),
                  mean_A, mean_C, cov_matrix[1, 1], cov_matrix[3, 3], cov_matrix[0, 1], cov_matrix[0, 3], cov_matrix[1, 2], cov_matrix[1, 3], cov_matrix[2, 3],
                  save_as=f"ellipse_electromag_sigma_{quantile_order}.eps", est=True)


# Plots when studying many levels of CVaR

# # colors for plots
# myblue   = (53/255, 107/255, 189/255)
# mygreen  = (47/255, 122/255, 50/255)
# mypurple = (120/255, 80/255, 200/255)
# myorange = (196/255, 67/255, 18/255)

# # plot RVR
# plt.figure(figsize=(5,4), dpi=1200)
# plt.plot(quantile_orders, rvr_classical, color=myblue, label=r"$\widehat{R}_{\frac{ACV}{ACV}}(\alpha_c, \beta_c)$", linestyle='solid', marker='D')
# plt.plot(quantile_orders, rvr_gordon, color=mygreen, label=r"$\widehat{R}_{\frac{ACV}{ACV}}(\alpha_g, \beta_g)$", linestyle='dotted', marker='s')
# plt.plot(quantile_orders, rvr_optimal, color=myorange, label=r"$\widehat{R}_{\frac{ACV}{ACV}}(\alpha_o, \beta_o)$", linestyle='dashed', marker='o')
# plt.axhline(y=0, color='grey', linestyle=(0, (1,10)), linewidth=1)
# plt.xlabel(r"$\sigma$")
# plt.ylabel("RVR")
# plt.gca().yaxis.set_major_formatter(FuncFormatter(to_percent))
# plt.legend(loc="lower left")
# plt.savefig("electromag_RVR.eps", bbox_inches = 'tight')

# for sigma, rvr in zip(quantile_orders, rvr_optimal):
#     print(f"RVR with optimal coefficients, sigma={sigma}, RVR={rvr}")

# # plot cVaR estimates
# plt.figure(figsize=(5,4))
# plt.plot(quantile_orders, mean_est_monte_carlo, color="black", label=r"$\widehat{R}_{\frac{MC}{MC}}$", linestyle='dashdot', marker='P')
# plt.plot(quantile_orders, mean_est_classical, color=myblue, label=r"$\widehat{R}_{\frac{ACV}{ACV}}(\alpha_c, \beta_c)$", linestyle='solid', marker='D')
# plt.plot(quantile_orders, mean_est_gordon, color=mygreen, label=r"$\widehat{R}_{\frac{ACV}{ACV}}(\alpha_g, \beta_g)$", linestyle='dotted', marker='s')
# plt.plot(quantile_orders, mean_est_opti, color=myorange, label=r"$\widehat{R}_{\frac{ACV}{ACV}}(\alpha_o, \beta_o)$", linestyle='dashed', marker='o')
# plt.legend(loc="upper left")
# plt.xlabel(r"$\sigma$")
# plt.ylabel("estimated cVaR")
# plt.savefig("electromag_estimates.eps", bbox_inches = 'tight')