import numpy as np
import openturns as ot
import random
from src.create_variables import create_variables
from src.optimize_covariance import optimize_covariance
from src.estimators import MC_MC_estimator, CV_MC_estimator, CV_CV_estimator
from src.plot import plot
from src.ellipse_condition import ellipse_condition


n = 100
mean_A, mean_B, mean_C, mean_D = 50, 20, 10, 100 # corr(B,D) neq 1
var_A, var_B, var_C, var_D = 1, 1, 1, 1 # so that covariances=correlations, simplifies the study


### Worst-case scenario for Gordon et al. coefficients
experiment = "worst_scenario_gordon"
# cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = optimize_covariance(mean_A, mean_B, mean_C, mean_D,
#                                                                            var_A, var_B, var_C, var_D,
#                                                                            n=100, best=False, coef="Gordon et al.")
# rounded values with correctly defined covariance matrix
cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = 0.99, 0.99, 0.01, 0.99, 0.01, 0.01


### Best case scenario for optimal coefficients
# experiment = "best_scenario_optimal"
# cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = optimize_covariance(mean_A, mean_B, mean_C, mean_D,
#                                                                            var_A, var_B, var_C, var_D,
#                                                                            n=100, best=True, coef="optimal")
# rounded values with correctly defined covariance matrix
# cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = 0.17, -0.99, 0.94, -0.17, -0.14, -0.95


### Best case scenario for Gordon et al. coefficients
# experiment = "best_scenario_gordon"
# cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = optimize_covariance(mean_A, mean_B, mean_C, mean_D,
#                                                                            var_A, var_B, var_C, var_D,
#                                                                            n=100, best=True, coef="Gordon et al.")
# rounded values with correctly defined covariance matrix
# cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = -0.71, -0.99, -0.98, 0.67, 0.61, 0.99


A, B, C, D = create_variables(mean_A, mean_B, mean_C, mean_D,
                              var_A, var_B, var_C, var_D,
                              cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D,
                              n)

est_monte_carlo = []
est_cv_mc_opti, alpha_cv_mc_opti = [], []
est_classical, alpha_classical, beta_classical = [], [], []
est_gordon, alpha_gordon, beta_gordon = [], [], []
est_opti, alpha_opti, beta_opti = [], [], []
var_approx = []
for i in range(10000):
    random.seed(i); ot.RandomGenerator.SetSeed(i); np.random.seed(i) # set random seeds
    A, B, C, D = create_variables(mean_A, mean_B, mean_C, mean_D,
                                  var_A, var_B, var_C, var_D,
                                  cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D,
                                  n)
    # compute estimations and coefficients
    est_mc_mc = MC_MC_estimator(A, C)
    est_cv_mc_o, alpha_cv_mc_o = CV_MC_estimator(A, C, B, mean_B, coef="optimal")
    est_c, alpha_c, beta_c = CV_CV_estimator(A, C, B, mean_B, D, mean_D, coef="classical")
    est_g, alpha_g, beta_g = CV_CV_estimator(A, C, B, mean_B, D, mean_D, coef="Gordon et al.")
    est_o, alpha_o, beta_o = CV_CV_estimator(A, C, B, mean_B, D, mean_D, coef="optimal")
    # store results
    est_monte_carlo.append(est_mc_mc)
    est_cv_mc_opti.append(est_cv_mc_o); alpha_cv_mc_opti.append(alpha_cv_mc_o)
    est_classical.append(est_c); alpha_classical.append(alpha_c); beta_classical.append(beta_c)
    est_gordon.append(est_g); alpha_gordon.append(alpha_g); beta_gordon.append(beta_g)
    est_opti.append(est_o); alpha_opti.append(alpha_o); beta_opti.append(beta_o)
    # estimate variance MC/MC (Delta method approximation) and store result
    mean_A_est = np.mean(A)
    mean_C_est = np.mean(C)
    var_A_est = np.mean((A-mean_A_est)**2)
    var_C_est = np.mean((C-mean_C_est)**2)
    cov_A_C_est = np.mean((A-mean_A_est)*(C-mean_C_est))
    var_approx.append((1 / (n * mean_C_est**2)) * (var_A_est + (mean_A_est/mean_C_est)**2 * var_C_est - 2 * (mean_A_est/mean_C_est) * cov_A_C_est))


# plots
plot(mean_A, mean_C, est_monte_carlo, est_classical, est_gordon, est_opti, include_CV_MC=False,
     save_as=experiment+f"_n_{n}")
plot(mean_A, mean_C, est_monte_carlo, est_classical, est_gordon, est_opti, est_cv_mc_opti, include_CV_MC=True,
     save_as=experiment+f"_n_{n}_cv_mc")


# Relative Approximation Error
var_approx = np.mean(var_approx) # Average approximation
var_empirical = np.var(est_monte_carlo) # Empirical variance
rel_error = np.abs(var_empirical - np.mean(var_approx)) / var_empirical 
print(f"Relative Approximation Error on the variance of the MC/MC estimator: {rel_error*100:.4}% (n={n}).")


# Ellipse condition
ellipse_condition(np.mean(alpha_classical), np.mean(beta_classical), np.mean(alpha_gordon), np.mean(beta_gordon), np.mean(alpha_opti), np.mean(beta_opti),
                  mean_A, mean_C, var_B, var_D, cov_A_B, cov_A_D, cov_B_C, cov_B_D, cov_C_D,
                  save_as="ellipse_"+experiment+f"_n_{n}")
ellipse_condition(np.mean(alpha_classical), np.mean(beta_classical), np.mean(alpha_gordon), np.mean(beta_gordon), np.mean(alpha_opti), np.mean(beta_opti),
                  mean_A, mean_C, var_B, var_D, cov_A_B, cov_A_D, cov_B_C, cov_B_D, cov_C_D,
                  save_as="ellipse_"+experiment+f"_n_{n}_cv_mc", alpha_hat_cv_mc=np.mean(alpha_cv_mc_opti))

print(f"Experiment completed successfully! Results have been saved to the 'results/' folder.")
