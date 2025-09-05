import numpy as np
import random
from src.create_variables import create_variables
from src.optimize_covariance import optimize_covariance
from src.estimators import CV_MC_estimator, CV_CV_estimator
from src.plot import plot

n = 10
mean_A, mean_B, mean_C, mean_D = 50, 20, 10, 100 # corr(B,D) neq 1
var_A, var_B, var_C, var_D = 1, 1, 1, 1 # so that covariances=correlations, simplifies sthe study


### Worst-case scenario for Gordon et al. coefficients
# experiment = "worst_scenario_gordon"
# cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = optimize_covariance(mean_A, mean_B, mean_C, mean_D,
#                                                                            var_A, var_B, var_C, var_D,
#                                                                            n=100, best=False, coef="Gordon et al.")
# rounded values with correctly defined covariance matrix
# cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = -0.99, 0.99, -0.02, -0.99, 0.02, -0.01


### Best case scenario for optimal coefficients
# experiment = "best_scenario_optimal"
# cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = optimize_covariance(mean_A, mean_B, mean_C, mean_D,
#                                                                            var_A, var_B, var_C, var_D,
#                                                                            n=100, best=True, coef="optimal")
# rounded values with correctly defined covariance matrix
# cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = 0.27, -0.99, 0.95, -0.29, -0.02, -0.95


### Best case scenario for Gordon et al. coefficients
experiment = "best_scenario_gordon"
# cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = optimize_covariance(mean_A, mean_B, mean_C, mean_D,
#                                                                            var_A, var_B, var_C, var_D,
#                                                                            n=10, best=True, coef="Gordon et al.")
# rounded values with correctly defined covariance matrix
cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D = -0.58, -0.99, 0.99, 0.57, -0.49, -0.99


A, B, C, D = create_variables(mean_A, mean_B, mean_C, mean_D,
                     var_A, var_B, var_C, var_D,
                     cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D,
                     n)

est_monte_carlo = []
est_cv_mc_classical = []
est_cv_mc_opti = []
est_classical = []
est_gordon = []
est_opti = []
for i in range(10000):
    random.seed(i)
    A, B, C, D = create_variables(mean_A, mean_B, mean_C, mean_D,
                                  var_A, var_B, var_C, var_D,
                                  cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D,
                                  n)
    est_monte_carlo += [np.mean(A)/np.mean(C)]
    est_cv_mc_classical += [CV_MC_estimator(A, C, B, mean_B, coef="classical")]
    est_cv_mc_opti += [CV_MC_estimator(A, C, B, mean_B, coef="optimal")]
    est_classical += [CV_CV_estimator(A, C, B, mean_B, D, mean_D, coef="classical")]
    est_gordon += [CV_CV_estimator(A, C, B, mean_B, D, mean_D, coef="Gordon et al.")]
    est_opti += [CV_CV_estimator(A, C, B, mean_B, D, mean_D, coef="optimal")]


plot(mean_A, mean_C, est_monte_carlo, est_classical, est_gordon, est_opti, include_CV_MC=False,
     save_as=experiment+f"_n={n}.png")
plot(mean_A, mean_C, est_monte_carlo, est_classical, est_gordon, est_opti, est_cv_mc_classical, est_cv_mc_opti, include_CV_MC=True,
     save_as=experiment+f"_n={n}_cv_mc.png")