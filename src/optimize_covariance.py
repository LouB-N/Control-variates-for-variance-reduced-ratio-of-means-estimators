from scipy.optimize import differential_evolution
import numpy as np
from src.create_variables import create_variables


def variance_reduction_CV_CV(mean_A, mean_C, var_B, var_D,
                             cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D,
                             n, coef="optimal"):
    """
    Computes the variance reduction based on the analytical formulas of Var(R_{CV/CV})-Var(R_{MC/MC}) to compare the CV/CV estimator to the MC/MC estimator of the ratio R=E[A]/E[C].

    Parameters
    ----------
    mean_A, mean_C : floats
        Expectations of variables A and C.
    var_B, var_D : floats
        Variances of control variates B and D.
    cov_A_B, cov_A_D, cov_B_C, cov_B_D, cov_C_D : floats
        Covariances.
    n : integer
        Number of observations in the samples A, B, C and D.
    coef : {"optimal", "Gordon et al.", "classical"}
        Method for computing the control variate coefficient.
    """
    R = mean_A / mean_C
    T = - (cov_A_B**2)*var_D - (R**2)*(cov_C_D**2)*var_B + 2*R*cov_A_B*cov_B_C*var_D + 2*R*cov_C_D*cov_A_D*var_B - 2*R*cov_A_B*cov_C_D*cov_B_D
    if coef == "classical" :
        var_red = T / (n*(mean_C**2)*var_B*var_D)
    elif coef == "Gordon et al." :
        var_red = 1/(n*(mean_C**2)) * ( (T - (cov_A_D**2)*var_B + 2*cov_A_B*cov_B_D*cov_A_D) / (var_B*var_D) - ((cov_A_B**2)*(cov_B_D)**2) / ((var_B**2)*var_D) )
    elif coef == "optimal" :
        term_1 = R*cov_B_C - cov_A_B
        term_2 = R*cov_C_D - cov_A_D
        var_red = - (var_D*(term_1**2) + var_B*(term_2**2) - 2*cov_B_D*term_1*term_2) / (n*(mean_C**2)*(var_B*var_D - cov_B_D**2))
    return var_red



def optimize_covariance(mean_A, mean_B, mean_C, mean_D,
                              var_A, var_B, var_C, var_D,
                              n, best=True, coef="optimal"):
    """
    Finds covariance values that maximize or minimize variance reduction using analytical formulas for relative variance reduction.

    Parameters
    ----------
    mean_A, mean_B, mean_C, mean_D : floats
        Expectations of variables A, B, C, and D.
    var_A, var_B, var_C, var_D : floats
        Variances of variables A, B, C, and D.
    n : integer
        Number of observations in the samples A, B, C and D.
    best : boolean, default=True
        If True, the goal is to find the covariance values yielding the strongest variance reduction.
        If False, the goal is to find the covariance values yielding the worst variance reduction.
    coef : {"optimal", "Gordon et al.", "classical"}
        Method for computing the control variate coefficient.
    """
    def f(x): # objective function
        """
        x : [cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D]
        """ 
        try: # checks if the covariance matrix can be defined with the covariance values in x
            A, B, C, D = create_variables(mean_A, mean_B, mean_C, mean_D,
                                          var_A, var_B, var_C, var_D,
                                          x[0], x[1], x[2], x[3], x[4], x[5],
                                          n)
            val = variance_reduction_CV_CV(mean_A, mean_C, var_B, var_D,
                                           x[0], x[1], x[2], x[3], x[4], x[5],
                                           n, coef)
            if not np.isfinite(val):  # returns infinite value if there was an error i.e. if the covariance matrix is not well defined
                return np.inf
            if best: # returns RVR value to minimize
                return val
            else: # returns RVR value to maximize (so - RVR value to minimize)
                return -val
        except Exception:
            return np.inf  # returns infinite value for invalid points

    bounds = [(-1,1), (-1,1), (-1,1), (-1,1), (-1,1), (-1,1)]
    result = differential_evolution(f, bounds, seed=5)
    print("Optimal point:", result.x)
    print("Function value at minimum:", result.fun)
    print("Did it converge?", result.success)
    return result.x
