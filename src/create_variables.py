import openturns as ot
import numpy as np
ot.Log.Show(ot.Log.ERROR) # to show only errors not warnings

def create_variables(mean_A, mean_B, mean_C, mean_D,
                     var_A, var_B, var_C, var_D,
                     cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D,
                     n):
    """
    Creates variables (A,B,C,D) following a four-dimensional Gaussian distribution.

    Parameters
    ----------
    mean_A, mean_B, mean_C, mean_D : floats
        Expectations of variables A, B, C, and D.
    var_A, var_B, var_C, var_D : floats
        Variances of variables A, B, C, and D.
    cov_A_B, cov_A_C, cov_A_D, cov_B_C, cov_B_D, cov_C_D : floats
        Covariances.
    n : integer
        Number of observations in the samples A, B, C and D.
    """
    mean = [mean_A, mean_B, mean_C, mean_D]
    covariance = ot.CovarianceMatrix(4)
    covariance[0, 0] = var_A
    covariance[1, 1] = var_B
    covariance[2, 2] = var_C
    covariance[3, 3] = var_D
    covariance[0, 1] = cov_A_B
    covariance[0, 2] = cov_A_C
    covariance[0, 3] = cov_A_D
    covariance[1, 2] = cov_B_C
    covariance[1, 3] = cov_B_D
    covariance[2, 3] = cov_C_D
    distribution = ot.Normal(mean, covariance)
    sample_all = ot.RandomVector(distribution).getSample(n)
    A = np.array(sample_all.getMarginal(0)).ravel()
    B = np.array(sample_all.getMarginal(1)).ravel()
    C = np.array(sample_all.getMarginal(2)).ravel()
    D = np.array(sample_all.getMarginal(3)).ravel()
    return A, B, C, D
