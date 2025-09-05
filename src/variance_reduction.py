def variance_reduction_CV_CV(mean_A, mean_C, var_B, var_D,
                             cov_A_B, cov_A_D, cov_B_C, cov_B_D, cov_C_D,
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