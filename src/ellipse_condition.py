import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import os
plt.set_loglevel("ERROR")


def ellipse_condition(alpha_hat_c, beta_hat_c, alpha_hat_g, beta_hat_g, alpha_hat_o, beta_hat_o,
                      mean_A, mean_C, var_B, var_D,
                      cov_A_B, cov_A_D, cov_B_C, cov_B_D, cov_C_D,
                      save_as, est=False,
                      alpha_hat_cv_mc=None):
    """
    Checks the condition for variance reduction based on the analytical formula (x_hat - x_o)^T * Lambda * (x_hat - x_o) < x_o^T * Lambda * x_o.
    To assess the difference between estimated CV coefficients and optimal theoretical CV coefficients.

    Parameters
    ----------
    alpha_hat_c, beta_hat_c : float
        Estimated classical CV coefficients.
    alpha_hat_g, beta_hat_g : float
        Estimated CV coefficients based on Gordon et al.
    alpha_hat_o, beta_hat_o : float
        Estimated optimal CV coefficients.
    mean_A, mean_C : floats
        Expectations of variables A and C.
    cov_A_B, cov_A_D, cov_B_C, cov_B_D, cov_C_D : floats
        Covariances.
    save_as : string
        Path to save the plot.
    est: boolean.
        Whether the means and covariances are estimated or known, to adapt the figure's legend.
    alpha_hat_cv_mc: float, optional.
        Estimated optimal coefficient for the CV/MC estimator (with beta=0).
    """
    R = mean_A/mean_C
    alpha = (var_D*cov_A_B - R*var_D*cov_B_C + R*cov_B_D*cov_C_D - cov_B_D*cov_A_D) / (var_B*var_D - cov_B_D**2)
    beta = ((1/R)*cov_B_D*cov_A_B - cov_B_D*cov_B_C + var_B*cov_C_D - (1/R)*var_B*cov_A_D) / (var_B*var_D - cov_B_D**2)
    x_o = np.array([alpha, R*beta]) # optimal coefficients
    lambda_mat = np.array([[var_B, -cov_B_D], [-cov_B_D, var_D]])
    K = x_o.T @ lambda_mat @ x_o

    vals, vecs = np.linalg.eigh(lambda_mat) # find eigenvalues
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    width, height = 2 * np.sqrt(K / vals) # width, height parameter ellipse
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1])) # angle of rotation

    if not est:
        label_ellipse = 'Theoretical variance reduction zone'
        label_coefs = 'Theoretical optimal coefficients'
    else:
        label_ellipse = 'Empirical variance reduction zone'
        label_coefs = 'Empirical optimal coefficients'        
    fig, ax = plt.subplots(figsize=(5, 4))
    ell = Ellipse(xy=x_o, width=width, height=height, angle=angle, edgecolor='navy', lw=2, facecolor='lightsteelblue', label=label_ellipse)
    ax.add_patch(ell)
    ax.scatter(*x_o, color='firebrick', marker='*', s=50, label=label_coefs)
    ax.scatter(alpha_hat_c, R*beta_hat_c, marker='P', edgecolors='black', facecolors='none', s=100, label=r'Mean $(\widehat{\alpha_c}, \widehat{\beta_c})$')
    ax.scatter(alpha_hat_g, R*beta_hat_g, marker='s', edgecolors='black', facecolors='none', s=100, label=r'Mean $(\widehat{\alpha_g}, \widehat{\beta_g})$')
    ax.scatter(alpha_hat_o, R*beta_hat_o, marker='o', edgecolors='black', facecolors='none', s=100, label=r'Mean $(\widehat{\alpha_o}, \widehat{\beta_o})$')   
    if alpha_hat_cv_mc != None:
        ax.scatter(alpha_hat_cv_mc, 0, marker='*', edgecolors='black', facecolors='none', s=100, label=r'Mean $(\widehat{\alpha_o\prime}, 0)$')
    ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.1))
    os.makedirs("results", exist_ok=True) # create folder results if necessary
    plt.savefig(os.path.join("results", f"{save_as}.png"), bbox_inches = 'tight') # save as png for quick preview
    plt.savefig(os.path.join("results", f"{save_as}.eps"), bbox_inches = 'tight') # save as eps for vector format
