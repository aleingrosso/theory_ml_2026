import numpy as np
from cubature import cubature
from scipy.stats import multivariate_normal
from scipy.special import erf

asin = np.arcsin
exp = np.exp
sqrt = np.sqrt
PI = np.pi


###########################
########## UTILS ##########
###########################

def getminmax(mean, cov, fact=5):
    std = np.sqrt(np.diag(cov))
    xmin = mean - fact * std
    xmax = mean + fact * std
    return xmin, xmax

def is_singular(A):
    return np.linalg.matrix_rank(A) < len(A)

def g(x):
    return erf(x / sqrt(2))


def dg(x):
    return sqrt(2/PI) * exp(-0.5 * x**2)


def C2(cov, a, b):
    c2 = np.zeros((2,2))

    c2[0][0] = cov[a, a]
    c2[0][1] = cov[a, b]
    c2[1][0] = cov[b, a]
    c2[1][1] = cov[b, b]

    return c2


def C3(cov, a, b, c):
    c3 = np.zeros((3,3))

    c3[0][0] = cov[a, a]
    c3[0][1] = cov[a, b]
    c3[0][2] = cov[a, c]
    c3[1][0] = cov[b, a]
    c3[1][1] = cov[b, b]
    c3[1][2] = cov[b, c]
    c3[2][0] = cov[c, a]
    c3[2][1] = cov[c, b]
    c3[2][2] = cov[c, c]

    return c3


def C4(cov, a, b, c, d):
    c4 = np.zeros((4,4))
    
    c4[0][0] = cov[a, a]
    c4[0][1] = cov[a, b]
    c4[0][2] = cov[a, c]
    c4[0][3] = cov[a, d]
    c4[1][0] = cov[b, a]
    c4[1][1] = cov[b, b]
    c4[1][2] = cov[b, c]
    c4[1][3] = cov[b, d]
    c4[2][0] = cov[c, a]
    c4[2][1] = cov[c, b]
    c4[2][2] = cov[c, c]
    c4[2][3] = cov[c, d]
    c4[3][0] = cov[d, a]
    c4[3][1] = cov[d, b]
    c4[3][2] = cov[d, c]
    c4[3][3] = cov[d, d]

    return c4


##############################################
########## INTEGRALS - ANALYTICS #############
##############################################

# <g(λ_0) g(λ_1)>
def I2(C, method = "analytic", num_samples_mc = 10000):
    if method == "num":
        xmin, xmax = getminmax(np.zeros(2), C)
        if is_singular(C):
            def Int_I2_sing(x):
                return g(x[0])**2 * multivariate_normal.pdf(x, mean=0, cov=C[0,0])
            return cubature(Int_I2_sing, 1, 1, [xmin[0]], [xmax[0]])[0][0]
        else:
            def Int_I2(x):
                return g(x[0]) * g(x[1]) * multivariate_normal.pdf([x[0], x[1]], mean=np.zeros(2), cov=C)
            return cubature(Int_I2, 2, 1, xmin, xmax)[0][0]
    elif method == "mc":
        x = np.random.multivariate_normal(np.zeros(2), C, size=num_samples_mc, check_valid='warn', tol=1e-8)
        return (g(x[:,0]) * g(x[:,1])).mean()
    else:
        res = 2 / PI * asin(C[0,1] / (sqrt(1 + C[0,0]) * sqrt(1 + C[1,1])))
        assert not np.isnan(res)
        return res


# <g'(λ_0) λ_1 g(λ_2)>
def I3(C, method = "analytic", num_samples_mc = 10000):
    if method == "num":
        xmin, xmax = getminmax(np.zeros(3), C)
        def Int_I3(x):
            return dg(x[0]) * x[1] * g(x[2]) * multivariate_normal.pdf([x[0], x[1], x[2]], mean=np.zeros(3), cov=C)
        return cubature(Int_I3, 3, 1, xmin, xmax)[0][0]
    elif method == "mc":
        x = np.random.multivariate_normal(np.zeros(3), C, size=num_samples_mc, check_valid='warn', tol=1e-8)
        return (dg(x[:,0]) * x[:,1] * g(x[:,2])).mean()
    else:
        lambda3 = (1 + C[0, 0]) * (1 + C[2, 2]) - C[0, 2]**2
        if lambda3 < 0:
            raise ValueError(f'lambda3 = {lambda3} < 0')
        res = (2 / PI / sqrt(lambda3) *
                (C[1, 2]*(1 + C[0, 0]) - C[0, 1]*C[0, 2]) / (1 + C[0, 0]))
        assert not np.isnan(res)
        return res


# <g'(λ_0) g'(λ_1) g(λ_2) g(λ_3)>
def I4(C, method = "analytic", num_samples_mc = 10000):
    if method == "num":
        xmin, xmax = getminmax(np.zeros(4), C)
        def Int_I4(x):
            return dg(x[0]) * dg(x[1]) * g(x[2]) * g(x[3]) * multivariate_normal.pdf([x[0], x[1], x[2], x[3]], mean=np.zeros(4), cov=C)
        return cubature(Int_I4, 4, 1, xmin, xmax)[0][0]
    elif method == "mc":
        x = np.random.multivariate_normal(np.zeros(4), C, size=num_samples_mc, check_valid='warn', tol=1e-8)
        return (dg(x[:,0]) * dg(x[:,1]) * g(x[:,2]) * g(x[:,3])).mean()
    else:
        lambda4 = (1 + C[0, 0]) * (1 + C[1, 1]) - C[0, 1]**2
    
        lambda0 = (lambda4 * C[2, 3]
                               - C[1, 2] * C[1, 3] * (1 + C[0, 0])
                               - C[0, 2]*C[0, 3]*(1 + C[1, 1])
                               + C[0, 1]*C[0, 2]*C[1, 3]
                               + C[0, 1]*C[0, 3]*C[1, 2])
        lambda1 = (lambda4 * (1 + C[2, 2])
                               - C[1, 2]**2 * (1 + C[0, 0])
                               - C[0, 2]**2 * (1 + C[1, 1])
                               + 2 * C[0, 1] * C[0, 2] * C[1, 2])
        lambda2 = (lambda4 * (1 + C[3, 3])
                               - C[1, 3]**2 * (1 + C[0, 0])
                               - C[0, 3]**2 * (1 + C[1, 1])
                               + 2 * C[0, 1] * C[0, 3] * C[1, 3])
    
        if lambda4 < 0:
            raise ValueError(f'lambda4 = {lambda4} < 0')
            
        if lambda1 * lambda2 < 0:
            raise ValueError(f'lambda1 * lambda2 = {lambda1 * lambda2} < 0')
        
        res = (4 / PI**2 / sqrt(lambda4) *
               asin(lambda0 / sqrt(lambda1 * lambda2)))
        assert not np.isnan(res)
        return res