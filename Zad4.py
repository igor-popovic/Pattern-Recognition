import numpy as np
import matplotlib.pyplot as plt

# %%
M1 = np.array([1,1]).reshape(2,1)
M2 = np.array([5,8]).reshape(2,1)
M3 = np.array([-6,7]).reshape(2,1)
M4 = np.array([-9,-3]).reshape(2,1)
S1 = np.array([[1,0],[0,1]])
S2 = np.array([[1.2,0.4],[0.4,1.2]])
S3 = np.array([[1.2, 0.6],[0.6,1.2]])
S4 = np.array([[1.5, 0.1],[0.1,1.5]])

N = 500
# Generišemo odgovarajuće odbirke
X1 = np.random.multivariate_normal(M1.reshape(-1),S1,N).T
X2 = np.random.multivariate_normal(M2.reshape(-1),S2,N).T
X3 = np.random.multivariate_normal(M3.reshape(-1),S3,N).T
X4 = np.random.multivariate_normal(M4.reshape(-1),S4,N).T

# %%
plt.figure()
plt.plot(X1[0,:],X1[1,:],'rx')
plt.plot(X2[0,:],X2[1,:],'gx')
plt.plot(X3[0,:],X3[1,:],'bx')
plt.plot(X4[0,:],X4[1,:],'yx')
plt.title('Gausovski raspodeljeni odbirci')
plt.show()


X = np.hstack([X1, X2, X3, X4])
N1 = X1.shape[1]
N2 = X2.shape[1]
N3 = X3.shape[1]
N4 = X4.shape[1]
N = X.shape[1]

from numpy import random as rnd

def L0(X, K):
    N = X.shape[1]
    l = rnd.randint(0, K, size = N)

    for i in range(K):
        l[i] = i
    rnd.shuffle(l)
    return l

def centroidi(X, K, l):
    d = X.shape[0]
    M = np.zeros((d, K))

    for i in range(K):
        ind = np.where(l==i)[0]
        M[:, i] = np.mean(X[:, ind], axis = 1)

    return M


def klasterizuj(X, M):
    N = X.shape[1]
    K = M.shape[1]
    l = np.zeros(N)

    for i in range(N):
        dists = np.zeros(K)
        for j in range(K):
            d = X[:, i] - M[:, j]
            dists[j] = d.T @ d
        l[i] = np.argmin(dists)

    return l


def cmean(X, K, max, prekid):
    l = L0(X, K)

    for iter in range(max):
        M = centroidi(X, K, l)
        ll = klasterizuj(X, M)

        prom = np.sum(ll != l)
        l = ll

        if prom <= prekid: break

    M = centroidi(X, K, l)
    return l, M, iter


def crtaj(X, l, M):
    boje = ['r', 'g', 'b', 'y', 'c', 'm']
    plt.figure()
    for i in range(M.shape[1]):
        ind = np.where(l==i)[0]
        plt.scatter(X[0, ind], X[1, ind], color = boje[i], label = f'w{i+1}')

    plt.plot(M[0, :], M[1, :], 'ko')
    plt.legend()
    plt.title('Klasterizacija')
    plt.show()

l,M, iter = cmean(X, 4, 200, 1)
crtaj(X,l,M)

def J(X, l, M):
    krit = 0
    for i in range(M.shape[1]):
        ind = np.where(l == i)[0]
        for j in ind:
            d = X[:, j] - M[:, i]
            krit += d.T @ d
    return krit

def analiza(X, K, br, max, prekid):
    iteracije = []
    Js = []

    for i in range(br):
        l, M, iter = cmean(X, K, max, prekid)
        iteracije.append(iter)
        krit = J(X,l,M)
        Js.append(krit)


    print('Analiza osjetljivosti cmean algoritma na pocetnu raspodjelu:')
    print()
    print('Srednji broj iteracija: ', np.mean(iteracije))
    print('Najmanji potreban broj iteracija: ', np.min(iteracije))
    print('Najveci potreban broj iteracija: ', np.max(iteracije))
    print()
    print('Srednja vrijednost J: ', np.mean(Js))
    print('Najmanja vrijednost J: ', np.min(Js))
    print('Najveci vrijednost J: ', np.max(Js))

    plt.figure()
    plt.hist(iteracije)
    plt.title('Histogram broja iteracija')
    plt.show()

    plt.figure()
    plt.hist(Js)
    plt.title('Histogram kriterijuma J')
    plt.show()

    plt.figure()
    plt.plot(range(1, len(iteracije) + 1), iteracije, 'o-')
    plt.title('Zavisnost broja iteracija od pocetne klasterizacije')
    plt.show()

    plt.figure()
    plt.plot(range(1, len(Js) + 1), Js, 'o-')
    plt.title('Zavisnost kriterijuma od pocetne klasterizacije')
    plt.show()

    return iteracije, Js


analiza(X, 4, 70, 100, 0)


# b) max likelihood

def ML0(X, K):
    l = rnd.randint(0, K, size=X.shape[1])
    for i in range(K):
        l[i] = i
    rnd.shuffle(l)

    d, N = X.shape

    P = np.zeros(K)
    M = np.zeros((d,K))
    S = np.zeros((K, d, d))

    for i in range(K):
        ind = np.where(l==i)[0]
        P[i] = len(ind)/N
        M[:, i] = np.mean(X[:, ind], axis = 1)
        if len(ind) > 1:
            S[i] = np.cov(X[:, ind])
        else:
            S[i] = np.eye(d)

    return P, M, S


def f(x, M, S):
    d = x.shape[0]

    detS = np.linalg.det(S)
    invS = np.linalg.inv(S)
    a = x.reshape(-1, 1) - M.reshape(-1, 1)
    e = np.exp(-(a.T @ invS @ a)/2)
    return 1/np.sqrt(((2*np.pi)**d)*detS)*e[0,0]


def ML(X, K, max, prekid):
    d, N = X.shape
    P,M,S = ML0(X, K)
    L_1 = np.inf * (-1)

    for iter in range(max):

        q = np.zeros((K, N))
        for i in range(N):
            imenilac = 0
            for j in range(K):
                q[j,i] = P[j] * f(X[:, i], M[:, j], S[j])
                imenilac += q[j,i]

            q[:, i] = q [:, i]/imenilac

        Nk = np.sum(q, axis =1)

        for i in range(K):
            P[i] = Nk[i] / N
            M[:, i] = (X @ q[i, :]) / Nk[i]

            Si = np.zeros((d,d))
            for j in range(N):
                a = (X[:, j] - M[:, i]).reshape(d, 1)
                Si += q[i, j] * (a @ a.T)

            S[i] = Si/Nk[i]

        L = 0
        for i in range(N):
            s = 0
            for j in range(K):
                s += P[j]*f(X[:, i], M[:, j], S[j])
            L+=np.log(s)

        if (abs(L-L_1) < prekid):
            break

        L_1 = L

    l = np.argmax(q, axis = 0)
    return l, P, M, S, L, iter


l, P, M, S, L, iter = ML(X, 4, 200, 1e-3)
crtaj(X, l, M)

def analizaML(X, K, br, max, prekid):
    iteracije = []
    Ls = []

    for i in range(br):
        l, P, M, S, L, iter = ML(X, K, max, prekid)
        iteracije.append(iter)
        Ls.append(L)

    print('Analiza osjetljivosti algoritma max vjerodostojnosti na pocetnu raspodjelu:')
    print()
    print('Srednji broj iteracija: ', np.mean(iteracije))
    print('Najmanji potreban broj iteracija: ', np.min(iteracije))
    print('Najveci potreban broj iteracija: ', np.max(iteracije))
    print()
    print('Srednja vrijednost L: ', np.mean(Ls))
    print('Najmanja vrijednost L: ', np.min(Ls))
    print('Najveca vrijednost L: ', np.max(Ls))

    plt.figure()
    plt.hist(iteracije)
    plt.title('Histogram broja iteracija - Max Likelihood')
    plt.show()

    plt.figure()
    plt.hist(Ls)
    plt.title('Histogram vjerodostojnosti')
    plt.show()

    plt.figure()
    plt.plot(range(1, len(iteracije) + 1), iteracije, 'o-')
    plt.title('Zavisnost broja iteracija od pocetne klasterizacije')
    plt.show()

    plt.figure()
    plt.plot(range(1, len(Ls) + 1), Ls, 'o-')
    plt.title('Zavisnost vjerodostojnosti od pocetne klasterizacije')
    plt.show()

    return iteracije, Ls

analizaML(X, 4, 50, 50, 1e-2)



# c) nelinearno separabilne klase

M5 = np.array([0,0])
S5 = np.array([[1, 0], [0, 1]])
X5 = rnd.multivariate_normal(M5, S5, 500).T

R = 5
sigma_r = 0.4

phi = 2 * np.pi * np.random.rand(500)
r = R + sigma_r * np.random.randn(500)

x6 = M5[0] + r * np.cos(phi)
y6 = M5[1] + r * np.sin(phi)
X6 = np.vstack([x6, y6])

plt.figure()
plt.scatter(X5[0, :], X5[1, :], color='r')
plt.scatter(X6[0, :], X6[1, :], color='b')
plt.legend(['w1', 'w2'])
plt.show()

Xnl = np.hstack([X5, X6])
N5 = X5.shape[1]
N6 = X6.shape[1]
Nnl = Xnl.shape[1]

l, P, M, S, L, iter = ML(Xnl, 2, 200, 1e-2)
crtaj(Xnl, l, M)
analizaML(Xnl, 2, 70, 100, 1e-3)


M7 = np.array([0, 0])
M8 = np.array([0.5, 0.1])

S7 = np.array([[3.0, 1.2], [1.2, 1.0]])

S8 = np.array([[0.4, -0.2], [-0.2, 1.0]])

X7 = rnd.multivariate_normal(M7, S7, 500).T
X8 = rnd.multivariate_normal(M8, S8, 500).T

plt.figure()
plt.scatter(X7[0, :], X7[1, :], color='r')
plt.scatter(X8[0, :], X8[1, :], color='b')
plt.legend(['w1', 'w2'])
plt.axis('equal')
plt.title('Nelinearno separabilne klase')
plt.show()

Xnl = np.hstack([X7, X8])
l, P, M, S, L, iter = ML(Xnl, 2, 200, 1e-3)
crtaj(Xnl, l, M)
analizaML(Xnl, 2, 10, 50, 1e-2)


for K in range(2, 6):
    print(f'cmean, K = {K}')
    l, M, iter = cmean(X, K, 200, 1)
    crtaj(X, l, M)
    analiza(X, K, 20, 100, 0)

    print()
    print(f'ML, K = {K}')
    l, P, M, S, L, iter = ML(X, K, 200, 1e-3)
    crtaj(X, l, M)
    analizaML(X, K, 10, 50, 1e-2)

    print()
    print(f'ML + NL, K = {K}')
    l, P, M, S, L, iter = ML(Xnl, K, 200, 1e-3)
    crtaj(Xnl, l, M)
    analizaML(Xnl, K, 10, 50, 1e-2)
