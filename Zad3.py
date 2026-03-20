import numpy as np
import matplotlib.pyplot as plt

# %%
M1 = np.array([1,1]).reshape(2,1)
M2 = np.array([5,8]).reshape(2,1)
M3 = np.array([-6,7]).reshape(2,1)
S1 = np.array([[1,0],[0,1]])
S2 = np.array([[1.2,0.4],[0.4,1.2]])
S3 = np.array([[1.2, 0.6],[0.6,1.2]])

N = 500
# Generišemo odgovarajuće odbirke
X1 = np.random.multivariate_normal(M1.reshape(-1),S1,N).T
X2 = np.random.multivariate_normal(M2.reshape(-1),S2,N).T
X3 = np.random.multivariate_normal(M3.reshape(-1),S3,N).T

# %%
plt.figure()
plt.plot(X1[0,:],X1[1,:],'rx')
plt.plot(X2[0,:],X2[1,:],'gx')
plt.plot(X3[0,:],X3[1,:],'bx')
plt.title('Gausovski raspodeljeni odbirci')
plt.show()

def estimiraj(X):
    return np.mean(X, axis = 1), np.cov(X)


def resupstitucija(X1, X2):
    svekt = np.linspace(0, 1, 100)
    M1, S1 = estimiraj(X1)
    M2, S2 = estimiraj(X2)

    minerr = np.inf
    greske = []
    parametri = None

    for s in svekt:
        V = np.linalg.inv(s*S1+(1-s)*S2)@(M2-M1)
        y1 = (V.T @ X1).ravel() #projekcije
        y2 = (V.T @ X2).ravel()

        y = np.sort(np.concatenate([y1, y2]))
        pragovi = []
        pragovi.append(y[0]-1) #ekstremna klasifikacija
        pragovi.append((y[-1]+1))
        for i in range(len(y)-1):
            pragovi.append((y[i]+y[i+1])/2)
        pragovi = np.array(pragovi)

        min_err = np.inf
        prag = None
        orient = None

        for p in pragovi:
            # +1 ori
            pred1 = (y1 >= p).astype(int)
            pred2 = (y2 >= p).astype(int)

            err1 = np.sum(pred1!=0) + np.sum(pred2!=1)

            # -1 ori

            pred3 = (y1 < p).astype(int)
            pred4 = (y2 < p).astype(int)

            err2 = np.sum(pred3 != 0) + np.sum(pred4 != 1)

            if err1 < min_err:
                min_err = err1
                prag = p
                orient = +1

            if err2 < min_err:
                min_err = err2
                prag = p
                orient = -1

        v0 = - prag
        greske.append(min_err)

        if min_err < minerr:
            minerr = min_err
            parametri = {
                'V': V,
                'v0': v0,
                's': s,
                'prag': prag,
                'orient': orient,
                'greske' : min_err
            }

    greske = np.array(greske)

    return parametri, svekt, greske


def klasifikuj(parametri, X, w1, w2):
    h = (parametri['V'].T @ X).ravel() + parametri['v0']

    if parametri['orient'] == 1:
        yest = np.where(h>=0, w2, w1)
    else:
        yest = np.where(h>=0, w1, w2)

    return yest


# 3 nad 2 klasifikacija

X = np.hstack([X1, X2, X3])
l0 = np.array([0]*N)
l1 = np.array([1]*N)
l2 = np.array([2]*N)
y = np.hstack([l0, l1, l2])

param12, s12, g12 = resupstitucija(X1, X2)
param23, s23, g23 = resupstitucija(X2, X3)
param31, s31, g31 = resupstitucija(X3, X1)

pred12 = klasifikuj(param12, X, 0, 1)
pred23 = klasifikuj(param23, X, 1, 2)
pred31 = klasifikuj(param31, X, 2, 0)

ypred = []

for i in range(X.shape[1]):
    odluke = np.zeros(3)
    odluke[pred12[i]] +=1
    odluke[pred23[i]] += 1
    odluke[pred31[i]] += 1

    ypred.append(np.argmax(odluke))

ypred = np.array(ypred)

from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y, ypred)

ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Klasa 1', 'Klasa 2', 'Klasa 3']).plot()
plt.show()

def konacna_klasifikacija(t, param12, param23, param31):

    t = np.asarray(t).reshape(2, 1)

    p12 = klasifikuj(param12, t, 0, 1)[0]
    p23 = klasifikuj(param23, t, 1, 2)[0]
    p31 = klasifikuj(param31, t, 2, 0)[0]

    odluke = np.zeros(3, dtype=int)
    odluke[p12] += 1
    odluke[p23] += 1
    odluke[p31] += 1

    return np.argmax(odluke)

def nacrtaj_diskriminaciju(X, y, param12, param23, param31):
    x1min, x1max = X[0, :].min() - 0.2, X[0, :].max() + 0.2
    x2min, x2max = X[1, :].min() - 0.2, X[1, :].max() + 0.2

    xx1, xx2 = np.meshgrid(np.linspace(x1min, x1max, 400), np.linspace(x2min, x2max, 400))
    mreza = np.c_[xx1.ravel(), xx2.ravel()]

    Z = np.array([konacna_klasifikacija(t, param12, param23, param31) for t in mreza]).reshape(xx1.shape)

    boje = ['red', 'green', 'blue']
    klase = ['Klasa 1', 'Klasa 2', 'Klasa 3']

    plt.figure()
    plt.contourf(xx1, xx2, Z,levels=[-0.5, 0.5, 1.5, 2.5], colors=['lightcoral', 'lightgreen', 'lightblue'] ,alpha=0.35)
    plt.contour(xx1, xx2, Z, levels=[0.5, 1.5], colors='k', linewidths=1)

    for k in range(3):
        plt.scatter(X[0, y == k], X[1, y == k], color=boje[k], label=klase[k], edgecolors='k', s=30)


    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title('Podjela prostora odluke')
    plt.legend()
    plt.grid()
    plt.show()

nacrtaj_diskriminaciju(X, y, param12, param23, param31)


# b) Metoda zeljenog izlaza

def UG(X1, X2, g1, g2):
    N1 = X1.shape[1]
    N2 = X2.shape[1]

    U = []
    G = []
    for i in range(N1):
        xi = X1[:, i].reshape(2,1)
        Zi = np.vstack([(-1)*np.ones((1,1)), -xi])
        U.append(Zi)
        G.append((g1))

    for i in range(N2):
        xi = X2[:, i].reshape(2, 1)
        Zi = np.vstack([np.ones((1, 1)), xi])
        U.append(Zi)
        G.append((g2))

    U = np.hstack(U)
    G = np.array(G).reshape(-1, 1)

    return U,G


def zeljeni_izlaz(X1, X2, g1, g2, X, w1, w2):
    U,G = UG(X1, X2, g1, g2)
    W = np.linalg.inv(U @ U.T) @ U @ G.reshape(-1, 1)
    V = W[1:, :]
    v0 = W[0, 0]

    h = (V.T @ X).ravel() + v0
    pred = np.where(h>=0, w2, w1)
    return pred

pred12 = zeljeni_izlaz(X1, X2, 1, 1, X, 0, 1)
pred23 = zeljeni_izlaz(X2, X3, 1, 1, X, 1, 2)
pred31 = zeljeni_izlaz(X3, X1, 1, 1, X, 2, 0)

ypred = []
for i in range(X.shape[1]):
    odluke = np.zeros(3, dtype=int)
    odluke[pred12[i]] += 1
    odluke[pred23[i]] += 1
    odluke[pred31[i]] += 1
    ypred.append(np.argmax(odluke))

ypred = np.array(ypred)

cm = confusion_matrix(y, ypred)
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['w1', 'w2', 'w3']).plot()
plt.show()

def nacrtaj_diskriminaciju_zelj_izl(X, y, g1, g2, X1, X2, X3):
    x1min, x1max = X[0, :].min() - 0.2, X[0, :].max() + 0.2
    x2min, x2max = X[1, :].min() - 0.2, X[1, :].max() + 0.2

    xx1, xx2 = np.meshgrid(np.linspace(x1min, x1max, 400),np.linspace(x2min, x2max, 400))
    mreza = np.vstack([xx1.ravel(), xx2.ravel()])

    pred12 = zeljeni_izlaz(X1, X2, g1, g2, mreza, 0, 1)
    pred31 = zeljeni_izlaz(X1, X3, g1, g2, mreza, 0, 2)
    pred23 = zeljeni_izlaz(X2, X3, g1, g2, mreza, 1, 2)

    Z = []
    for i in range(mreza.shape[1]):
        odluke = np.zeros(3, dtype=int)
        odluke[pred12[i]] += 1
        odluke[pred23[i]] += 1
        odluke[pred31[i]] += 1
        Z.append(np.argmax(odluke))

    Z = np.array(Z).reshape(xx1.shape)

    boje = ['red', 'green', 'blue']
    klase = ['Klasa 1', 'Klasa 2', 'Klasa 3']

    plt.figure()
    plt.contourf(xx1, xx2, Z, levels=[-0.5, 0.5, 1.5, 2.5], colors=['lightcoral', 'lightgreen', 'lightblue'], alpha=0.35)
    plt.contour(xx1, xx2, Z, levels=[0.5, 1.5], colors='k', linewidths=1)

    for k in range(3):
        plt.scatter(X[0, y == k], X[1, y == k], color=boje[k], label=klase[k], edgecolors='k', s=30)

    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.title('Podjela prostora odluke - metoda zeljenog izlaza')
    plt.legend()
    plt.grid()
    plt.show()

nacrtaj_diskriminaciju_zelj_izl(X, y, 1, 1, X1, X2, X3)

# analiza uticaja matrice gama
pred12 = zeljeni_izlaz(X1, X2, 1, 2, X, 0, 1)
pred23 = zeljeni_izlaz(X2, X3, 1, 2, X, 1, 2)
pred31 = zeljeni_izlaz(X1, X3, 1, 2, X, 0, 2)

ypred = []
for i in range(X.shape[1]):
    odluke = np.zeros(3, dtype=int)
    odluke[pred12[i]] += 1
    odluke[pred23[i]] += 1
    odluke[pred31[i]] += 1
    ypred.append(np.argmax(odluke))

ypred = np.array(ypred)

cm = confusion_matrix(y, ypred)
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['w1', 'w2', 'w3']).plot()
plt.show()

nacrtaj_diskriminaciju_zelj_izl(X, y, 1, 2, X1, X2, X3)

pred12 = zeljeni_izlaz(X1, X2, 1, 5, X, 0, 1)
pred23 = zeljeni_izlaz(X2, X3, 1, 5, X, 1, 2)
pred31 = zeljeni_izlaz(X1, X3, 1, 5, X, 0, 2)

ypred = []
for i in range(X.shape[1]):
    odluke = np.zeros(3, dtype=int)
    odluke[pred12[i]] += 1
    odluke[pred23[i]] += 1
    odluke[pred31[i]] += 1
    ypred.append(np.argmax(odluke))

ypred = np.array(ypred)

cm = confusion_matrix(y, ypred)
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['w1', 'w2', 'w3']).plot()
plt.show()

nacrtaj_diskriminaciju_zelj_izl(X, y, 1, 5, X1, X2, X3)
