import scipy as sp
import numpy as np
import matplotlib.pyplot as plt
import skimage
from skimage import io
import os
from os import listdir as ld
from os import path as put

# 1) obrada slike

import numpy as np
import matplotlib.pyplot as plt
from skimage import io

from skimage.morphology import binary_opening, binary_closing, remove_small_objects, remove_small_holes, disk
from skimage.measure import label, regionprops

def obrada(img):

    R = img[:, :, 0]
    G = img[:, :, 1]
    B = img[:, :, 2]

    zelena = (G > 60) & (G > R + 20) & (G > B + 20)
    saka = ~zelena

    saka = remove_small_objects(saka, min_size=1000)
    saka = remove_small_holes(saka, area_threshold=500)
    regije = regionprops(label(saka))
    najveca = max(regije, key=lambda r: r.area).label
    saka = (label(saka) == najveca)

    bin_img = np.where(saka, 255, 0).astype(np.uint8)

    return bin_img



# 2) izdvajanje karakteristicnih obiljezja

def boundbox(img):
    r, c = np.where(img == 255)

    gore = np.min(r)
    dolje = np.max(r)
    lijevo = np.min(c)
    desno = np.max(c)

    return gore, dolje, lijevo, desno

def obiljezja(img):
    gore, dolje, lijevo, desno = boundbox(img)
    kutija = img[gore:dolje + 1, lijevo:desno + 1]
    m, n = kutija.shape
    l = kutija[:, : n//2]
    l2 = kutija[:, : n // 3]

    br = 0
    for j in range(l.shape[1]):
        kolona = (l[:, j] == 255).astype(int)
        prelazi = np.sum(kolona[:-1] != kolona[1:])

        if prelazi >= 4 and prelazi < 7 :
            br += 1

    visine = np.sum(l2 == 255, axis=0)
    f2 = np.mean(visine)

    return [br, f2]


rock = r'C:\Users\Korisnik\Desktop\PO ZAD1\pkm\rock'
paper = r'C:\Users\Korisnik\Desktop\PO ZAD1\pkm\paper'
scissors = r'C:\Users\Korisnik\Desktop\PO ZAD1\pkm\scissors'

papir_put = r'C:\Users\Korisnik\Desktop\PO ZAD1\pkm\paper\2IOsxsG8AaxntdJM.png'
kamen_put = r'C:\Users\Korisnik\Desktop\PO ZAD1\pkm\rock\6bGxG6c9DxmZBcIB.png'
makaze_put = r'C:\Users\Korisnik\Desktop\PO ZAD1\pkm\scissors\1CXgK9fgGdSRggD9.png'

papir = io.imread(papir_put)
kamen = io.imread(kamen_put)
makaze = io.imread(makaze_put)

papir_bin = obrada(papir)
kamen_bin = obrada(kamen)
makaze_bin = obrada(makaze)

plt.figure()
plt.subplot(3, 3, 1)
plt.imshow(kamen)
plt.title('Kamen')
plt.subplot(3, 3, 2)
plt.imshow(papir)
plt.title('Papir')
plt.subplot(3, 3, 3)
plt.imshow(makaze)
plt.title('Makaze')
plt.subplot(3, 3, 4)
plt.imshow(kamen_bin, cmap='gray')
plt.title('Kamen bin')
plt.subplot(3, 3, 5)
plt.imshow(papir_bin, cmap='gray')
plt.title('Papir bin')
plt.subplot(3, 3, 6)
plt.imshow(makaze_bin, cmap='gray')
plt.title('Makaze bin')
plt.subplot(3, 3, 7)
plt.imshow(kamen_bin, cmap='gray')
gore, dolje, lijevo, desno = boundbox(kamen_bin)
plt.plot([lijevo, desno, desno, lijevo, lijevo], [gore, gore, dolje, dolje, gore], 'r')
plt.title('Kamen bound box')
plt.subplot(3, 3, 8)
plt.imshow(papir_bin, cmap='gray')
gore, dolje, lijevo, desno = boundbox(papir_bin)
plt.plot([lijevo, desno, desno, lijevo, lijevo], [gore, gore, dolje, dolje, gore], 'r')
plt.title('Papir bound box')
plt.subplot(3, 3, 9)
plt.imshow(makaze_bin, cmap='gray')
gore, dolje, lijevo, desno = boundbox(makaze_bin)
plt.plot([lijevo, desno, desno, lijevo, lijevo], [gore, gore, dolje, dolje, gore], 'r')
plt.title('Makaze bound box')
plt.tight_layout()
plt.show()

x = []
y = []

for slika in ld(rock):
    img = io.imread(put.join(rock, slika))
    img = obrada(img)
    ob = obiljezja(img)
    x.append(ob)
    y.append(0)

for slika in ld(paper):
    img = io.imread(put.join(paper, slika))
    img = obrada(img)
    ob = obiljezja(img)
    x.append(ob)
    y.append(1)

for slika in ld(scissors):
    img = io.imread(put.join(scissors, slika))
    img = obrada(img)
    ob = obiljezja(img)
    x.append(ob)
    y.append(2)

x = np.array(x)
y = np.array(y)


plt.figure()
plt.scatter(x[y == 0, 0], x[y == 0, 1])
plt.scatter(x[y == 1, 0], x[y == 1, 1])
plt.scatter(x[y == 2, 0], x[y == 2, 1])

plt.xlabel('Broj 4+ prelaza')
plt.ylabel('Prosjecna visina')
plt.legend(['rock', 'paper', 'scissors'])
plt.show()


# 4) parametarska klasifikacija kvadratni bajes

from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

def parametri(Xtren, ytren):
    klase = np.unique(ytren)
    parametri = {}

    N = len(ytren)

    for k in klase:
        Xk = Xtren[ytren == k]

        mk = np.mean(Xk, axis=0)
        covk = np.cov(Xk, rowvar=False)

        prior = Xk.shape[0] / N

        parametri[k] = {
            'mean': mk,
            'kov': covk,
            'prior': prior
        }

    return parametri

def h(x, m, cov, prior):
    sinv = np.linalg.inv(cov)
    sdet = np.linalg.det(cov)

    a = x - m

    h = -0.5 * np.log(sdet) -0.5 * a.T @ sinv @ a + np.log(prior)

    return h

def klasifikuj_uzorak(x, parametri):
    najbolja_h = -np.inf
    najbolja_klasa = None

    for k in parametri:
        mk = parametri[k]['mean']
        covk = parametri[k]['kov']
        prior = parametri[k]['prior']

        hh = h(x, mk, covk, prior)

        if hh > najbolja_h:
            najbolja_h = hh
            najbolja_klasa = k

    return najbolja_klasa

def klasifikuj_skup(Xtest, parametri):
    ypred = []

    for x in Xtest:
        klasa = klasifikuj_uzorak(x, parametri)
        ypred.append(klasa)

    return np.array(ypred)

# 5) podjela na trening i test skup

from sklearn.model_selection import train_test_split

xtren, xtest, ytren, ytest = train_test_split(x,y, test_size = 0.2, random_state=45, stratify=y)


# 6) klasifikacija i crtanje

params = parametri(xtren, ytren)
ypred = klasifikuj_skup(xtest, params)

acc = accuracy_score(ytest, ypred)
cm = confusion_matrix(ytest, ypred)

print('Accuracy:', acc)

ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['rock', 'paper', 'scissors']).plot()
plt.show()

def nacrtaj_diskriminaciju(X, y, parametri):
    x1min, x1max = X[:, 0].min() - 0.2, X[:, 0].max() + 0.2
    x2min, x2max = X[:, 1].min() - 0.2, X[:, 1].max() + 0.2

    xx1, xx2 = np.meshgrid(np.linspace(x1min, x1max, 400), np.linspace(x2min, x2max, 400))

    mreza = np.c_[xx1.ravel(), xx2.ravel()]
    Z = np.array([klasifikuj_uzorak(t, parametri) for t in mreza]).reshape(xx1.shape)

    boje = ['red', 'green', 'blue']
    klase = ['rock', 'paper', 'scissors']

    plt.figure()

    # regije i granice
    plt.contourf(xx1, xx2, Z, levels=[-0.5, 0.5, 1.5, 2.5], colors=['lightcoral', 'lightgreen', 'lightblue'], alpha=0.4)
    plt.contour(xx1, xx2, Z, levels=[0.5, 1.5], colors='k', linewidths=1)

    #odbirci
    for k in range(3):
        plt.scatter(X[y == k, 0], X[y == k, 1], color=boje[k], label=klase[k], edgecolors='k', s=35)


    plt.xlabel('Broj 4+ prelaza')
    plt.ylabel('f2')
    plt.title('Kvadratni Bajesov parametarksi estimator')
    plt.legend()
    plt.grid()
    plt.show()

nacrtaj_diskriminaciju(x, y, params)



# c) postupak za najseparabilnije klase (rock i scissors)

x2 = x[((y == 0) | (y == 2))]
y2 = y[((y == 0) | (y == 2))]

plt.figure()
plt.scatter(x2[y2 == 0, 0], x2[y2 == 0, 1])
plt.scatter(x2[y2 == 2, 0], x2[y2 == 2, 1])

plt.xlabel('Broj 4+ prelaza')
plt.ylabel('Prosjecna visina')
plt.legend(['rock', 'scissors'])
plt.show()

xtren, xtest, ytren, ytest = train_test_split(x2, y2, test_size=0.2, random_state=45, stratify=y2)

params = parametri(xtren, ytren)
ypred = klasifikuj_skup(xtest, params)

acc = accuracy_score(ytest, ypred)
cm = confusion_matrix(ytest, ypred)

print('Rock vs scissors accuracy:', acc)

ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['rock', 'scissors']).plot()
plt.show()

def nacrtaj_diskriminaciju2(X, y, parametri):
    x1min, x1max = X[:, 0].min() - 0.2, X[:, 0].max() + 0.2
    x2min, x2max = X[:, 1].min() - 0.2, X[:, 1].max() + 0.2

    xx1, xx2 = np.meshgrid(np.linspace(x1min, x1max, 400), np.linspace(x2min, x2max, 400))

    mreza = np.c_[xx1.ravel(), xx2.ravel()]
    Z = np.array([klasifikuj_uzorak(t, parametri) for t in mreza]).reshape(xx1.shape)

    plt.figure()
    plt.contourf(xx1, xx2, Z, levels=[-0.5, 1.7, 2.5], colors=['lightcoral', 'lightblue'], alpha=0.4)
    plt.contour(xx1, xx2, Z, levels=[1], colors='k', linewidths=1)
    plt.scatter(X[y == 0, 0], X[y == 0, 1], color='red', label='rock', edgecolors='k', s=35)
    plt.scatter(X[y == 2, 0], X[y == 2, 1], color='blue', label='scissors', edgecolors='k', s=35)
    plt.xlabel('Broj 4+ prelaza')
    plt.ylabel('f2')
    plt.title('Kvadratni Bayes: rock vs scissors')
    plt.legend()
    plt.grid()
    plt.show()


nacrtaj_diskriminaciju2(x2,y2, params)

# historgrami
plt.figure()
plt.hist(x2[y2 == 0, 0], alpha=0.8)
plt.hist(x2[y2 == 2, 0],  alpha=0.8)
plt.xlabel('Broj 4+ prelaza')
plt.ylabel('Broj odbiraka')
plt.legend(['rock', 'scissors'])
plt.show()

plt.figure()
plt.hist(x2[y2 == 0, 1], alpha=0.8)
plt.hist(x2[y2 == 2, 1], alpha=0.8)
plt.xlabel('Prosjecna visina')
plt.ylabel('Broj odbiraka')
plt.legend(['rock', 'scissors'])
plt.show()