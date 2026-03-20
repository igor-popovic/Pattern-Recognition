import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal

N = 500

P11, P12 = 0.6, 0.4
P21, P22 = 0.5, 0.5

M11 = np.array([0.3, 1.7])
M12 = np.array([2.2, 0.6])
M21 = np.array([2.8, 3.3])
M22 = np.array([4.5, 1.5])

S11 = np.array([[1.1, 0.3],[0.3, 1.2]])
S12 = np.array([[0.85, -0.4],[-0.4, 0.7]])
S21 = np.array([[1.0, 0.55],[0.55, 1.2]])
S22 = np.array([[0.75, 0.35],[0.35, 0.9]])

PW1 = 0.5
PW2 = 0.5


# a) generisanje odbiraka

ind1 = np.random.choice([0, 1], size=N, p=[P11, P12])
X1 = np.zeros((N, 2))

X1[ind1 == 0] = np.random.multivariate_normal(M11, S11, np.sum(ind1 == 0))
X1[ind1 == 1] = np.random.multivariate_normal(M12, S12, np.sum(ind1 == 1))


ind2 = np.random.choice([0, 1], size=N, p=[P21, P22])
X2 = np.zeros((N, 2))

X2[ind2 == 0] = np.random.multivariate_normal(M21, S21, np.sum(ind2 == 0))
X2[ind2 == 1] = np.random.multivariate_normal(M22, S22, np.sum(ind2 == 1))


plt.figure()
plt.scatter(X1[:, 0], X1[:, 1], s=18)
plt.scatter(X2[:, 0], X2[:, 1], s=18)
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Odbirci bimodalnih klasa')
plt.legend(['w1', 'w2'])
plt.show()

# komponente normalnih raspodjela
rv11 = multivariate_normal(mean=M11, cov=S11)
rv12 = multivariate_normal(mean=M12, cov=S12)
rv21 = multivariate_normal(mean=M21, cov=S21)
rv22 = multivariate_normal(mean=M22, cov=S22)

def pxw1(x):
    return P11 * rv11.pdf(x) + P12 * rv12.pdf(x) # p(x|w1)

def pxw2(x):
    return P21 * rv21.pdf(x) + P22 * rv22.pdf(x) # p(x|w2)


# b) teorijske gustine vs realne gustine + histogram

X = np.vstack([X1, X2]) # vertikalno spajanje
xmin, ymin = X.min(axis=0) - 2.0
xmax, ymax = X.max(axis=0) + 2.0

xx, yy = np.meshgrid(np.linspace(xmin, xmax, 300), np.linspace(ymin, ymax, 300))
grid = np.column_stack([xx.ravel(), yy.ravel()])

P1grid = pxw1(grid)
P1grid = P1grid.reshape(xx.shape)
P2grid = pxw2(grid)
P2grid = P2grid.reshape(xx.shape)

plt.figure()
plt.hist2d(X1[:, 0], X1[:, 1], cmap = 'Reds', alpha=0.5)
plt.hist2d(X2[:, 0], X2[:, 1], cmap = 'Blues', alpha=0.5)
plt.contour(xx, yy, P1grid, colors = 'red', levels=8)
plt.contour(xx, yy, P2grid, colors = 'blue', levels=8)
plt.title('2D histogrami i teorijske gustine obje klase')
plt.xlabel('x1')
plt.ylabel('x2')
plt.grid()
plt.show()


plt.figure()
plt.plot(X1[:, 0], X1[:, 1], 'r.', alpha=0.5)
plt.plot(X2[:, 0], X2[:, 1], 'b.', alpha=0.5)
plt.contour(xx, yy, P1grid, levels=8, colors='red')
plt.contour(xx, yy, P2grid, levels=8, colors='blue')
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('Odbirci i d2 konture')
plt.grid()
plt.show()

# 3D

#klasa 1

hist1, x1gran, x2gran = np.histogram2d(X1[:, 0], X1[:, 1], bins=25, density=True)
x1pos, x2pos = np.meshgrid(x1gran[:-1], x2gran[:-1], indexing='ij')
x1pos = x1pos.ravel()
x2pos = x2pos.ravel()
zpos = np.zeros_like(x1pos) #nivo osnove histogram binova

dx1 = (x1gran[1] - x1gran[0]) * np.ones_like(x1pos)  # sirina bina po x1-osi
dx2 = (x2gran[1] - x2gran[0]) * np.ones_like(x2pos)  #sirina bina po x2-osi
dz1 = hist1.ravel()

plt.figure(figsize=(7,10))
plt.subplot(2, 1, 1, projection='3d')
plt.gca().plot_surface(xx, yy, P1grid, cmap='viridis', edgecolor='none', alpha=0.9)
plt.title('Klasa $\omega_1$ - teorijski fgv')
plt.xlabel('x1')
plt.ylabel('x2')
plt.gca().set_zlabel('p(x|$\omega_1$)')
plt.subplot(2, 1, 2, projection='3d')
plt.gca().bar3d(x1pos, x2pos, zpos, dx1, dx2, dz1, shade=True, alpha=0.8)
plt.title('Klasa $\omega_1$ - 3D histogram')
plt.xlabel('x1')
plt.ylabel('x2')
plt.gca().set_zlabel('gustina')
plt.tight_layout()
plt.show()

# klasa 2
hist1, x1gran, x2gran = np.histogram2d(X2[:, 0], X2[:, 1], bins=25, density=True)
x1pos, x2pos = np.meshgrid(x1gran[:-1], x2gran[:-1], indexing='ij')
x1pos = x1pos.ravel()
x2pos = x2pos.ravel()
zpos = np.zeros_like(x1pos) #nivo osnove histogram binova

dx1 = (x1gran[1] - x1gran[0]) * np.ones_like(x1pos)  # sirina bina po x1-osi
dx2 = (x2gran[1] - x2gran[0]) * np.ones_like(x2pos)  #sirina bina po x2-osi
dz1 = hist1.ravel()

plt.figure(figsize=(7,10))
plt.subplot(2, 1, 1, projection='3d')
plt.gca().plot_surface(xx, yy, P2grid, cmap='viridis', edgecolor='none', alpha=0.9)
plt.title('Klasa $\omega_2$ - teorijski fgv')
plt.xlabel('x1')
plt.ylabel('x2')
plt.gca().set_zlabel('p(x|$\omega_2$)')
plt.subplot(2, 1, 2, projection='3d')
plt.gca().bar3d(x1pos, x2pos, zpos, dx1, dx2, dz1, shade=True, alpha=0.8)
plt.title('Klasa $\omega_2$ - 3D histogram')
plt.xlabel('x1')
plt.ylabel('x2')
plt.gca().set_zlabel('gustina')
plt.tight_layout()
plt.show()


# c) BMVG

def vjerodostojnost(x):
    return pxw1(x) / pxw2(x) # L>1 => pripada prvoj klasi, inace druga

def bajes_min_vjv_greske(X):
    h1 = pxw1(X) * PW1 #aposteriori prvoj
    h2 = pxw2(X) * PW2 #aposteriori drugoj
    return np.where(h1 > h2, 1, 2)

pred1 = bajes_min_vjv_greske(X1) #klasifikacija u prvu (x1 su iz prve)
pred2 = bajes_min_vjv_greske(X2) # isto...

eps1 = np.mean(pred1 == 2)   # greska prve vrste
eps2 = np.mean(pred2 == 1)   # greska druge vrste
eps = (eps1 + eps2)/2

print('BAJES MINIMALNA VJEROVATNOCA GRESKE:')
print(f'Greska prvog tipa eps1 = {eps1:.4f}')
print(f'Greska drugog tipa eps2 = {eps2:.4f}')
print(f'Ukupna greska eps = {eps:.4f}')


# diskriminaciona kriva
h = P1grid * PW1 - P2grid * PW2

plt.figure()
plt.scatter(X1[:, 0], X1[:, 1], c = 'r', alpha=0.6)
plt.scatter(X2[:, 0], X2[:, 1], c = 'b', alpha=0.6)
plt.contour(xx, yy, h, levels=[0], linewidths=2)
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('h(x) za BMVG')
plt.grid()
plt.show()


# Monte Karlo aproksimacija stvarnih eps1 i eps2

Nveliko = 1000000

ind1s = np.random.choice([0, 1], size=Nveliko, p=[P11, P12])
X1s = np.zeros((Nveliko, 2))

X1s[ind1s == 0] = np.random.multivariate_normal(M11, S11, np.sum(ind1s == 0))
X1s[ind1s == 1] = np.random.multivariate_normal(M12, S12, np.sum(ind1s == 1))


ind2s = np.random.choice([0, 1], size=Nveliko, p=[P21, P22])
X2s = np.zeros((Nveliko, 2))

X2s[ind2s == 0] = np.random.multivariate_normal(M21, S21, np.sum(ind2s == 0))
X2s[ind2s == 1] = np.random.multivariate_normal(M22, S22, np.sum(ind2s == 1))


pred1s = bajes_min_vjv_greske(X1s)
pred2s = bajes_min_vjv_greske(X2s)
eps1s = np.mean(pred1s == 2)
eps2s = np.mean(pred2s == 1)
epss = (eps1s + eps2s)/2

print('Monte Carlo procjena teorijskih gresaka:')
print(f'eps1 = {eps1s:.4f}')
print(f'eps2 = {eps2s:.4f}')
print(f'eps = {epss:.4f}')


# d) Bajes minimalna cijena
c11, c22 = 0, 0
c12, c21 = 10, 1

prag = PW2 * (c12 - c22)/ PW1 /(c21 - c11)

def bajes_min_cijena(X):
    L = vjerodostojnost(X)
    return np.where(L > prag, 1, 2)

pred1 = bajes_min_cijena(X1)
pred2 = bajes_min_cijena(X2)

eps1 = np.mean(pred1 == 2)
eps2 = np.mean(pred2 == 1)

print('BAJES MINIMALNA CIJENA:')
print(f'eps1 = {eps1:.4f}')
print(f'eps2 = {eps2:.4f}')

LRgrid = P1grid/P2grid
plt.figure()
plt.scatter(X1[:, 0], X1[:, 1], c='r', alpha=0.6)
plt.scatter(X2[:, 0], X2[:, 1], c='b', alpha=0.6)
plt.contour(xx, yy, LRgrid, levels=[prag], linewidths=2)
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('h(x) za BMC')
plt.grid()
plt.show()

# e) Nojman Pirsonov test

eps0 = 2*eps
print(f'eps0 = 2*eps = {eps0:.4f}')

h = P1grid / P2grid

#eksperimentalno odredjivanje praga mi
mi = np.arange(0.01, 20, 0.01)
eps2_np = np.zeros(len(mi))

# povrsina jednog polja u mrezi je dx*dy
dx = xx[0,1] - xx[0,0]
dy = yy[1,0] - yy[0,0]

for m in range(len(mi)):
    R1 = h > mi[m]  # region gdje odlucujemo w1
    eps2_np[m] = np.sum(P2grid[R1]) * dx * dy # aproksimacija kao suma gresaka unutar svih polja R1 * povrsina polja

ind = np.where(eps2_np <= eps0)[0]
miopt = mi[ind[0]] # najmanji prag koji zadovoljava eps2 <= eps0

print(f'mi = {miopt:.4f}')
print(f'eps2 = {eps2_np[ind[0]]:.4f}')

def nojman_pirson(X):
    L = vjerodostojnost(X)
    return np.where(L > miopt, 1, 2)

pred1np = nojman_pirson(X1)
pred2np = nojman_pirson(X2)

eps1np = np.mean(pred1np == 2)
eps2np = np.mean(pred2np == 1)

print('NOJMAN-PIRSON:')
print(f'eps1 = {eps1np:.4f}')
print(f'eps2 = {eps2np:.4f}')

plt.figure()
plt.scatter(X1[:,0], X1[:,1], c='r', alpha=0.6)
plt.scatter(X2[:,0], X2[:,1], c='b', alpha=0.6)
plt.contour(xx, yy, h, levels=[miopt], colors='k', linewidths=2)
plt.xlabel('x1')
plt.ylabel('x2')
plt.title('h(x) za Nojman-Pirsonov klasifikator')
plt.grid()
plt.show()


# e) Valdov test

def odbirak_iz_w1():
    if np.random.rand() < P11:
        return np.random.multivariate_normal(M11, S11)
    else:
        return np.random.multivariate_normal(M12, S12)

def odbirak_iz_w2():
    if np.random.rand() < P21:
        return np.random.multivariate_normal(M21, S21)
    else:
        return np.random.multivariate_normal(M22, S22)

def wald(stvarna_klasa, eps1, eps2, max):
    A = np.log((1 - eps2) / eps1)
    B = np.log(eps2 / (1 - eps1))
    S = 0.0

    for n in range(1, max + 1):
        if stvarna_klasa == 1:
            x = odbirak_iz_w1()
        else:
            x = odbirak_iz_w2()

        S += np.log(pxw1(x) / pxw2(x))

        if S >= A:
            return n, 1
        elif S <= B:
            return n, 2

    return max, 1 if S > 0 else max, 2


# srednji broj odbiraka u funkciji eps1 i eps2

eps1sr = np.linspace(0.02, 0.4, 50)
Nw1 = []
Nw2 = []

for a in eps1sr:
    Ns1 = []
    Ns2 = []
    for i in range(1000):
        n1, _ = wald(1, a, 0.1, 1000)
        n2, _ = wald(2, a, 0.1, 1000)
        Ns1.append(n1)
        Ns2.append(n2)
    Nw1.append(np.mean(Ns1))
    Nw2.append(np.mean(Ns2))

plt.figure()
plt.plot(eps1sr, Nw1, 'o-')
plt.plot(eps1sr, Nw2, 's-')
plt.xlabel(r'$\varepsilon_1$')
plt.ylabel('Broj odbiraka')
plt.title('Zavisnost broja odbiraka od greske prvog tipa')
plt.grid()
plt.legend([r'N | $\Omega_1$', r'N | $\Omega_2$'])
plt.show()


eps2sr = np.linspace(0.02, 0.4, 50)
Nw1 = []
Nw2 = []

for a in eps2sr:
    Ns1 = []
    Ns2 = []
    for i in range(1000):
        n1, _ = wald(1, 0.1, a, 1000)
        n2, _ = wald(2, 0.1, a, 1000)
        Ns1.append(n1)
        Ns2.append(n2)
    Nw1.append(np.mean(Ns1))
    Nw2.append(np.mean(Ns2))

plt.figure()
plt.plot(eps2sr, Nw1, 'o-')
plt.plot(eps2sr, Nw2, 's-')
plt.xlabel(r'$\varepsilon_2$')
plt.ylabel('Broj odbiraka')
plt.title('Zavisnost broja odbiraka od greske drugog tipa')
plt.grid()
plt.legend([r'N | $\Omega_1$', r'N | $\Omega_2$'])
plt.show()

