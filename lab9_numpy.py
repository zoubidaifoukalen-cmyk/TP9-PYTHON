"""Lab 9 : introduction à NumPy.

Installation (une seule fois, dans le terminal) :
    pip install numpy
"""

import json

import numpy as np

print("NumPy version :", np.__version__)


# ---------------------------------------------------------------
# Bloc 1 : liste Python [0]*6 vs np.zeros(6)
# Objectif : comparer le type et les opérations possibles.
# ---------------------------------------------------------------
print("\n=== 1. Liste vs tableau NumPy ===")
alist = [0] * 6
azeros = np.zeros(6)

print("Liste        :", alist, type(alist))
print("np.zeros     :", azeros, type(azeros), "dtype =", azeros.dtype)

# Sur une liste, * répète et + concatène : ce n'est PAS du calcul.
print("alist * 2    :", alist * 2)      # 12 éléments (répétition)
print("alist + [1]  :", alist + [1])    # concaténation

# Sur un tableau NumPy, les opérations sont vectorisées (élément par élément).
print("azeros + 1   :", azeros + 1)     # [1. 1. 1. 1. 1. 1.]
print("azeros * 2   :", azeros * 2)

# Une liste ne sait pas faire "liste + 1" :
try:
    alist + 1
except TypeError as erreur:
    print("alist + 1    -> TypeError :", erreur)

# Différences à retenir :
# - liste : éléments de types mélangeables, calcul à coups de boucles ;
# - ndarray : un seul dtype (ici float64), calcul vectorisé, bien plus rapide.


# ---------------------------------------------------------------
# Bloc 2 : np.linspace et les bornes
# Objectif : comprendre pourquoi 0 et 1 sont inclus.
# ---------------------------------------------------------------
print("\n=== 2. linspace ===")
print("linspace(0, 1, 5)                  :", np.linspace(0, 1, 5))
print("linspace(0, 1, 5, endpoint=False)  :", np.linspace(0, 1, 5, endpoint=False))
print("arange(0, 1, 0.25) (stop exclu)    :", np.arange(0, 1, 0.25))

# linspace(start, stop, num) renvoie `num` points régulièrement espacés
# sur l'intervalle FERMÉ [start, stop] : le paramètre endpoint vaut True
# par défaut. Avec 5 points, on a 4 intervalles de 0.25.
# arange, lui, exclut la borne de fin (comme range).


# ---------------------------------------------------------------
# Bloc 3 : création de tableaux 1D / 2D, dimensions et types
# Objectif : inspecter ndim, shape, size et dtype.
# ---------------------------------------------------------------
print("\n=== 3. Création et inspection ===")
a1 = np.array([1, 2, 3, 4])
a2 = np.array([[1, 2, 3], [4, 5, 6]])
reel = np.array([1, 2, 3], dtype=float)

for nom, t in [("a1", a1), ("a2", a2), ("reel", reel)]:
    print(f"{nom}: ndim={t.ndim}, shape={t.shape}, size={t.size}, dtype={t.dtype}")

print("ones((2, 3))  :\n", np.ones((2, 3)))
print("arange(0, 10, 2):", np.arange(0, 10, 2))


# ---------------------------------------------------------------
# Bloc 4 : reshape et erreurs
# Objectif : transformer la forme, et voir l'erreur d'un reshape impossible.
# ---------------------------------------------------------------
print("\n=== 4. reshape ===")
t9 = np.arange(9)
print("reshape(3, 3) :\n", t9.reshape(3, 3))
print("reshape(-1, 3) (NumPy calcule la dimension) :\n", t9.reshape(-1, 3))

# 4 x 3 = 12 cases, mais le tableau n'a que 9 éléments -> ValueError.
try:
    t9.reshape(4, 3)
except ValueError as erreur:
    print("reshape(4, 3) -> ValueError :", erreur)

# Règle : le produit des dimensions doit être égal à la taille du tableau.


# ---------------------------------------------------------------
# Bloc 5 : tableau <-> liste Python <-> JSON
# Objectif : sauvegarder un tableau en JSON et le recharger.
# ---------------------------------------------------------------
print("\n=== 5. tolist et JSON ===")
tableau = np.array([[1, 2, 3], [4, 5, 6]])

liste = tableau.tolist()            # ndarray -> liste Python (de listes)
print("tolist()     :", liste, type(liste))

texte_json = json.dumps(liste)      # liste -> chaîne JSON
print("JSON         :", texte_json)

# Directement json.dumps(tableau) échoue : ndarray n'est pas sérialisable.
try:
    json.dumps(tableau)
except TypeError as erreur:
    print("json.dumps(tableau) -> TypeError :", erreur)

relu = np.array(json.loads(texte_json))   # JSON -> liste -> ndarray
print("rechargé     :\n", relu)
print("identique    :", np.array_equal(tableau, relu))

# Sauvegarde réelle dans un fichier :
with open("tableau.json", "w", encoding="utf-8") as f:
    json.dump(tableau.tolist(), f)
with open("tableau.json", encoding="utf-8") as f:
    depuis_fichier = np.array(json.load(f))
print("depuis fichier :", depuis_fichier.tolist())


# ---------------------------------------------------------------
# Bloc 6 : pour aller plus loin
# Objectif : calculs vectorisés, axis, slicing et masques booléens.
# ---------------------------------------------------------------
print("\n=== 6. Pour aller plus loin ===")
notes = np.array([[12, 9, 15],
                  [8, 17, 13],
                  [19, 10, 11]])

print("sum total          :", notes.sum())
print("mean total         :", round(notes.mean(), 2))
print("mean par colonne   :", notes.mean(axis=0))   # axis=0 : on descend les lignes
print("mean par ligne     :", notes.mean(axis=1))   # axis=1 : on traverse les colonnes

print("1re ligne          :", notes[0])
print("1re colonne        :", notes[:, 0])
print("sous-tableau 2x2   :\n", notes[:2, :2])

masque = notes >= 12                                 # tableau de booléens
print("masque >= 12       :\n", masque)
print("notes >= 12        :", notes[masque])
print("nombre de notes >= 12 :", masque.sum())

# Pour aller encore plus loin : pandas s'appuie sur NumPy pour manipuler
# des tableaux étiquetés (DataFrame), comme un tableur dans Python.
