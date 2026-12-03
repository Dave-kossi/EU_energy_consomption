"""
Clustering des pays européens selon leur profil électrique, et projection TCAC à 2050.

Variables : intensité carbone (gCO2/kWh), part des renouvelables (%), part du fossile (%).
- K-Means sur variables standardisées ; k choisi par le score de silhouette.
- Classification hiérarchique ascendante (Ward) avec le même k, pour vérifier la stabilité :
  l'indice de Rand ajusté (ARI) mesure l'accord entre les deux partitions (1 = identiques).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

VARIABLES = ["intensite_c", "part_renouv", "part_fossile"]
# k = 2 ne fait que séparer « vert » et « fossile » ; on cherche au moins 3 profils.
# Sur les données OWID 2023 : silhouette k=2 : 0,443, k=3 : 0,433 (quasi égale),
# mais l'accord K-Means / CAH passe de 0,26 (k=2) à 0,92 (k=3) : k=3 est bien plus stable.
K_CANDIDATS = range(3, 7)


def nommer(centre: pd.Series) -> str:
    """Nom lisible d'un cluster, d'après son centre (unités d'origine)."""
    if centre["part_renouv"] >= 50:
        return "🌿 Pionniers Verts"
    if centre["part_fossile"] >= 50:
        return "🏭 Dépendants Fossiles"
    if centre["intensite_c"] < 150:
        return "⚛️ Champions Nucléaires"  # bas carbone sans majorité renouvelable
    return "🔄 En Transition"


def clusteriser(recent: pd.DataFrame, k: int | None = None, seed: int = 42) -> dict:
    """
    `recent` : une ligne par pays (dernière année). Les pays sans intensité carbone
    renseignée sont exclus plutôt que comptés à 0, ce qui fausserait les centres.
    """
    data = recent[(recent["intensite_c"] > 0) & recent[VARIABLES].notna().all(axis=1)].copy()
    X = StandardScaler().fit_transform(data[VARIABLES])

    silhouettes = {}
    for kc in K_CANDIDATS:
        if kc >= len(data):
            break
        labels = KMeans(n_clusters=kc, n_init=20, random_state=seed).fit_predict(X)
        silhouettes[kc] = silhouette_score(X, labels)
    k = k or max(silhouettes, key=silhouettes.get)

    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)
    data["cluster_id"] = km.labels_

    Z = linkage(X, method="ward")
    data["cluster_cah"] = fcluster(Z, t=k, criterion="maxclust") - 1
    ari = adjusted_rand_score(data["cluster_id"], data["cluster_cah"])

    centres = data.groupby("cluster_id")[VARIABLES].mean()
    noms = {cid: nommer(c) for cid, c in centres.iterrows()}
    # Deux clusters peuvent recevoir le même nom : on les distingue au lieu de les fusionner.
    vus: dict[str, int] = {}
    for cid in sorted(noms, key=lambda c: centres.loc[c, "intensite_c"]):
        n = noms[cid]
        vus[n] = vus.get(n, 0) + 1
        if vus[n] > 1:
            noms[cid] = f"{n} ({vus[n]})"
    data["cluster"] = data["cluster_id"].map(noms)

    return {
        "affectations": data[["pays", "cluster", "cluster_id", "cluster_cah"]],
        "k": k,
        "silhouettes": pd.Series(silhouettes, name="silhouette"),
        "ari_kmeans_cah": ari,
        "centres": centres.rename(index=noms).round(1),
        "linkage": Z,
        "labels_pays": data["pays"].tolist(),
    }


def projeter_tcac(valeur_depart: float, tcac_pct: float, annee_depart: int, annee_fin: int = 2050):
    """Production future si le TCAC observé se maintenait : V × (1 + TCAC)^(années)."""
    annees = np.arange(annee_depart, annee_fin + 1)
    return annees, valeur_depart * (1 + tcac_pct / 100) ** (annees - annee_depart)
