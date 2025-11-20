# Projet DASH - EPL Data Analysis

Ce projet a été réalisé dans le cadre du module **Data Analysis** du Master 2 TIW à l'Université Lyon 1. Il s'agit d'une application interactive de visualisation et d'analyse de données de la Premier League anglaise, développée avec Dash et Plotly.

---

## 📊 À propos du Dataset

### Description
Le dataset contient des statistiques détaillées de **plus de 9 000 matchs** de la **English Premier League (EPL)** couvrant la période **2000-2025**. Chaque match comprend plus de 20 variables pour une analyse approfondie.

### Variables principales
| Catégorie | Variables |
|-----------|-----------|
| **Informations générales** | Saison, Date du match, Équipe à domicile, Équipe à l'extérieur |
| **Résultats** | Buts mi-temps/temps plein, Résultat final (Victoire domicile/extérieur/Nul) |
| **Statistiques offensives** | Tirs totaux, Tirs cadrés, Corners |
| **Statistiques défensives** | Fautes commises |
| **Discipline** | Cartons jaunes, Cartons rouges |

### Analyses possibles
- Performance des équipes à domicile vs à l'extérieur
- Évolution temporelle des statistiques sur 25 ans
- Corrélations entre tirs, buts et résultats
- Clustering de matchs par caractéristiques similaires
- Analyse de réseaux entre équipes

**Source** : [Kaggle - EPL Match Data 2000-2025](https://www.kaggle.com/datasets/marcohuiii/english-premier-league-epl-match-data-2000-2025)

---

## 🚀 Installation et Démarrage

### Prérequis
- **Python 3.7** ou supérieur
- pip (gestionnaire de packages Python)

### Installation des dépendances
```bash
pip install dash dash-bootstrap-components pandas numpy plotly seaborn matplotlib scipy scikit-learn networkx python-dateutil
```

### Lancement de l'application
```bash
python3 app.py
```

L'application sera accessible à l'adresse : **http://127.0.0.1:8050/**

---

## 🎯 Fonctionnalités

### Navigation par sections
L'application offre 8 sections d'analyse accessibles via une sidebar :

1. **Vue d'ensemble** - Résumé du dataset et statistiques clés
2. **Statistiques** - Analyses descriptives avancées et tests de normalité
3. **Football** - Analyses spécifiques (avantage domicile, efficacité offensive)
4. **Corrélations** - Matrices de corrélation (Pearson, Spearman)
5. **Clustering** - K-Means, DBSCAN, Gaussian Mixture Models
6. **Réduction de dimension** - PCA, t-SNE
7. **Analyse de graphe** - NetworkX pour relations entre équipes
8. **Visualisations interactives** - Graphiques personnalisables

### Technologies utilisées
- **Dash & Plotly** : Visualisations interactives
- **Pandas & NumPy** : Manipulation de données
- **Scikit-learn** : Machine Learning (clustering, PCA)
- **NetworkX** : Analyse de graphes
- **SciPy** : Tests statistiques

---

## 👥 Auteurs

- **Amine NEDJAR**  
- **Ahmed BOUHZILA**  
- **Mohamed Hamed MOHAMED AHMED**  

**Université Lyon 1** - Master 2 TIW  
Module : Data Analysis  
Année académique : 2025-2026

---

## 📄 Copyright et Licence

Les données utilisées dans ce projet proviennent de [Kaggle](https://www.kaggle.com/datasets/marcohuiii/english-premier-league-epl-match-data-2000-2025).  
Elles sont soumises aux conditions d'utilisation de la plateforme Kaggle et à celles définies par le fournisseur des données.
