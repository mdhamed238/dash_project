from dash import Dash, html, dcc, dash_table, callback
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output, State
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import BayesianGaussianMixture
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import networkx as nx
import warnings
warnings.filterwarnings('ignore')
from threading import Timer
import os
import webbrowser

# ============================================================================
# CHARGEMENT ET PRÉPARATION DES DONNÉES
# ============================================================================

print("📊 Chargement des données EPL...")
df_original = pd.read_csv('epl_final.csv')

print("\n🧹 Nettoyage et préparation des données...")
df = df_original.copy()

# Convertir la date
df['MatchDate'] = pd.to_datetime(df['MatchDate'])
df['Year'] = df['MatchDate'].dt.year
df['Month'] = df['MatchDate'].dt.month

# Variables numériques
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

# Nettoyage
df_clean = df.dropna(thresh=len(df.columns)*0.7)
for col in numeric_columns:
    if df_clean[col].isnull().sum() > 0:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)

# ============================================================================
# ANALYSES STATISTIQUES SPÉCIFIQUES AU FOOTBALL
# ============================================================================

print("\n⚽ Analyses spécifiques au football...")

# 1. Avantage du domicile
home_wins = len(df_clean[df_clean['FullTimeResult'] == 'H'])
away_wins = len(df_clean[df_clean['FullTimeResult'] == 'A'])
draws = len(df_clean[df_clean['FullTimeResult'] == 'D'])
home_advantage = (home_wins / len(df_clean)) * 100

print(f"  Avantage domicile: {home_advantage:.1f}% de victoires à domicile")

# 2. Statistiques par équipe (performance domicile/extérieur)
teams = pd.concat([df_clean['HomeTeam'], df_clean['AwayTeam']]).unique()

team_stats = []
for team in teams:
    home_matches = df_clean[df_clean['HomeTeam'] == team]
    away_matches = df_clean[df_clean['AwayTeam'] == team]
    
    team_stats.append({
        'Team': team,
        'HomeWins': len(home_matches[home_matches['FullTimeResult'] == 'H']),
        'AwayWins': len(away_matches[away_matches['FullTimeResult'] == 'A']),
        'HomeGoals': home_matches['FullTimeHomeGoals'].sum(),
        'AwayGoals': away_matches['FullTimeAwayGoals'].sum(),
        'TotalMatches': len(home_matches) + len(away_matches),
        'AvgHomeShots': home_matches['HomeShots'].mean(),
        'AvgAwayShots': away_matches['AwayShots'].mean(),
    })

df_teams = pd.DataFrame(team_stats)
df_teams['TotalGoals'] = df_teams['HomeGoals'] + df_teams['AwayGoals']
df_teams['TotalWins'] = df_teams['HomeWins'] + df_teams['AwayWins']
df_teams['WinRate'] = (df_teams['TotalWins'] / df_teams['TotalMatches']) * 100
df_teams = df_teams.sort_values('WinRate', ascending=False)

# 3. Efficacité offensive (Goals / Shots)
df_clean['HomeEfficiency'] = df_clean['FullTimeHomeGoals'] / (df_clean['HomeShots'] + 0.1)
df_clean['AwayEfficiency'] = df_clean['FullTimeAwayGoals'] / (df_clean['AwayShots'] + 0.1)

# 4. Tendances par saison
season_stats = df_clean.groupby('Season').agg({
    'FullTimeHomeGoals': 'mean',
    'FullTimeAwayGoals': 'mean',
    'HomeShots': 'mean',
    'AwayShots': 'mean',
    'HomeYellowCards': 'mean',
    'HomeRedCards': 'mean'
}).reset_index()

# ============================================================================
# ANALYSES STATISTIQUES AVANCÉES
# ============================================================================

print("\n📊 Analyses statistiques avancées...")

# Colonnes pour l'analyse
analysis_columns = ['FullTimeHomeGoals', 'FullTimeAwayGoals', 'HomeShots', 'AwayShots',
                    'HomeShotsOnTarget', 'AwayShotsOnTarget', 'HomeCorners', 'AwayCorners',
                    'HomeFouls', 'AwayFouls']

# Statistiques manuelles
stats_dict = {}
for col in analysis_columns:
    stats_dict[col] = {
        'mean': np.mean(df_clean[col]),
        'variance': np.var(df_clean[col]),
        'std': np.std(df_clean[col]),
        'mad': np.mean(np.abs(df_clean[col] - np.mean(df_clean[col]))),
        'median': np.median(df_clean[col])
    }
stats_df = pd.DataFrame(stats_dict).T

# Test de normalité
normality_tests = {}
for col in analysis_columns[:5]:
    sample = df_clean[col].dropna().sample(min(5000, len(df_clean[col])))
    stat, p_value = stats.shapiro(sample)
    normality_tests[col] = {'statistic': stat, 'p_value': p_value, 'normal': p_value > 0.05}
normality_df = pd.DataFrame(normality_tests).T

# Corrélations
correlation_pearson = df_clean[analysis_columns].corr(method='pearson')
correlation_spearman = df_clean[analysis_columns].corr(method='spearman')

# Bootstrapping pour estimation de la moyenne des buts
print("\n🎲 Bootstrapping pour estimation de la moyenne des buts...")
n_bootstrap = 1000
bootstrap_means = []
for _ in range(n_bootstrap):
    sample = df_clean['FullTimeHomeGoals'].sample(len(df_clean), replace=True)
    bootstrap_means.append(sample.mean())
bootstrap_ci = np.percentile(bootstrap_means, [2.5, 97.5])
print(f"  IC 95% pour la moyenne des buts à domicile: [{bootstrap_ci[0]:.3f}, {bootstrap_ci[1]:.3f}]")

# ============================================================================
# CLUSTERING
# ============================================================================

print("\n🎯 Analyse de clustering...")

# Préparer les données
features_for_clustering = df_clean[analysis_columns].copy()
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features_for_clustering)

# K-Means avec différents K
n_clusters_range = range(2, 8)
kmeans_results = {}
silhouette_scores = []

for n in n_clusters_range:
    kmeans = KMeans(n_clusters=n, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features_scaled)
    score = silhouette_score(features_scaled, labels)
    silhouette_scores.append(score)
    kmeans_results[n] = {'model': kmeans, 'labels': labels, 'score': score}

best_k = max(kmeans_results.keys(), key=lambda k: kmeans_results[k]['score'])
df_clean['cluster_kmeans'] = kmeans_results[best_k]['labels']
print(f"  Meilleur K: {best_k} (Silhouette: {kmeans_results[best_k]['score']:.3f})")

# DBSCAN
dbscan = DBSCAN(eps=0.5, min_samples=5)
df_clean['cluster_dbscan'] = dbscan.fit_predict(features_scaled)
n_clusters_dbscan = len(set(df_clean['cluster_dbscan'])) - (1 if -1 in df_clean['cluster_dbscan'] else 0)

# GMM
gmm = BayesianGaussianMixture(n_components=best_k, random_state=42)
df_clean['cluster_gmm'] = gmm.fit_predict(features_scaled)

# ============================================================================
# RÉDUCTION DE DIMENSION
# ============================================================================

print("\n🗺️ Réduction de dimension...")

# PCA
pca = PCA(n_components=min(3, len(analysis_columns)))
pca_result = pca.fit_transform(features_scaled)
df_clean['pca_1'] = pca_result[:, 0]
df_clean['pca_2'] = pca_result[:, 1]
explained_variance = pca.explained_variance_ratio_

# t-SNE (sur échantillon pour performance)
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
sample_size = min(1000, len(df_clean))
tsne_result = tsne.fit_transform(features_scaled[:sample_size])
df_tsne = df_clean.iloc[:sample_size].copy()
df_tsne['tsne_1'] = tsne_result[:, 0]
df_tsne['tsne_2'] = tsne_result[:, 1]

# PCA manuel
X_centered = features_scaled - features_scaled.mean(axis=0)
cov_matrix = np.cov(X_centered.T)
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
idx = eigenvalues.argsort()[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]
pca_manual = np.dot(X_centered, eigenvectors[:, :2])

print(f"  PCA variance expliquée (2D): {sum(explained_variance[:2])*100:.1f}%")

# ============================================================================
# ANALYSE DE GRAPHE (matchs entre équipes)
# ============================================================================

print("\n🕸️ Analyse de graphe des matchs...")

# Créer un graphe NetworkX des matchs entre équipes
G = nx.Graph()

# Ajouter les équipes comme nœuds
for team in teams:
    G.add_node(team)

# Ajouter les arêtes (matchs entre équipes)
for _, row in df_clean.iterrows():
    if G.has_edge(row['HomeTeam'], row['AwayTeam']):
        G[row['HomeTeam']][row['AwayTeam']]['weight'] += 1
    else:
        G.add_edge(row['HomeTeam'], row['AwayTeam'], weight=1)

# Métriques du graphe
degrees = dict(G.degree())
betweenness = nx.betweenness_centrality(G)
closeness = nx.closeness_centrality(G)

# Ajouter au dataframe des équipes
df_teams['Degree'] = df_teams['Team'].map(degrees)
df_teams['Betweenness'] = df_teams['Team'].map(betweenness)
df_teams['Closeness'] = df_teams['Team'].map(closeness)

print(f"  Nombre de nœuds (équipes): {G.number_of_nodes()}")
print(f"  Nombre d'arêtes (connexions): {G.number_of_edges()}")
print(f"  Densité du graphe: {nx.density(G):.3f}")

# ============================================================================
# CRÉATION DU DASHBOARD AVEC SIDEBAR
# ============================================================================

print("\n🎨 Création du dashboard avec navigation latérale...")

app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.FONT_AWESOME], suppress_callback_exceptions=True)

# Styles pour la sidebar
SIDEBAR_STYLE = {
    "position": "fixed",
    "top": 0,
    "left": 0,
    "bottom": 0,
    "width": "16rem",
    "padding": "2rem 1rem",
    "background-color": "#2c3e50",
    "color": "white"
}

CONTENT_STYLE = {
    "margin-left": "18rem",
    "margin-right": "2rem",
    "padding": "2rem 1rem",
    "background-color": "#f8f9fa"
}

# Sidebar
sidebar = html.Div(
    [
        html.H2("⚽ EPL Analysis", className="display-6"),
        html.Hr(style={"borderColor": "white"}),
        html.P("Analyse complète du dataset", className="small"),
        dbc.Nav(
            [
                dbc.NavLink("🏠 Vue d'ensemble", href="/", active="exact", style={"color": "white"}),
                dbc.NavLink("📊 Statistiques", href="/stats", active="exact", style={"color": "white"}),
                dbc.NavLink("⚽ Football", href="/football", active="exact", style={"color": "white"}),
                dbc.NavLink("🔗 Corrélations", href="/correlations", active="exact", style={"color": "white"}),
                dbc.NavLink("🎯 Clustering", href="/clustering", active="exact", style={"color": "white"}),
                dbc.NavLink("🗺️ Réduction Dim.", href="/reduction", active="exact", style={"color": "white"}),
                dbc.NavLink("🕸️ Graphe", href="/graph", active="exact", style={"color": "white"}),
                dbc.NavLink("📈 Interactif", href="/interactive", active="exact", style={"color": "white"}),
            ],
            vertical=True,
            pills=True,
        ),
    ],
    style=SIDEBAR_STYLE,
)

# Contenu principal
content = html.Div(id="page-content", style=CONTENT_STYLE)

app.layout = html.Div([dcc.Location(id="url"), sidebar, content])

# ============================================================================
# PAGES DU DASHBOARD
# ============================================================================

def create_overview_page():
    """Page d'accueil avec vue d'ensemble"""
    return dbc.Container([
        html.H1("🏆 Analyse Complète du Dataset EPL", className="text-center mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H3("📊", className="text-center"),
                        html.H4(f"{len(df_clean):,}", className="text-center"),
                        html.P("Matchs analysés", className="text-center text-muted")
                    ])
                ], color="primary", outline=True)
            ], width=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H3("🏟️", className="text-center"),
                        html.H4(f"{len(teams)}", className="text-center"),
                        html.P("Équipes", className="text-center text-muted")
                    ])
                ], color="success", outline=True)
            ], width=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H3("📅", className="text-center"),
                        html.H4(f"{len(df_clean['Season'].unique())}", className="text-center"),
                        html.P("Saisons", className="text-center text-muted")
                    ])
                ], color="info", outline=True)
            ], width=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H3("⚽", className="text-center"),
                        html.H4(f"{df_clean['FullTimeHomeGoals'].sum() + df_clean['FullTimeAwayGoals'].sum():.0f}", className="text-center"),
                        html.P("Buts totaux", className="text-center text-muted")
                    ])
                ], color="warning", outline=True)
            ], width=3),
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📋 Résumé du Dataset", className="mb-3"),
                        html.P(f"✅ Période: {df_clean['Season'].min()} - {df_clean['Season'].max()}"),
                        html.P(f"✅ Variables numériques: {len(numeric_columns)}"),
                        html.P(f"✅ Avantage domicile: {home_advantage:.1f}%"),
                        html.P(f"✅ Moyenne buts/match: {(df_clean['FullTimeHomeGoals'].mean() + df_clean['FullTimeAwayGoals'].mean()):.2f}"),
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🎯 Analyses Disponibles", className="mb-3"),
                        html.P("📊 Statistiques descriptives avancées"),
                        html.P("⚽ Analyses spécifiques au football"),
                        html.P("🎯 Clustering (K-Means, DBSCAN, GMM)"),
                        html.P("🗺️ Réduction de dimension (PCA, t-SNE)"),
                        html.P("🕸️ Analyse de graphe NetworkX"),
                    ])
                ])
            ], width=6),
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📊 Distribution des Résultats", className="mb-3"),
                        dcc.Graph(
                            figure=px.pie(
                                values=[home_wins, away_wins, draws],
                                names=['Victoires Domicile', 'Victoires Extérieur', 'Matchs Nuls'],
                                title="Répartition des résultats",
                                color_discrete_sequence=['#1f77b4', '#ff7f0e', '#2ca02c']
                            )
                        )
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("⚽ Évolution Moyenne Buts/Match", className="mb-3"),
                        dcc.Graph(
                            figure=go.Figure([
                                go.Scatter(x=season_stats['Season'], 
                                          y=season_stats['FullTimeHomeGoals'],
                                          name='Domicile', mode='lines+markers'),
                                go.Scatter(x=season_stats['Season'],
                                          y=season_stats['FullTimeAwayGoals'],
                                          name='Extérieur', mode='lines+markers')
                            ]).update_layout(title="Buts moyens par saison", xaxis_title="Saison", yaxis_title="Buts moyens")
                        )
                    ])
                ])
            ], width=6),
        ])
    ], fluid=True)

def create_stats_page():
    """Page des statistiques descriptives"""
    return dbc.Container([
        html.H1("📊 Statistiques Descriptives", className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📐 Statistiques Manuelles", className="mb-3"),
                        dash_table.DataTable(
                            data=stats_df.reset_index().rename(columns={'index': 'Variable'}).to_dict('records'),
                            columns=[{"name": i, "id": i} for i in ['Variable', 'mean', 'variance', 'std', 'mad', 'median']],
                            style_table={'overflowX': 'auto'},
                            style_cell={'textAlign': 'left', 'padding': '10px', 'fontSize': 12},
                            style_header={'backgroundColor': '#2c3e50', 'color': 'white', 'fontWeight': 'bold'},
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': 'rgb(248, 248, 248)'}
                            ],
                            page_size=10
                        )
                    ])
                ])
            ], width=12)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🔬 Tests de Normalité (Shapiro-Wilk)", className="mb-3"),
                        dash_table.DataTable(
                            data=normality_df.reset_index().rename(columns={'index': 'Variable'}).to_dict('records'),
                            columns=[{"name": i, "id": i} for i in ['Variable', 'statistic', 'p_value', 'normal']],
                            style_table={'overflowX': 'auto'},
                            style_cell={'textAlign': 'left', 'padding': '10px'},
                            style_header={'backgroundColor': '#2c3e50', 'color': 'white', 'fontWeight': 'bold'},
                            style_data_conditional=[
                                {'if': {'row_index': 'odd'}, 'backgroundColor': 'rgb(248, 248, 248)'},
                                {'if': {'filter_query': '{normal} = True', 'column_id': 'normal'},
                                 'backgroundColor': '#d4edda', 'color': '#155724'},
                                {'if': {'filter_query': '{normal} = False', 'column_id': 'normal'},
                                 'backgroundColor': '#f8d7da', 'color': '#721c24'}
                            ]
                        )
                    ])
                ])
            ], width=12)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📊 Distributions (Histogrammes)", className="mb-3"),
                        dcc.Graph(
                            figure=make_subplots(
                                rows=2, cols=2,
                                subplot_titles=analysis_columns[:4]
                            ).add_trace(
                                go.Histogram(x=df_clean[analysis_columns[0]], name=analysis_columns[0]),
                                row=1, col=1
                            ).add_trace(
                                go.Histogram(x=df_clean[analysis_columns[1]], name=analysis_columns[1]),
                                row=1, col=2
                            ).add_trace(
                                go.Histogram(x=df_clean[analysis_columns[2]], name=analysis_columns[2]),
                                row=2, col=1
                            ).add_trace(
                                go.Histogram(x=df_clean[analysis_columns[3]], name=analysis_columns[3]),
                                row=2, col=2
                            ).update_layout(height=600, showlegend=False)
                        )
                    ])
                ])
            ], width=12)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🎲 Bootstrapping - Distribution des Moyennes", className="mb-3"),
                        html.P(f"Intervalle de confiance à 95%: [{bootstrap_ci[0]:.3f}, {bootstrap_ci[1]:.3f}]"),
                        dcc.Graph(
                            figure=px.histogram(
                                x=bootstrap_means,
                                nbins=50,
                                title="Distribution des moyennes bootstrappées (Buts à domicile)",
                                labels={'x': 'Moyenne', 'y': 'Fréquence'}
                            ).add_vline(x=bootstrap_ci[0], line_dash="dash", line_color="red", annotation_text="IC 2.5%")
                             .add_vline(x=bootstrap_ci[1], line_dash="dash", line_color="red", annotation_text="IC 97.5%")
                        )
                    ])
                ])
            ], width=12)
        ])
    ], fluid=True)

def create_football_page():
    """Page des analyses spécifiques au football"""
    return dbc.Container([
        html.H1("⚽ Analyses Spécifiques au Football", className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                html.Label("Sélectionner une équipe:"),
                dcc.Dropdown(
                    id='team-selector',
                    options=[{'label': team, 'value': team} for team in sorted(teams)],
                    value=df_teams.iloc[0]['Team'],
                    clearable=False
                )
            ], width=6),
            dbc.Col([
                html.Label("Sélectionner une saison:"),
                dcc.Dropdown(
                    id='season-selector',
                    options=[{'label': s, 'value': s} for s in sorted(df_clean['Season'].unique())],
                    value='All',
                    clearable=False
                )
            ], width=6)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🏆 Top 10 Équipes (Taux de Victoire)", className="mb-3"),
                        dcc.Graph(
                            figure=px.bar(
                                df_teams.head(10),
                                x='Team',
                                y='WinRate',
                                title="Taux de victoire des meilleures équipes",
                                labels={'WinRate': 'Taux de victoire (%)', 'Team': 'Équipe'},
                                color='WinRate',
                                color_continuous_scale='Blues'
                            )
                        )
                    ])
                ])
            ], width=12)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🏠 Performance Domicile vs Extérieur", className="mb-3"),
                        dcc.Graph(
                            id='team-home-away-chart'
                        )
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("⚽ Efficacité Offensive", className="mb-3"),
                        dcc.Graph(
                            figure=px.scatter(
                                df_clean.sample(min(1000, len(df_clean))),
                                x='HomeShots',
                                y='FullTimeHomeGoals',
                                trendline="ols",
                                title="Relation Tirs - Buts (Domicile)",
                                labels={'HomeShots': 'Tirs', 'FullTimeHomeGoals': 'Buts'},
                                opacity=0.5
                            )
                        )
                    ])
                ])
            ], width=6)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📈 Évolution Temporelle", className="mb-3"),
                        dcc.Graph(
                            figure=px.line(
                                season_stats,
                                x='Season',
                                y=['FullTimeHomeGoals', 'FullTimeAwayGoals'],
                                title="Évolution des buts moyens par saison",
                                labels={'value': 'Buts moyens', 'variable': 'Type'}
                            )
                        )
                    ])
                ])
            ], width=12)
        ])
    ], fluid=True)

def create_correlations_page():
    """Page des corrélations"""
    return dbc.Container([
        html.H1("🔗 Analyse des Corrélations", className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                html.Label("Type de corrélation:"),
                dcc.Dropdown(
                    id='correlation-type',
                    options=[
                        {'label': 'Pearson', 'value': 'pearson'},
                        {'label': 'Spearman', 'value': 'spearman'}
                    ],
                    value='pearson',
                    clearable=False
                )
            ], width=6)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🔥 Heatmap de Corrélation", className="mb-3"),
                        dcc.Graph(id='correlation-heatmap')
                    ])
                ])
            ], width=12)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🎯 Top Corrélations Positives", className="mb-3"),
                        html.Div(id='top-positive-corr')
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🎯 Top Corrélations Négatives", className="mb-3"),
                        html.Div(id='top-negative-corr')
                    ])
                ])
            ], width=6)
        ])
    ], fluid=True)

def create_clustering_page():
    """Page du clustering"""
    return dbc.Container([
        html.H1("🎯 Analyse de Clustering", className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📊 Silhouette Scores", className="mb-3"),
                        dcc.Graph(
                            figure=go.Figure([
                                go.Bar(x=list(n_clusters_range), y=silhouette_scores)
                            ]).update_layout(
                                title="Score de silhouette par nombre de clusters",
                                xaxis_title="Nombre de clusters",
                                yaxis_title="Silhouette Score"
                            )
                        )
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🔍 Méthodes de Clustering", className="mb-3"),
                        html.P(f"✅ K-Means: {best_k} clusters (Silhouette: {kmeans_results[best_k]['score']:.3f})"),
                        html.P(f"✅ DBSCAN: {n_clusters_dbscan} clusters"),
                        html.P(f"✅ GMM: {best_k} composantes"),
                        html.Hr(),
                        html.Label("Sélectionner méthode:"),
                        dcc.Dropdown(
                            id='cluster-method',
                            options=[
                                {'label': 'K-Means', 'value': 'cluster_kmeans'},
                                {'label': 'DBSCAN', 'value': 'cluster_dbscan'},
                                {'label': 'Gaussian Mixture', 'value': 'cluster_gmm'}
                            ],
                            value='cluster_kmeans',
                            clearable=False
                        )
                    ])
                ])
            ], width=6)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📊 Visualisation des Clusters", className="mb-3"),
                        dcc.Graph(id='cluster-visualization')
                    ])
                ])
            ], width=12)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📈 Statistiques par Cluster", className="mb-3"),
                        html.Div(id='cluster-stats')
                    ])
                ])
            ], width=12)
        ])
    ], fluid=True)

def create_reduction_page():
    """Page de réduction de dimension"""
    return dbc.Container([
        html.H1("🗺️ Réduction de Dimension", className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📊 PCA - Variance Expliquée", className="mb-3"),
                        dcc.Graph(
                            figure=go.Figure([
                                go.Bar(
                                    x=[f'PC{i+1}' for i in range(len(explained_variance))],
                                    y=explained_variance * 100,
                                    name='Variance individuelle'
                                ),
                                go.Scatter(
                                    x=[f'PC{i+1}' for i in range(len(explained_variance))],
                                    y=np.cumsum(explained_variance) * 100,
                                    name='Variance cumulée',
                                    yaxis='y2'
                                )
                            ]).update_layout(
                                title="Variance expliquée par composante principale",
                                xaxis_title="Composante",
                                yaxis_title="Variance expliquée (%)",
                                yaxis2=dict(title="Variance cumulée (%)", overlaying='y', side='right')
                            )
                        )
                    ])
                ])
            ], width=12)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🗺️ Visualisation PCA", className="mb-3"),
                        dcc.Graph(id='pca-scatter')
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🗺️ Visualisation t-SNE", className="mb-3"),
                        dcc.Graph(
                            figure=px.scatter(
                                df_tsne,
                                x='tsne_1',
                                y='tsne_2',
                                color='cluster_kmeans',
                                title="t-SNE (échantillon de 1000 matchs)",
                                labels={'cluster_kmeans': 'Cluster'},
                                color_continuous_scale='viridis'
                            )
                        )
                    ])
                ])
            ], width=6)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🔧 PCA Manuel vs Sklearn", className="mb-3"),
                        dcc.Graph(
                            figure=go.Figure([
                                go.Scatter(
                                    x=df_clean['pca_1'][:1000],
                                    y=df_clean['pca_2'][:1000],
                                    mode='markers',
                                    name='Sklearn PCA',
                                    opacity=0.5
                                ),
                                go.Scatter(
                                    x=pca_manual[:1000, 0],
                                    y=pca_manual[:1000, 1],
                                    mode='markers',
                                    name='PCA Manuel',
                                    opacity=0.5
                                )
                            ]).update_layout(
                                title="Comparaison PCA Sklearn vs Manuel",
                                xaxis_title="PC1",
                                yaxis_title="PC2"
                            )
                        )
                    ])
                ])
            ], width=12)
        ])
    ], fluid=True)

def create_graph_page():
    """Page d'analyse de graphe"""
    return dbc.Container([
        html.H1("🕸️ Analyse de Graphe (NetworkX)", className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📊 Métriques du Graphe", className="mb-3"),
                        html.P(f"🏟️ Nombre d'équipes (nœuds): {G.number_of_nodes()}"),
                        html.P(f"🔗 Nombre de connexions: {G.number_of_edges()}"),
                        html.P(f"📏 Densité: {nx.density(G):.4f}"),
                        html.P(f"📊 Degré moyen: {sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}"),
                    ])
                ])
            ], width=4),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🎯 Top 5 - Degré", className="mb-3"),
                        html.Div([
                            html.P(f"{i+1}. {team}: {deg}") 
                            for i, (team, deg) in enumerate(sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:5])
                        ])
                    ])
                ])
            ], width=4),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🎯 Top 5 - Betweenness", className="mb-3"),
                        html.Div([
                            html.P(f"{i+1}. {team}: {bet:.4f}") 
                            for i, (team, bet) in enumerate(sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:5])
                        ])
                    ])
                ])
            ], width=4)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📊 Distribution des Degrés", className="mb-3"),
                        dcc.Graph(
                            figure=px.histogram(
                                x=list(degrees.values()),
                                nbins=20,
                                title="Distribution des degrés des équipes",
                                labels={'x': 'Degré', 'y': 'Fréquence'}
                            )
                        )
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🔗 Centralité vs Performance", className="mb-3"),
                        dcc.Graph(
                            figure=px.scatter(
                                df_teams,
                                x='Betweenness',
                                y='WinRate',
                                size='TotalGoals',
                                hover_data=['Team'],
                                title="Betweenness vs Taux de victoire",
                                labels={'Betweenness': 'Centralité Betweenness', 'WinRate': 'Taux de victoire (%)'}
                            )
                        )
                    ])
                ])
            ], width=6)
        ])
    ], fluid=True)

def create_interactive_page():
    """Page interactive personnalisée"""
    return dbc.Container([
        html.H1("📈 Visualisation Interactive Personnalisée", className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                html.Label("Axe X:"),
                dcc.Dropdown(
                    id='x-axis',
                    options=[{'label': col, 'value': col} for col in analysis_columns],
                    value=analysis_columns[0],
                    clearable=False
                )
            ], width=3),
            dbc.Col([
                html.Label("Axe Y:"),
                dcc.Dropdown(
                    id='y-axis',
                    options=[{'label': col, 'value': col} for col in analysis_columns],
                    value=analysis_columns[1],
                    clearable=False
                )
            ], width=3),
            dbc.Col([
                html.Label("Couleur:"),
                dcc.Dropdown(
                    id='color-by',
                    options=[
                        {'label': 'K-Means', 'value': 'cluster_kmeans'},
                        {'label': 'DBSCAN', 'value': 'cluster_dbscan'},
                        {'label': 'GMM', 'value': 'cluster_gmm'},
                        {'label': 'Résultat', 'value': 'FullTimeResult'}
                    ],
                    value='cluster_kmeans',
                    clearable=False
                )
            ], width=3),
            dbc.Col([
                html.Label("Taille échantillon:"),
                dcc.Slider(
                    id='sample-size',
                    min=100,
                    max=min(5000, len(df_clean)),
                    value=1000,
                    marks={i: str(i) for i in [100, 500, 1000, 2000, 5000] if i <= len(df_clean)},
                    tooltip={"placement": "bottom", "always_visible": True}
                )
            ], width=3)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Graph(id='custom-scatter')
                    ])
                ])
            ], width=12)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📊 Comparaison de Variables", className="mb-3"),
                        dcc.Graph(id='box-plot-comparison')
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📈 Violin Plot", className="mb-3"),
                        dcc.Graph(id='violin-plot')
                    ])
                ])
            ], width=6)
        ])
    ], fluid=True)

# ============================================================================
# CALLBACKS
# ============================================================================

@app.callback(Output("page-content", "children"), Input("url", "pathname"))
def render_page_content(pathname):
    """Router pour les différentes pages"""
    if pathname == "/":
        return create_overview_page()
    elif pathname == "/stats":
        return create_stats_page()
    elif pathname == "/football":
        return create_football_page()
    elif pathname == "/correlations":
        return create_correlations_page()
    elif pathname == "/clustering":
        return create_clustering_page()
    elif pathname == "/reduction":
        return create_reduction_page()
    elif pathname == "/graph":
        return create_graph_page()
    elif pathname == "/interactive":
        return create_interactive_page()
    return html.Div([
        html.H1("404: Page non trouvée", className="text-danger"),
        html.Hr(),
        html.P(f"Le chemin {pathname} n'existe pas...")
    ])

@app.callback(
    Output('correlation-heatmap', 'figure'),
    Input('correlation-type', 'value')
)
def update_correlation_heatmap(corr_type):
    """Mettre à jour la heatmap de corrélation"""
    corr_matrix = correlation_pearson if corr_type == 'pearson' else correlation_spearman
    fig = px.imshow(
        corr_matrix,
        labels=dict(color="Corrélation"),
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        color_continuous_scale='RdBu_r',
        aspect="auto",
        title=f"Matrice de corrélation ({corr_type.capitalize()})"
    )
    return fig

@app.callback(
    [Output('top-positive-corr', 'children'),
     Output('top-negative-corr', 'children')],
    Input('correlation-type', 'value')
)
def update_top_correlations(corr_type):
    """Afficher les top corrélations"""
    corr_matrix = correlation_pearson if corr_type == 'pearson' else correlation_spearman
    
    # Extraire les corrélations (sans la diagonale)
    corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))
    
    # Trier
    corr_pairs.sort(key=lambda x: x[2], reverse=True)
    
    # Top positives
    top_pos = [html.P(f"{pair[0]} ↔ {pair[1]}: {pair[2]:.3f}") for pair in corr_pairs[:5]]
    
    # Top négatives
    top_neg = [html.P(f"{pair[0]} ↔ {pair[1]}: {pair[2]:.3f}") for pair in corr_pairs[-5:]]
    
    return top_pos, top_neg

@app.callback(
    Output('pca-scatter', 'figure'),
    Input('cluster-method', 'value')
)
def update_pca_scatter(cluster_col):
    """Mettre à jour le scatter PCA"""
    fig = px.scatter(
        df_clean,
        x='pca_1',
        y='pca_2',
        color=cluster_col,
        title=f"PCA avec {cluster_col.replace('cluster_', '').upper()}",
        labels={cluster_col: 'Cluster'},
        color_continuous_scale='viridis',
        opacity=0.6
    )
    return fig

@app.callback(
    Output('cluster-visualization', 'figure'),
    Input('cluster-method', 'value')
)
def update_cluster_visualization(cluster_col):
    """Visualiser les clusters"""
    fig = px.scatter(
        df_clean.sample(min(2000, len(df_clean))),
        x='pca_1',
        y='pca_2',
        color=cluster_col,
        title=f"Visualisation des clusters ({cluster_col.replace('cluster_', '').upper()})",
        labels={cluster_col: 'Cluster'},
        color_continuous_scale='viridis',
        opacity=0.6
    )
    return fig

@app.callback(
    Output('cluster-stats', 'children'),
    Input('cluster-method', 'value')
)
def update_cluster_stats(cluster_col):
    """Statistiques par cluster"""
    cluster_stats = df_clean.groupby(cluster_col)[analysis_columns[:5]].mean().round(2)
    return dash_table.DataTable(
        data=cluster_stats.reset_index().to_dict('records'),
        columns=[{"name": i, "id": i} for i in cluster_stats.reset_index().columns],
        style_table={'overflowX': 'auto'},
        style_cell={'textAlign': 'left', 'padding': '10px'},
        style_header={'backgroundColor': '#2c3e50', 'color': 'white', 'fontWeight': 'bold'}
    )

@app.callback(
    Output('team-home-away-chart', 'figure'),
    Input('team-selector', 'value')
)
def update_team_chart(team):
    """Graphique performance domicile/extérieur pour une équipe"""
    team_data = df_teams[df_teams['Team'] == team].iloc[0]
    
    fig = go.Figure([
        go.Bar(name='Domicile', x=['Victoires', 'Buts'], y=[team_data['HomeWins'], team_data['HomeGoals']]),
        go.Bar(name='Extérieur', x=['Victoires', 'Buts'], y=[team_data['AwayWins'], team_data['AwayGoals']])
    ])
    fig.update_layout(title=f"Performance de {team}", barmode='group')
    return fig

@app.callback(
    [Output('custom-scatter', 'figure'),
     Output('box-plot-comparison', 'figure'),
     Output('violin-plot', 'figure')],
    [Input('x-axis', 'value'),
     Input('y-axis', 'value'),
     Input('color-by', 'value'),
     Input('sample-size', 'value')]
)
def update_interactive_plots(x_col, y_col, color_col, sample_size):
    """Mettre à jour les graphiques interactifs"""
    df_sample = df_clean.sample(min(sample_size, len(df_clean)))
    
    # Scatter plot
    fig_scatter = px.scatter(
        df_sample,
        x=x_col,
        y=y_col,
        color=color_col,
        title=f"{y_col} vs {x_col}",
        labels={color_col: color_col.replace('_', ' ').title()},
        color_continuous_scale='viridis' if 'cluster' in color_col else None,
        opacity=0.6
    )
    
    # Box plot
    fig_box = px.box(
        df_sample,
        x=color_col,
        y=x_col,
        title=f"Distribution de {x_col} par {color_col.replace('_', ' ').title()}",
        color=color_col
    )
    
    # Violin plot
    fig_violin = px.violin(
        df_sample,
        x=color_col,
        y=y_col,
        title=f"Distribution de {y_col} par {color_col.replace('_', ' ').title()}",
        color=color_col,
        box=True
    )
    
    return fig_scatter, fig_box, fig_violin




# ============================================================================
# LANCEMENT DU SERVEUR
# ============================================================================

def open_browser():
    """Ouvrir le navigateur automatiquement"""
    if not os.environ.get("WERKZEUG_RUN_MAIN"):
        webbrowser.open_new('http://127.0.0.1:8050/')

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 Lancement du dashboard EPL amélioré...")
    print("📱 URL: http://127.0.0.1:8050/")
    print("📊 Navigation: Utilisez la sidebar pour explorer les différentes analyses")
    print("⏹️  Pour arrêter: Ctrl+C")
    print("="*70 + "\n")
    
    Timer(1, open_browser).start()
    app.run(debug=True, port=8050)
