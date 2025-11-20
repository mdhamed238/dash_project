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

# Data loading and preparation
print("Loading EPL data...")
df_original = pd.read_csv('epl_final.csv')

print("Cleaning and preparing data...")
df = df_original.copy()

# Convertir la date
df['MatchDate'] = pd.to_datetime(df['MatchDate'])
df['Year'] = df['MatchDate'].dt.year
df['Month'] = df['MatchDate'].dt.month

# Variables numériques
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

# Data cleaning
df_clean = df.dropna(thresh=int(len(df.columns)*0.7))
for col in numeric_columns:
    if df_clean[col].isnull().sum() > 0:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)

# Football-specific analyses
print("Performing football-specific analyses...")

# Home advantage calculation
home_wins = len(df_clean[df_clean['FullTimeResult'] == 'H'])
away_wins = len(df_clean[df_clean['FullTimeResult'] == 'A'])
draws = len(df_clean[df_clean['FullTimeResult'] == 'D'])
home_advantage = (home_wins / len(df_clean)) * 100

print(f"  Home advantage: {home_advantage:.1f}% home wins")

# Team statistics (home/away performance)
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

# Offensive efficiency (Goals / Shots)
df_clean['HomeEfficiency'] = df_clean['FullTimeHomeGoals'] / (df_clean['HomeShots'] + 0.1)
df_clean['AwayEfficiency'] = df_clean['FullTimeAwayGoals'] / (df_clean['AwayShots'] + 0.1)

# Season trends
season_stats = df_clean.groupby('Season').agg({
    'FullTimeHomeGoals': 'mean',
    'FullTimeAwayGoals': 'mean',
    'HomeShots': 'mean',
    'AwayShots': 'mean',
    'HomeYellowCards': 'mean',
    'HomeRedCards': 'mean'
}).reset_index()

# Advanced statistical analyses
print("Performing advanced statistical analyses...")

# Columns for analysis
analysis_columns = ['FullTimeHomeGoals', 'FullTimeAwayGoals', 'HomeShots', 'AwayShots',
                    'HomeShotsOnTarget', 'AwayShotsOnTarget', 'HomeCorners', 'AwayCorners',
                    'HomeFouls', 'AwayFouls']

# Manual statistics calculation
stats_dict = {}
for col in analysis_columns:
    stats_dict[col] = {
        'mean': np.mean(df_clean[col]),
        'variance': np.var(df_clean[col]),
        'std': np.std(df_clean[col]),
        'mad': np.mean(np.abs(df_clean[col] - float(np.mean(df_clean[col])))),
        'median': np.median(df_clean[col])
    }
stats_df = pd.DataFrame(stats_dict).T

# Normality tests
normality_tests = {}
for col in analysis_columns[:5]:
    sample = df_clean[col].dropna().sample(min(5000, len(df_clean[col])))
    stat, p_value = stats.shapiro(sample)
    normality_tests[col] = {'statistic': stat, 'p_value': p_value, 'normal': p_value > 0.05}
normality_df = pd.DataFrame(normality_tests).T

# Correlations
correlation_pearson = df_clean[analysis_columns].corr(method='pearson')
correlation_spearman = df_clean[analysis_columns].corr(method='spearman')

# Bootstrapping for mean estimation
print("Bootstrapping for mean estimation...")
n_bootstrap = 1000
bootstrap_means = []
for _ in range(n_bootstrap):
    sample = df_clean['FullTimeHomeGoals'].sample(len(df_clean), replace=True)
    bootstrap_means.append(sample.mean())
bootstrap_ci = np.percentile(bootstrap_means, [2.5, 97.5])
print(f"  95% CI for home goals mean: [{bootstrap_ci[0]:.3f}, {bootstrap_ci[1]:.3f}]")

# Clustering analysis
print("Performing clustering analysis...")

# Prepare data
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
print(f"  Best K: {best_k} (Silhouette: {kmeans_results[best_k]['score']:.3f})")

# DBSCAN clustering
dbscan = DBSCAN(eps=0.5, min_samples=5)
df_clean['cluster_dbscan'] = dbscan.fit_predict(features_scaled)
n_clusters_dbscan = len(set(df_clean['cluster_dbscan'])) - (1 if -1 in df_clean['cluster_dbscan'] else 0)

# Gaussian Mixture Model
gmm = BayesianGaussianMixture(n_components=best_k, random_state=42)
df_clean['cluster_gmm'] = gmm.fit_predict(features_scaled)

# Dimensionality reduction
print("Performing dimensionality reduction...")

# PCA
pca = PCA(n_components=min(3, len(analysis_columns)))
pca_result = pca.fit_transform(features_scaled)
df_clean['pca_1'] = pca_result[:, 0]
df_clean['pca_2'] = pca_result[:, 1]
explained_variance = pca.explained_variance_ratio_

# t-SNE (on sample for performance)
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
sample_size = min(1000, len(df_clean))
tsne_result = tsne.fit_transform(features_scaled[:sample_size])
df_tsne = df_clean.iloc[:sample_size].copy()
df_tsne['tsne_1'] = tsne_result[:, 0]
df_tsne['tsne_2'] = tsne_result[:, 1]

# Manual PCA
X_centered = features_scaled - features_scaled.mean(axis=0)
cov_matrix = np.cov(X_centered.T)
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
idx = eigenvalues.argsort()[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]
pca_manual = np.dot(X_centered, eigenvectors[:, :2])

print(f"  PCA explained variance (2D): {sum(explained_variance[:2])*100:.1f}%")

# Graph analysis (matches between teams)
print("Performing graph analysis...")

# Create NetworkX graph of matches between teams
G = nx.Graph()

# Add teams as nodes
for team in teams:
    G.add_node(team)

# Add edges (matches between teams)
for _, row in df_clean.iterrows():
    if G.has_edge(row['HomeTeam'], row['AwayTeam']):
        G[row['HomeTeam']][row['AwayTeam']]['weight'] += 1
    else:
        G.add_edge(row['HomeTeam'], row['AwayTeam'], weight=1)

# Graph metrics
degrees = dict(G.degree())
betweenness = nx.betweenness_centrality(G)
closeness = nx.closeness_centrality(G)

# Add to teams dataframe
df_teams['Degree'] = df_teams['Team'].map(degrees)
df_teams['Betweenness'] = df_teams['Team'].map(betweenness)
df_teams['Closeness'] = df_teams['Team'].map(closeness)

print(f"  Number of nodes (teams): {G.number_of_nodes()}")
print(f"  Number of edges (connections): {G.number_of_edges()}")
print(f"  Graph density: {nx.density(G):.3f}")

# Dashboard creation with sidebar
print("Creating dashboard with sidebar navigation...")

app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.FONT_AWESOME], suppress_callback_exceptions=True)

# Sidebar styles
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
        html.H2("EPL Analysis", className="display-6"),
        html.Hr(style={"borderColor": "white"}),
        html.P("Complete dataset analysis", className="small"),
        dbc.Nav(
            [
                dbc.NavLink([html.I(className="fas fa-home me-2"), "Overview"], href="/", active="exact", style={"color": "white"}),
                dbc.NavLink([html.I(className="fas fa-chart-bar me-2"), "Statistics"], href="/stats", active="exact", style={"color": "white"}),
                dbc.NavLink([html.I(className="fas fa-futbol me-2"), "Football"], href="/football", active="exact", style={"color": "white"}),
                dbc.NavLink([html.I(className="fas fa-project-diagram me-2"), "Correlations"], href="/correlations", active="exact", style={"color": "white"}),
                dbc.NavLink([html.I(className="fas fa-object-group me-2"), "Clustering"], href="/clustering", active="exact", style={"color": "white"}),
                dbc.NavLink([html.I(className="fas fa-compress me-2"), "Dimension Reduction"], href="/reduction", active="exact", style={"color": "white"}),
                dbc.NavLink([html.I(className="fas fa-network-wired me-2"), "Graph"], href="/graph", active="exact", style={"color": "white"}),
                dbc.NavLink([html.I(className="fas fa-sliders-h me-2"), "Interactive"], href="/interactive", active="exact", style={"color": "white"}),
            ],
            vertical=True,
            pills=True,
        ),
    ],
    style=SIDEBAR_STYLE,
)

# Main content
content = html.Div(id="page-content", style=CONTENT_STYLE)

app.layout = html.Div([dcc.Location(id="url"), sidebar, content])

# Dashboard pages

def create_overview_page():
    """Overview page with general statistics"""
    return dbc.Container([
        html.H1([html.I(className="fas fa-trophy me-3"), "EPL Dataset Complete Analysis"], className="text-center mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H3(html.I(className="fas fa-database"), className="text-center"),
                        html.H4(f"{len(df_clean):,}", className="text-center"),
                        html.P("Matches analyzed", className="text-center text-muted")
                    ])
                ], color="primary", outline=True)
            ], width=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H3(html.I(className="fas fa-users"), className="text-center"),
                        html.H4(f"{len(teams)}", className="text-center"),
                        html.P("Teams", className="text-center text-muted")
                    ])
                ], color="success", outline=True)
            ], width=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H3(html.I(className="fas fa-calendar-alt"), className="text-center"),
                        html.H4(f"{len(df_clean['Season'].unique())}", className="text-center"),
                        html.P("Seasons", className="text-center text-muted")
                    ])
                ], color="info", outline=True)
            ], width=3),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H3(html.I(className="fas fa-futbol"), className="text-center"),
                        html.H4(f"{df_clean['FullTimeHomeGoals'].sum() + df_clean['FullTimeAwayGoals'].sum():.0f}", className="text-center"),
                        html.P("Total goals", className="text-center text-muted")
                    ])
                ], color="warning", outline=True)
            ], width=3),
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-info-circle me-2"), "Dataset Summary"], className="mb-3"),
                        html.P(f"Period: {df_clean['Season'].min()} - {df_clean['Season'].max()}"),
                        html.P(f"Numeric variables: {len(numeric_columns)}"),
                        html.P(f"Home advantage: {home_advantage:.1f}%"),
                        html.P(f"Average goals/match: {(df_clean['FullTimeHomeGoals'].mean() + df_clean['FullTimeAwayGoals'].mean()):.2f}"),
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-list-ul me-2"), "Available Analyses"], className="mb-3"),
                        html.P([html.I(className="fas fa-check me-2"), "Advanced descriptive statistics"]),
                        html.P([html.I(className="fas fa-check me-2"), "Football-specific analyses"]),
                        html.P([html.I(className="fas fa-check me-2"), "Clustering (K-Means, DBSCAN, GMM)"]),
                        html.P([html.I(className="fas fa-check me-2"), "Dimensionality reduction (PCA, t-SNE)"]),
                        html.P([html.I(className="fas fa-check me-2"), "NetworkX graph analysis"]),
                    ])
                ])
            ], width=6),
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-chart-pie me-2"), "Results Distribution"], className="mb-3"),
                        dcc.Graph(
                            figure=px.pie(
                                values=[home_wins, away_wins, draws],
                                names=['Home Wins', 'Away Wins', 'Draws'],
                                title="Results distribution",
                                color_discrete_sequence=['#1f77b4', '#ff7f0e', '#2ca02c']
                            )
                        )
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-chart-line me-2"), "Average Goals/Match Evolution"], className="mb-3"),
                        dcc.Graph(
                            figure=go.Figure([
                                go.Scatter(x=season_stats['Season'], 
                                          y=season_stats['FullTimeHomeGoals'],
                                          name='Home', mode='lines+markers'),
                                go.Scatter(x=season_stats['Season'],
                                          y=season_stats['FullTimeAwayGoals'],
                                          name='Away', mode='lines+markers')
                            ]).update_layout(title="Average goals per season", xaxis_title="Season", yaxis_title="Average goals")
                        )
                    ])
                ])
            ], width=6),
        ])
    ], fluid=True)

def create_stats_page():
    """Descriptive statistics page"""
    return dbc.Container([
        html.H1([html.I(className="fas fa-chart-bar me-3"), "Descriptive Statistics"], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-calculator me-2"), "Manual Statistics"], className="mb-3"),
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
                        html.H4([html.I(className="fas fa-flask me-2"), "Normality Tests (Shapiro-Wilk)"], className="mb-3"),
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
                        html.H4([html.I(className="fas fa-chart-area me-2"), "Distributions (Histograms)"], className="mb-3"),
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
                        html.H4([html.I(className="fas fa-random me-2"), "Bootstrapping - Mean Distribution"], className="mb-3"),
                        html.P(f"95% confidence interval: [{bootstrap_ci[0]:.3f}, {bootstrap_ci[1]:.3f}]"),
                        dcc.Graph(
                            figure=px.histogram(
                                x=bootstrap_means,
                                nbins=50,
                                title="Bootstrapped means distribution (Home goals)",
                                labels={'x': 'Mean', 'y': 'Frequency'}
                            ).add_vline(x=bootstrap_ci[0], line_dash="dash", line_color="red", annotation_text="CI 2.5%")
                             .add_vline(x=bootstrap_ci[1], line_dash="dash", line_color="red", annotation_text="CI 97.5%")
                        )
                    ])
                ])
            ], width=12)
        ])
    ], fluid=True)

def create_football_page():
    """Football-specific analyses page"""
    return dbc.Container([
        html.H1([html.I(className="fas fa-futbol me-3"), "Football-Specific Analyses"], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                html.Label("Select a team:"),
                dcc.Dropdown(
                    id='team-selector',
                    options=[{'label': team, 'value': team} for team in sorted(teams)],
                    value=df_teams.iloc[0]['Team'],
                    clearable=False
                )
            ], width=6),
            dbc.Col([
                html.Label("Select a season:"),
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
                        html.H4([html.I(className="fas fa-trophy me-2"), "Top 10 Teams (Win Rate)"], className="mb-3"),
                        dcc.Graph(
                            figure=px.bar(
                                df_teams.head(10),
                                x='Team',
                                y='WinRate',
                                title="Win rate of best teams",
                                labels={'WinRate': 'Win rate (%)', 'Team': 'Team'},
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
                        html.H4([html.I(className="fas fa-home me-2"), "Home vs Away Performance"], className="mb-3"),
                        dcc.Graph(
                            id='team-home-away-chart'
                        )
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-bullseye me-2"), "Offensive Efficiency"], className="mb-3"),
                        dcc.Graph(
                            figure=px.scatter(
                                df_clean.sample(min(1000, len(df_clean))),
                                x='HomeShots',
                                y='FullTimeHomeGoals',
                                title="Shots - Goals relation (Home)",
                                labels={'HomeShots': 'Shots', 'FullTimeHomeGoals': 'Goals'},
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
                        html.H4([html.I(className="fas fa-chart-line me-2"), "Temporal Evolution"], className="mb-3"),
                        dcc.Graph(
                            figure=px.line(
                                season_stats,
                                x='Season',
                                y=['FullTimeHomeGoals', 'FullTimeAwayGoals'],
                                title="Average goals evolution per season",
                                labels={'value': 'Average goals', 'variable': 'Type'}
                            )
                        )
                    ])
                ])
            ], width=12)
        ])
    ], fluid=True)

def create_correlations_page():
    """Correlations page"""
    return dbc.Container([
        html.H1([html.I(className="fas fa-project-diagram me-3"), "Correlation Analysis"], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                html.Label("Correlation type:"),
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
                        html.H4([html.I(className="fas fa-th me-2"), "Correlation Heatmap"], className="mb-3"),
                        dcc.Graph(id='correlation-heatmap')
                    ])
                ])
            ], width=12)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-arrow-up me-2"), "Top Positive Correlations"], className="mb-3"),
                        html.Div(id='top-positive-corr')
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-arrow-down me-2"), "Top Negative Correlations"], className="mb-3"),
                        html.Div(id='top-negative-corr')
                    ])
                ])
            ], width=6)
        ])
    ], fluid=True)

def create_clustering_page():
    """Clustering page"""
    return dbc.Container([
        html.H1([html.I(className="fas fa-object-group me-3"), "Clustering Analysis"], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-chart-bar me-2"), "Silhouette Scores"], className="mb-3"),
                        dcc.Graph(
                            figure=go.Figure([
                                go.Bar(x=list(n_clusters_range), y=silhouette_scores)
                            ]).update_layout(
                                title="Silhouette score by number of clusters",
                                xaxis_title="Number of clusters",
                                yaxis_title="Silhouette Score"
                            )
                        )
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-cogs me-2"), "Clustering Methods"], className="mb-3"),
                        html.P([html.I(className="fas fa-check me-2"), f"K-Means: {best_k} clusters (Silhouette: {kmeans_results[best_k]['score']:.3f})"]),
                        html.P([html.I(className="fas fa-check me-2"), f"DBSCAN: {n_clusters_dbscan} clusters"]),
                        html.P([html.I(className="fas fa-check me-2"), f"GMM: {best_k} components"]),
                        html.Hr(),
                        html.Label("Select method:"),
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
                        html.H4([html.I(className="fas fa-eye me-2"), "Cluster Visualization"], className="mb-3"),
                        dcc.Graph(id='cluster-visualization')
                    ])
                ])
            ], width=12)
        ], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-table me-2"), "Statistics by Cluster"], className="mb-3"),
                        html.Div(id='cluster-stats')
                    ])
                ])
            ], width=12)
        ])
    ], fluid=True)

def create_reduction_page():
    """Dimensionality reduction page"""
    return dbc.Container([
        html.H1([html.I(className="fas fa-compress me-3"), "Dimensionality Reduction"], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-percentage me-2"), "PCA - Explained Variance"], className="mb-3"),
                        dcc.Graph(
                            figure=go.Figure([
                                go.Bar(
                                    x=[f'PC{i+1}' for i in range(len(explained_variance))],
                                    y=explained_variance * 100,
                                    name='Individual variance'
                                ),
                                go.Scatter(
                                    x=[f'PC{i+1}' for i in range(len(explained_variance))],
                                    y=np.cumsum(explained_variance) * 100,
                                    name='Cumulative variance',
                                    yaxis='y2'
                                )
                            ]).update_layout(
                                title="Explained variance by principal component",
                                xaxis_title="Component",
                                yaxis_title="Explained variance (%)",
                                yaxis2=dict(title="Cumulative variance (%)", overlaying='y', side='right')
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
                        html.H4([html.I(className="fas fa-map me-2"), "PCA Visualization"], className="mb-3"),
                        dcc.Graph(id='pca-scatter')
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-map-marked me-2"), "t-SNE Visualization"], className="mb-3"),
                        dcc.Graph(
                            figure=px.scatter(
                                df_tsne,
                                x='tsne_1',
                                y='tsne_2',
                                color='cluster_kmeans',
                                title="t-SNE (sample of 1000 matches)",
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
                        html.H4([html.I(className="fas fa-code-branch me-2"), "Manual PCA vs Sklearn"], className="mb-3"),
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
                                    name='Manual PCA',
                                    opacity=0.5
                                )
                            ]).update_layout(
                                title="Sklearn vs Manual PCA comparison",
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
    """Graph analysis page"""
    return dbc.Container([
        html.H1([html.I(className="fas fa-network-wired me-3"), "Graph Analysis (NetworkX)"], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-info-circle me-2"), "Graph Metrics"], className="mb-3"),
                        html.P([html.I(className="fas fa-users me-2"), f"Number of teams (nodes): {G.number_of_nodes()}"]),
                        html.P([html.I(className="fas fa-link me-2"), f"Number of connections: {G.number_of_edges()}"]),
                        html.P([html.I(className="fas fa-chart-area me-2"), f"Density: {nx.density(G):.4f}"]),
                        html.P([html.I(className="fas fa-chart-bar me-2"), f"Average degree: {sum(degrees.values()) / G.number_of_nodes():.2f}"]),
                    ])
                ])
            ], width=4),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-sort-numeric-down me-2"), "Top 5 - Degree"], className="mb-3"),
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
                        html.H4([html.I(className="fas fa-project-diagram me-2"), "Top 5 - Betweenness"], className="mb-3"),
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
                        html.H4([html.I(className="fas fa-chart-bar me-2"), "Degree Distribution"], className="mb-3"),
                        dcc.Graph(
                            figure=px.histogram(
                                x=list(degrees.values()),
                                nbins=20,
                                title="Team degree distribution",
                                labels={'x': 'Degree', 'y': 'Frequency'}
                            )
                        )
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-chart-scatter me-2"), "Centrality vs Performance"], className="mb-3"),
                        dcc.Graph(
                            figure=px.scatter(
                                df_teams,
                                x='Betweenness',
                                y='WinRate',
                                size='TotalGoals',
                                hover_data=['Team'],
                                title="Betweenness vs Win rate",
                                labels={'Betweenness': 'Betweenness centrality', 'WinRate': 'Win rate (%)'}
                            )
                        )
                    ])
                ])
            ], width=6)
        ])
    ], fluid=True)

def create_interactive_page():
    """Custom interactive page"""
    return dbc.Container([
        html.H1([html.I(className="fas fa-sliders-h me-3"), "Custom Interactive Visualization"], className="mb-4"),
        
        dbc.Row([
            dbc.Col([
                html.Label("X-axis:"),
                dcc.Dropdown(
                    id='x-axis',
                    options=[{'label': col, 'value': col} for col in analysis_columns],
                    value=analysis_columns[0],
                    clearable=False
                )
            ], width=3),
            dbc.Col([
                html.Label("Y-axis:"),
                dcc.Dropdown(
                    id='y-axis',
                    options=[{'label': col, 'value': col} for col in analysis_columns],
                    value=analysis_columns[1],
                    clearable=False
                )
            ], width=3),
            dbc.Col([
                html.Label("Color:"),
                dcc.Dropdown(
                    id='color-by',
                    options=[
                        {'label': 'K-Means', 'value': 'cluster_kmeans'},
                        {'label': 'DBSCAN', 'value': 'cluster_dbscan'},
                        {'label': 'GMM', 'value': 'cluster_gmm'},
                        {'label': 'Result', 'value': 'FullTimeResult'}
                    ],
                    value='cluster_kmeans',
                    clearable=False
                )
            ], width=3),
            dbc.Col([
                html.Label("Sample size:"),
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
                        html.H4([html.I(className="fas fa-chart-area me-2"), "Variable Comparison"], className="mb-3"),
                        dcc.Graph(id='box-plot-comparison')
                    ])
                ])
            ], width=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4([html.I(className="fas fa-music me-2"), "Violin Plot"], className="mb-3"),
                        dcc.Graph(id='violin-plot')
                    ])
                ])
            ], width=6)
        ])
    ], fluid=True)

# Callbacks

@app.callback(Output("page-content", "children"), Input("url", "pathname"))
def render_page_content(pathname):
    """Route to different pages"""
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
        html.H1("404: Page not found", className="text-danger"),
        html.Hr(),
        html.P(f"Path {pathname} does not exist...")
    ])

@app.callback(
    Output('correlation-heatmap', 'figure'),
    Input('correlation-type', 'value')
)
def update_correlation_heatmap(corr_type):
    """Update correlation heatmap"""
    corr_matrix = correlation_pearson if corr_type == 'pearson' else correlation_spearman
    fig = px.imshow(
        corr_matrix,
        labels=dict(color="Correlation"),
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        color_continuous_scale='RdBu_r',
        aspect="auto",
        title=f"Correlation matrix ({corr_type.capitalize()})"
    )
    return fig

@app.callback(
    [Output('top-positive-corr', 'children'),
     Output('top-negative-corr', 'children')],
    Input('correlation-type', 'value')
)
def update_top_correlations(corr_type):
    """Display top correlations"""
    corr_matrix = correlation_pearson if corr_type == 'pearson' else correlation_spearman
    
    # Extract correlations (without diagonal)
    corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))
    
    # Sort
    corr_pairs.sort(key=lambda x: x[2], reverse=True)
    
    # Top positive
    top_pos = [html.P(f"{pair[0]} ↔ {pair[1]}: {pair[2]:.3f}") for pair in corr_pairs[:5]]
    
    # Top negative
    top_neg = [html.P(f"{pair[0]} ↔ {pair[1]}: {pair[2]:.3f}") for pair in corr_pairs[-5:]]
    
    return top_pos, top_neg

@app.callback(
    Output('pca-scatter', 'figure'),
    Input('cluster-method', 'value')
)
def update_pca_scatter(cluster_col):
    """Update PCA scatter plot"""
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
    """Visualize clusters"""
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
    """Statistics by cluster"""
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
    """Home/away performance chart for a team"""
    team_data = df_teams[df_teams['Team'] == team].iloc[0]
    
    fig = go.Figure([
        go.Bar(name='Home', x=['Wins', 'Goals'], y=[team_data['HomeWins'], team_data['HomeGoals']]),
        go.Bar(name='Away', x=['Wins', 'Goals'], y=[team_data['AwayWins'], team_data['AwayGoals']])
    ])
    fig.update_layout(title=f"Performance of {team}", barmode='group')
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
    """Update interactive plots"""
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
        title=f"Distribution of {x_col} by {color_col.replace('_', ' ').title()}",
        color=color_col
    )
    
    # Violin plot
    fig_violin = px.violin(
        df_sample,
        x=color_col,
        y=y_col,
        title=f"Distribution of {y_col} by {color_col.replace('_', ' ').title()}",
        color=color_col,
        box=True
    )
    
    return fig_scatter, fig_box, fig_violin


# Server launch

def open_browser():
    """Open browser automatically"""
    if not os.environ.get("WERKZEUG_RUN_MAIN"):
        webbrowser.open_new('http://127.0.0.1:8050/')

if __name__ == '__main__':
    print("\n" + "="*70)
    print("Launching enhanced EPL dashboard...")
    print("URL: http://127.0.0.1:8050/")
    print("Navigation: Use sidebar to explore different analyses")
    print("To stop: Ctrl+C")
    print("="*70 + "\n")
    
    Timer(1, open_browser).start()
    app.run(debug=True, port="8050")
