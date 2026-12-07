# Birds of a Feather: Taste Homophily in the LastFM Asia Social Network
# CSCI 4430 final project - Camille Williams & Shevan Nadiranga
#
# Runs the whole analysis from the raw SNAP files and writes every number,
# table and figure used in the report and slides.
#   python final_analysis.py          (about 5-10 minutes)
# Outputs go to results/ and figures/.

import json, math, os, random, statistics
from collections import Counter

import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import normalized_mutual_info_score

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # paths below are relative to this folder
SEED = 42
FRIENDS, RANDOM, SAME = '#257de0', '#f47230', '#00b894'   # one colour per pair type, same in every figure
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 10})

# ---------- 1. Load data and build the network ----------
edges = pd.read_csv('data/lastfm_asia_edges.csv')
target = pd.read_csv('data/lastfm_asia_target.csv')
with open('data/lastfm_asia_features.json') as f:
    artist_sets = {int(k): set(v) for k, v in json.load(f).items()}

G = nx.Graph()
G.add_nodes_from(target['id'])
G.add_edges_from(edges.values)
country = dict(zip(target['id'], target['target']))
nx.set_node_attributes(G, country, 'country')
nodes = list(G.nodes())

by_country = {}
for user, c in country.items():
    by_country.setdefault(c, []).append(user)

summary = {}
degrees = dict(G.degree())
summary['nodes'] = G.number_of_nodes()
summary['edges'] = G.number_of_edges()
summary['components'] = nx.number_connected_components(G)
summary['avg_degree'] = round(sum(degrees.values()) / len(degrees), 2)
summary['max_degree'] = max(degrees.values())
summary['degree_1_users'] = sum(1 for d in degrees.values() if d == 1)
summary['density'] = round(nx.density(G), 5)
summary['avg_clustering'] = round(nx.average_clustering(G), 4)
summary['transitivity'] = round(nx.transitivity(G), 4)
summary['countries'] = len(by_country)
summary['distinct_artists'] = len(set().union(*artist_sets.values()))
summary['users_no_artists'] = sum(1 for s in artist_sets.values() if len(s) == 0)
lcc = G.subgraph(max(nx.connected_components(G), key=len))
summary['avg_shortest_path'] = round(nx.average_shortest_path_length(lcc), 2)
summary['diameter'] = nx.diameter(lcc)
print('Structure:', summary)

# ---------- 2. Country homophily ----------
same_edges = sum(1 for u, v in G.edges if country[u] == country[v])
summary['same_country_edge_pct'] = round(same_edges / G.number_of_edges() * 100, 2)
summary['country_assortativity'] = round(nx.attribute_assortativity_coefficient(G, 'country'), 3)
print('Same-country edges %:', summary['same_country_edge_pct'], ' assortativity:', summary['country_assortativity'])


# ---------- 3. Taste similarity: friends vs strangers ----------
def similarity(u, v):
    """Cosine similarity of two users' liked-artist sets (None if either list is empty)."""
    if len(artist_sets[u]) == 0 or len(artist_sets[v]) == 0:
        return None
    return len(artist_sets[u] & artist_sets[v]) / math.sqrt(len(artist_sets[u]) * len(artist_sets[v]))


def edge_scores(graph):
    return [s for u, v in graph.edges if (s := similarity(u, v)) is not None]


def random_strangers(n, seed):
    random.seed(seed)
    scores = []
    while len(scores) < n:
        u, v = random.sample(nodes, 2)
        if not G.has_edge(u, v):
            s = similarity(u, v)
            if s is not None:
                scores.append(s)
    return scores


def same_country_strangers(n, seed):
    random.seed(seed)
    scores = []
    while len(scores) < n:
        u = random.choice(nodes)
        v = random.choice(by_country[country[u]])
        if u != v and not G.has_edge(u, v):
            s = similarity(u, v)
            if s is not None:
                scores.append(s)
    return scores


mean = statistics.mean
friend_scores = edge_scores(G)
stranger_scores = random_strangers(len(friend_scores), SEED)
same_country_scores = same_country_strangers(len(friend_scores), SEED)

summary['friend_pairs_used'] = len(friend_scores)
summary['sim_friends'] = round(mean(friend_scores), 4)
summary['sim_random'] = round(mean(stranger_scores), 4)
summary['sim_same_country'] = round(mean(same_country_scores), 4)
summary['median_friends'] = round(statistics.median(friend_scores), 4)
summary['median_same_country'] = round(statistics.median(same_country_scores), 4)
summary['lift_random'] = round(mean(friend_scores) / mean(stranger_scores), 3)
summary['lift_same_country'] = round(mean(friend_scores) / mean(same_country_scores), 3)
summary['share_friends_zero_overlap'] = round(sum(1 for s in friend_scores if s == 0) / len(friend_scores), 3)
summary['share_same_country_zero_overlap'] = round(sum(1 for s in same_country_scores if s == 0) / len(same_country_scores), 3)
mw = mannwhitneyu(friend_scores, same_country_scores, alternative='greater')
summary['mannwhitney_p'] = float(mw.pvalue)
# effect size (AUC): P(friend pair more similar than same-country stranger pair), ties counted as half
summary['mannwhitney_auc'] = round(float(mw.statistic) / (len(friend_scores) * len(same_country_scores)), 3)
print('Similarity:', {k: summary[k] for k in summary if k.startswith(('sim', 'lift', 'mann'))})

# Robustness: repeat the stranger samples with 10 different seeds
lift_r, lift_s = [], []
for s in range(10):
    lift_r.append(mean(friend_scores) / mean(random_strangers(len(friend_scores), s)))
    lift_s.append(mean(friend_scores) / mean(same_country_strangers(len(friend_scores), s)))
summary['lift_random_seeds0_9'] = f"{mean(lift_r):.3f} ± {statistics.stdev(lift_r):.3f}"
summary['lift_same_country_seeds0_9'] = f"{mean(lift_s):.3f} ± {statistics.stdev(lift_s):.3f}"
print('Robustness:', summary['lift_random_seeds0_9'], summary['lift_same_country_seeds0_9'])

# ---------- 4. Per-country lift (countries with >= 30 internal friendships) ----------
random.seed(SEED)
rows = []
for c in by_country:
    c_friends = [s for u, v in G.edges if country[u] == c and country[v] == c and (s := similarity(u, v)) is not None]
    if len(c_friends) < 30:
        continue
    c_strangers = []
    while len(c_strangers) < 2000:
        u, v = random.sample(by_country[c], 2)
        if not G.has_edge(u, v):
            s = similarity(u, v)
            if s is not None:
                c_strangers.append(s)
    n = len(by_country[c])
    m = G.subgraph(by_country[c]).number_of_edges()
    rows.append({'country': c, 'users': n, 'internal_edges': m,
                 'internal_density': 2 * m / (n * (n - 1)),
                 'friend_pairs': len(c_friends),
                 'friend_sim': mean(c_friends), 'stranger_sim': mean(c_strangers),
                 'lift': mean(c_friends) / mean(c_strangers),
                 'mannwhitney_p': mannwhitneyu(c_friends, c_strangers, alternative='greater').pvalue})
per_country = pd.DataFrame(rows).sort_values('lift')
per_country.to_csv('results/per_country_results.csv', index=False)
summary['countries_tested'] = len(per_country)
summary['countries_lift_above_1'] = int((per_country['lift'] > 1).sum())
summary['countries_p_below_0.05'] = int((per_country['mannwhitney_p'] < 0.05).sum())
summary['lift_min'] = round(per_country['lift'].min(), 3)
summary['lift_max'] = round(per_country['lift'].max(), 3)
print(per_country.to_string(index=False))

# ---------- 5. NEW: does lift depend on country size or internal density? ----------
rho_size, p_size = spearmanr(per_country['users'], per_country['lift'])
rho_dens, p_dens = spearmanr(per_country['internal_density'], per_country['lift'])
summary['spearman_lift_vs_users'] = {'rho': round(float(rho_size), 3), 'p': round(float(p_size), 4)}
summary['spearman_lift_vs_density'] = {'rho': round(float(rho_dens), 3), 'p': round(float(p_dens), 4)}
print('Lift vs size:', summary['spearman_lift_vs_users'], ' lift vs density:', summary['spearman_lift_vs_density'])

# ---------- 6. NEW: degree-preserving null model ----------
# Rewire the friendships with double edge swaps: everyone keeps the same number of friends,
# but who they are linked to becomes random. If real friends are still far more alike than
# rewired "friends", the homophily is not just a side effect of the degree sequence.
null_rows = []
for s in range(10):
    H = G.copy()
    nx.double_edge_swap(H, nswap=10 * H.number_of_edges(), max_tries=100 * H.number_of_edges(), seed=s)
    null_rows.append({'seed': s,
                      'same_country_edge_pct': sum(1 for u, v in H.edges if country[u] == country[v]) / H.number_of_edges() * 100,
                      'country_assortativity': nx.attribute_assortativity_coefficient(H, 'country'),
                      'mean_edge_similarity': mean(edge_scores(H)),
                      'avg_clustering': nx.average_clustering(H)})
null_df = pd.DataFrame(null_rows)
null_df.to_csv('results/null_model_runs.csv', index=False)
summary['null_same_country_edge_pct'] = f"{null_df['same_country_edge_pct'].mean():.2f} ± {null_df['same_country_edge_pct'].std():.2f}"
summary['null_country_assortativity'] = f"{null_df['country_assortativity'].mean():.3f} ± {null_df['country_assortativity'].std():.3f}"
summary['null_mean_edge_similarity'] = f"{null_df['mean_edge_similarity'].mean():.4f} ± {null_df['mean_edge_similarity'].std():.4f}"
summary['null_avg_clustering'] = f"{null_df['avg_clustering'].mean():.4f} ± {null_df['avg_clustering'].std():.4f}"
summary['lift_vs_null'] = round(float(mean(friend_scores) / null_df['mean_edge_similarity'].mean()), 3)
# z-score: how many null standard deviations the real value sits above the null mean
summary['z_similarity_vs_null'] = round(float((mean(friend_scores) - null_df['mean_edge_similarity'].mean()) / null_df['mean_edge_similarity'].std()), 1)
summary['z_assortativity_vs_null'] = round(float((summary['country_assortativity'] - null_df['country_assortativity'].mean()) / null_df['country_assortativity'].std()), 1)
print('Null model:', {k: summary[k] for k in summary if 'null' in k})

# Stricter null: keep each user's degree AND keep friendships inside the same country.
# Only same-country friendships are used, and each country's internal friendships are
# rewired among users of that country. This asks: within a country, are real friends
# more alike than random partners with the same number of friends?
within_edges = [(u, v) for u, v in G.edges if country[u] == country[v]]
within_friend_mean = mean(edge_scores(G.edge_subgraph(within_edges)))
strict_runs = []
for s in range(10):
    rewired = []
    for c in by_country:
        H = nx.Graph([(u, v) for u, v in within_edges if country[u] == c])
        m = H.number_of_edges()
        if m >= 2:
            try:
                nx.double_edge_swap(H, nswap=10 * m, max_tries=200 * m, seed=s)
            except nx.NetworkXAlgorithmError:
                pass   # very small countries may run out of valid swaps; keep what was done
        rewired.extend(H.edges)
    strict_runs.append(mean(edge_scores(nx.Graph(rewired))))
summary['within_country_friend_similarity'] = round(within_friend_mean, 4)
summary['null_country_degree_similarity'] = f"{mean(strict_runs):.4f} ± {statistics.stdev(strict_runs):.4f}"
summary['lift_vs_country_degree_null'] = round(within_friend_mean / mean(strict_runs), 3)
summary['z_similarity_vs_country_degree_null'] = round((within_friend_mean - mean(strict_runs)) / statistics.stdev(strict_runs), 1)
print('Country + degree null:', summary['null_country_degree_similarity'], 'lift', summary['lift_vs_country_degree_null'])

# ---------- 7. Communities vs countries ----------
comms = nx.community.louvain_communities(G, seed=SEED)
comm_of = {x: i for i, group in enumerate(comms) for x in group}
nx.set_node_attributes(G, comm_of, 'community')
summary['louvain_communities'] = len(comms)
summary['modularity'] = round(nx.community.modularity(G, comms), 3)
summary['nmi_community_country'] = round(normalized_mutual_info_score([country[u] for u in nodes], [comm_of[u] for u in nodes]), 3)
# modularity of the country partition itself, for comparison
summary['modularity_country_partition'] = round(nx.community.modularity(G, by_country.values()), 3)
print('Louvain:', summary['louvain_communities'], summary['modularity'], 'NMI', summary['nmi_community_country'])

nx.set_node_attributes(G, degrees, 'degree')
nx.set_node_attributes(G, {u: len(artist_sets[u]) for u in nodes}, 'n_artists')
nx.write_graphml(G, 'results/lastfm_network.graphml')
with open('results/summary.json', 'w') as f:
    json.dump(summary, f, indent=2, default=str)

# ---------- 8. Figures ----------
deg_counts = Counter(degrees.values())
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(list(deg_counts.keys()), list(deg_counts.values()), 'o', color=FRIENDS, markersize=4, alpha=0.8)
ax.set_xlabel('Degree (number of friends)')
ax.set_ylabel('Number of users')
ax.set_title('Degree distribution of the LastFM Asia network')
fig.savefig('figures/fig1_degree_distribution.png', dpi=200, bbox_inches='tight')

fig, ax = plt.subplots(figsize=(7, 4))
bins = [i / 50 for i in range(51)]
for scores, label, col in [(stranger_scores, 'Random strangers', RANDOM),
                           (same_country_scores, 'Same-country strangers', SAME),
                           (friend_scores, 'Friends', FRIENDS)]:
    ax.hist(scores, bins=bins, density=True, histtype='step', linewidth=2, color=col,
            label=f'{label} (mean {mean(scores):.3f})')
    ax.axvline(mean(scores), linestyle='--', color=col, linewidth=1.2)
ax.set_xlabel('Taste similarity (cosine of liked-artist sets)')
ax.set_ylabel('Density')
ax.set_title('Friends share more music taste than strangers')
ax.legend(frameon=False)
fig.savefig('figures/fig3_taste_similarity.png', dpi=200, bbox_inches='tight')

fig, ax = plt.subplots(figsize=(7, 5))
labels = [f'country {c} (n={u})' for c, u in zip(per_country['country'], per_country['users'])]
ax.barh(labels, per_country['lift'], color=FRIENDS, height=0.7)
ax.axvline(1, linestyle='--', color='black', linewidth=1)
ax.text(1.01, -0.9, 'no difference', fontsize=8)
ax.set_xlabel('Lift (friend similarity ÷ same-country stranger similarity)')
ax.set_title(f'Taste homophily holds in all {len(per_country)} countries tested')
fig.savefig('figures/fig4_per_country_lift.png', dpi=200, bbox_inches='tight')

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, col, name, rho, p in [(axes[0], 'users', 'Users in country (log scale)', rho_size, p_size),
                              (axes[1], 'internal_density', 'Internal friendship density (log scale)', rho_dens, p_dens)]:
    ax.scatter(per_country[col], per_country['lift'], color=FRIENDS, s=40)
    for _, r in per_country.iterrows():
        ax.annotate(str(int(r['country'])), (r[col], r['lift']), textcoords='offset points', xytext=(4, 3), fontsize=7)
    ax.set_xscale('log')
    ax.set_xlabel(name)
    ax.set_title(f'Spearman ρ = {rho:.2f} (p = {p:.3f})', fontsize=10)
axes[0].set_ylabel('Lift vs same-country strangers')
fig.suptitle('Is taste homophily stronger in bigger or denser countries?')
fig.savefig('figures/fig6_lift_vs_size_density.png', dpi=200, bbox_inches='tight')

bars = [('Random strangers', mean(stranger_scores), 0, RANDOM),
        ('Rewired network\n(degree-preserving null, 10 runs)', null_df['mean_edge_similarity'].mean(), null_df['mean_edge_similarity'].std(), '#8a8a8a'),
        ('Same-country strangers', mean(same_country_scores), 0, SAME),
        ('Rewired inside each country\n(degree + country null, 10 runs)', mean(strict_runs), statistics.stdev(strict_runs), '#555555'),
        ('Real friends', mean(friend_scores), 0, FRIENDS)]
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh([b[0] for b in bars], [b[1] for b in bars], xerr=[b[2] for b in bars], color=[b[3] for b in bars], height=0.6)
for i, b in enumerate(bars):
    ax.text(b[1] + 0.004, i, f'{b[1]:.3f}', va='center', fontsize=9)
ax.set_xlim(0, 0.31)
ax.set_xlabel('Mean taste similarity (cosine)')
ax.set_title('Real friends vs strangers and null models')
ax.grid(axis='y', visible=False)
fig.savefig('figures/fig5_null_model.png', dpi=200, bbox_inches='tight')

print('\nSaved results/summary.json, results/*.csv, results/lastfm_network.graphml, figures/*.png')
