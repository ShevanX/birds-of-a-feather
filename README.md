# Birds of a Feather: Taste Homophily in the LastFM Asia Social Network

CSCI 4430 Complex Networks, Saint Mary's University, Fall 2026
Camille Williams and Shevan Nadiranga

Do LastFM users who follow each other like more of the same artists than users who don't, once you control for country? This repo holds the code, data and outputs behind our report and slides.

## Data

`data/` is the SNAP LastFM Asia network (Rozemberczki and Sarkar, 2020), collected from the LastFM API in March 2020.

- `lastfm_asia_edges.csv`: 27,806 mutual-follow edges between 7,624 users
- `lastfm_asia_target.csv`: anonymized country label (0 to 17) for each user
- `lastfm_asia_features.json`: the artists each user liked (7,842 distinct artists)

Source: https://snap.stanford.edu/data/feather-lastfm-social.html

## Network

- Node = LastFM user. Attributes: country, set of liked artists.
- Edge = mutual follow. Undirected, unweighted, one snapshot.

## How to run

```
pip install -r requirements.txt
python final_analysis.py          # about 5 to 10 minutes
python cytoscape_figures.py       # optional: needs Cytoscape 3.10 open, makes Figure 2
```

`final_analysis.py` does everything else in one pass:

1. Builds the graph and computes structure stats (degree, clustering, paths, diameter).
2. Country homophily: share of same-country edges and categorical assortativity.
3. Taste similarity (cosine of liked-artist sets) for friends vs random strangers vs same-country strangers, the lift, a one-sided Mann-Whitney U test, and a 10-seed robustness check.
4. The same comparison inside each country with at least 30 internal friendships.
5. Spearman correlation of per-country lift with country size and internal density.
6. Degree-preserving null model: 10 rewirings with double edge swaps (10 swaps per edge). A stricter null also keeps country: same-country friendships are rewired only among users of the same country (10 runs).
7. Louvain communities (seed 42), modularity, and NMI against country.

## Outputs

| File | What it is |
| --- | --- |
| `results/summary.json` | every headline number in the report |
| `results/per_country_results.csv` | lift and p-value per country |
| `results/null_model_runs.csv` | the 10 rewired networks |
| `results/lastfm_network.graphml` | graph with country, community, degree, n_artists |
| `results/lastfm_final.cys` | Cytoscape session used for Figure 2 |
| `figures/fig1_degree_distribution.png` | degree distribution, log-log |
| `figures/fig2_network_country_vs_community.png` | Cytoscape layout coloured by country and by community |
| `figures/fig3_taste_similarity.png` | similarity distributions, three pair types |
| `figures/fig4_per_country_lift.png` | lift per country |
| `figures/fig5_null_model.png` | real friends vs strangers and both null models |
| `figures/fig6_lift_vs_size_density.png` | lift vs country size and density |

## Main results (seed 42)

| Measure | Value |
| --- | --- |
| Same-country friendships | 87.4% (rewired: 12.2%) |
| Country assortativity | 0.856 (rewired: 0.00) |
| Mean similarity: friends / same-country strangers / random strangers | 0.265 / 0.151 / 0.123 |
| Lift vs same-country strangers | 1.76 (10 seeds: 1.757 ± 0.007) |
| Lift vs random strangers | 2.15 (10 seeds: 2.168 ± 0.009) |
| Lift vs degree-preserving null | 1.79 |
| Lift vs degree + country null (same-country friends 0.267 vs 0.196) | 1.36 |
| Countries with lift > 1 | 17 of 17, all p < 0.001 |
| Lift vs size / density (Spearman) | ρ = 0.15, p = 0.57 / ρ = −0.30, p = 0.25 |
| Louvain communities, modularity, NMI with country | 27, 0.815, 0.633 |

Louvain is randomized. A different NetworkX version can give a slightly different community count.

## Reference

B. Rozemberczki and R. Sarkar. Characteristic Functions on Graphs: Birds of a Feather, from Statistical Descriptors to Parametric Models. CIKM 2020. arXiv:2005.07959.
