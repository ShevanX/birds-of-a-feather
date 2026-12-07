# Network pictures for Figure 2 (country vs Louvain community), made in Cytoscape.
# Needs Cytoscape 3.10 open (CyREST on port 1234) and results/lastfm_network.graphml
# from final_analysis.py.
#   pip install py4cytoscape requests pillow matplotlib
#   python cytoscape_figures.py [cytoscape_url]
# Default URL is http://localhost:1234/v1. From WSL, pass the Windows host, e.g. http://172.26.144.1:1234/v1

import io, os, sys
import requests
import py4cytoscape as p4c
from PIL import Image, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

B = sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:1234/v1'
HERE = os.path.dirname(os.path.abspath(__file__))
GRAPHML = os.path.join(HERE, 'results', 'lastfm_network.graphml')
PAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']

# Cytoscape runs on Windows, so give it a Windows path when this script runs under WSL
path = GRAPHML
if path.startswith('/mnt/'):
    path = path[5].upper() + ':' + path[6:].replace('/', '\\')
res = requests.post(B + '/commands/network/load file', json={'file': path}).json()
if res['errors']:
    sys.exit(f'Cytoscape could not load the graph: {res["errors"]}')
suid = res['data']['networks'][0]
view = p4c.get_network_views(network=suid, base_url=B)[0]
p4c.layout_network('force-directed defaultSpringLength=40 numIterations=100', network=suid, base_url=B)

table = p4c.get_table_columns(columns=['country', 'community'], network=suid, base_url=B)
tops = {}
for attr in ['country', 'community']:
    tops[attr] = table[attr].value_counts().index[:8].tolist()   # colour the 8 largest groups, rest grey
    style = f'by_{attr}'
    if style in p4c.get_visual_style_names(base_url=B):
        p4c.delete_visual_style(style, base_url=B)
    defaults = {'NODE_SHAPE': 'ELLIPSE', 'NODE_FILL_COLOR': '#c8c8c8', 'NODE_BORDER_WIDTH': 0,
                'NODE_LABEL_TRANSPARENCY': 0, 'EDGE_STROKE_UNSELECTED_PAINT': '#9a9a9a',
                'NETWORK_BACKGROUND_PAINT': '#ffffff'}
    mapping = p4c.map_visual_property('NODE_FILL_COLOR', attr, 'd', [str(x) for x in tops[attr]], PAL,
                                      network=suid, base_url=B)
    p4c.create_visual_style(style, defaults=defaults, mappings=[mapping], base_url=B)
    p4c.lock_node_dimensions(True, style, base_url=B)
    p4c.set_node_size_default(45, style, base_url=B)
    p4c.set_edge_line_width_default(1.5, style, base_url=B)
    p4c.set_edge_opacity_default(60, style, base_url=B)
    p4c.set_visual_style(style, network=suid, base_url=B)
    p4c.fit_content(network=suid, base_url=B)
    png = requests.get(f'{B}/networks/{suid}/views/{view}.png', params={'h': 3000}).content
    im = Image.open(io.BytesIO(png)).convert('RGB')
    im.crop(ImageOps.invert(im).getbbox()).save(os.path.join(HERE, 'figures', f'cyto_{attr}.png'))

fig, axes = plt.subplots(1, 2, figsize=(12, 7))
fig.subplots_adjust(wspace=0.15)
for ax, attr, title in [(axes[0], 'country', '(a) Coloured by country'),
                        (axes[1], 'community', '(b) Coloured by Louvain community')]:
    ax.imshow(plt.imread(os.path.join(HERE, 'figures', f'cyto_{attr}.png')))
    ax.axis('off')
    ax.set_title(title, fontsize=12)
    handles = [Line2D([], [], marker='o', ls='', color=c, label=f'{attr} {t}') for t, c in zip(tops[attr], PAL)]
    handles.append(Line2D([], [], marker='o', ls='', color='#c8c8c8', label='all others'))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False,
              fontsize=9, columnspacing=1.2, handletextpad=0.3)
fig.suptitle('Same force-directed Cytoscape layout; the 8 largest groups in each panel are coloured, the rest are grey',
             fontsize=11, y=0.93)
fig.savefig(os.path.join(HERE, 'figures', 'fig2_network_country_vs_community.png'), dpi=200, bbox_inches='tight')
print('Saved figures/cyto_country.png, figures/cyto_community.png, figures/fig2_network_country_vs_community.png')
