import matplotlib.pyplot as plt

PT_BLUE   = "#4477AA"
PT_RED    = "#EE6677"
PT_GREEN  = "#228833"
PT_YELLOW = "#CCBB44"
PT_CYAN   = "#66CCEE"
PT_PURPLE = "#AA3377"
PT_GREY   = "#BBBBBB"

FIELD_BLUE = "#3A5ED6"
FIELD_ORANGE = "#FC8328"

PALETTE = [PT_BLUE, PT_RED, PT_GREEN, PT_YELLOW, PT_CYAN, PT_PURPLE, PT_GREY]

plt.rcParams["axes.prop_cycle"] = plt.cycler(color=PALETTE)

plt.rcParams['text.usetex'] = True
plt.rcParams['text.latex.preamble'] = '\\renewcommand{\\rmdefault}{ptm}\\renewcommand{\\sfdefault}{phv}' + '\\usepackage{amsmath}\\usepackage{amssymb}'
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 9

plt.rcParams['legend.fontsize'] = 'small'
plt.rcParams['xtick.labelsize'] = 'small'
plt.rcParams['ytick.labelsize'] = 'small'
plt.rcParams['axes.labelsize'] = 'small'
plt.rcParams['axes.titlesize'] = 'medium'


plt.rcParams['axes.linewidth'] = 0.75
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

plt.rcParams['lines.linewidth'] = 1.0
plt.rcParams['lines.markersize'] = 3

plt.rcParams['xtick.major.width'] = 0.6
plt.rcParams['ytick.major.width'] = 0.6
plt.rcParams['xtick.minor.width'] = 0.6
plt.rcParams['ytick.minor.width'] = 0.6
plt.rcParams['xtick.major.size'] = 2.5
plt.rcParams['ytick.major.size'] = 2.5
plt.rcParams['xtick.minor.size'] = 2.5 / 2
plt.rcParams['ytick.minor.size'] = 2.5 / 2

plt.rcParams['legend.frameon'] = False

plt.rcParams['figure.dpi'] = 300

plt.rcParams['figure.figsize'] = (5.5, 3.399186938124422)
plt.rcParams['figure.constrained_layout.use'] = True
plt.rcParams['figure.autolayout'] = False
plt.rcParams['savefig.pad_inches'] = 0.015


colors = {
    'rbf': 'C0',
    'lapl_sharp': 'C1',
    'drift_rbf': 'C2',
    'drift_lapl': 'black',
    'naive_drift_lapl': 'C3',
    'naive_drift_rbf': 'C4',
}

labels = {
    'rbf': '$\\text{log-KDE-Gauss}^\\#$',
    'lapl_sharp': '$\\text{log-KDE-Laplace}^\\#$',
    'drift_lapl': 'Drifting-Laplace',
    'drift_rbf': 'Drifting-Gauss',
    'naive_drift_lapl': 'Naive-Laplace',
    'naive_drift_rbf': 'Naive-Gauss'
}

markers = {
    'rbf': '^',
    'lapl_sharp': 'D',
    'drift_rbf': 's',
    'drift_lapl': 'o',
    'naive_drift_lapl': 'p',
    'naive_drift_rbf': 'p',
}