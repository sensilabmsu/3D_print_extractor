
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"      
PAGE = "#f9f9f7"         
INK = "#0b0b0b"         
INK_2 = "#52514e"       
MUTED = "#898781"        
GRID = "#e1e0d9"         
AXIS = "#c3c2b7"        

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")

# --- status palette: reserved for severity only
SEVERITY_COLOR = {"minor": "#fab219", "major": "#ec835a", "critical": "#d03b3b"}
SEVERITY_ICON = {"minor": "•", "major": "▲", "critical": "■"}
SEVERITY_ORDER = {"critical": 0, "major": 1, "minor": 2}
SEVERITIES = ("critical", "major", "minor")

FONT = ["system-ui", "-apple-system", "Helvetica Neue", "DejaVu Sans"]


def style_ax(ax, *, grid_axis: str = "x") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.8)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, lw=0.6, alpha=0.9)
    ax.set_axisbelow(True)


def new_figure(figsize) -> plt.Figure:
    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor(SURFACE)
    return fig


def title(ax, text: str, subtitle: str = "") -> None:

    if subtitle:
        ax.annotate(text, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 24), textcoords="offset points",
                    fontsize=12.5, color=INK, va="baseline", ha="left")
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 9), textcoords="offset points",
                    fontsize=8.5, color=MUTED, va="baseline", ha="left")
    else:
        ax.annotate(text, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 10), textcoords="offset points",
                    fontsize=12.5, color=INK, va="baseline", ha="left")


def severity_handles(present=SEVERITIES):
    return [plt.Line2D([], [], marker="s", ls="", ms=7,
                       color=SEVERITY_COLOR[s],
                       label=f"{SEVERITY_ICON[s]} {s}")
            for s in SEVERITIES if s in present]


def footer(fig, text: str) -> None:
    fig.text(0.006, 0.008, text, fontsize=7.5, color=MUTED)


def no_data(ax, message: str) -> None:
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center",
            fontsize=9.5, color=MUTED, style="italic")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
