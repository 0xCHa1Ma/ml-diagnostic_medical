"""
Identité visuelle du dashboard : couleurs, gabarit des graphiques plotly et composants HTML.

Palette vérifiée pour les daltonismes (protanopie, deutéranopie, tritanopie) :
bénin = bleu, malin = orange. Les couleurs ne portent jamais seules l'information :
chaque série a aussi une légende ou une étiquette.
"""
from __future__ import annotations

# --- couleurs -----------------------------------------------------------------
COL_B = "#257de0"          # bénin
COL_M = "#f47230"          # malin
GRIS = "#b9bec7"           # neutre (accord, éléments de contexte)
INK = "#1b2430"            # texte principal
INK_2 = "#5b6472"          # texte secondaire
LIGNE = "#e6e9ee"          # grilles et bordures
ACCENT = "#1f3a5f"         # bleu nuit (navigation, titres)
DIVERGENT = [[0.0, "#1d5fae"], [0.25, "#7fb0ea"], [0.5, "#efefef"], [0.75, "#f2a09f"], [1.0, "#c22f30"]]
FAMILLES = {"mean": "#257de0", "se": "#8a93a3", "worst": "#f47230"}
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


# --- gabarit plotly -------------------------------------------------------------
def style(fig, height: int = 420, legend: bool = True):
    """Applique le style commun à une figure plotly (axes discrets, survol lisible)."""
    fig.update_layout(
        template="plotly_white", height=height, font=dict(family=FONT, size=13, color=INK),
        margin=dict(l=8, r=8, t=36, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff",
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=LIGNE, font=dict(family=FONT, size=12, color=INK)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=12, color=INK_2), title=None),
    )
    fig.update_xaxes(gridcolor=LIGNE, zerolinecolor="#cfd4dc", linecolor=LIGNE, ticks="",
                     title_font=dict(size=12, color=INK_2), tickfont=dict(size=11, color=INK_2))
    fig.update_yaxes(gridcolor=LIGNE, zerolinecolor="#cfd4dc", linecolor=LIGNE, ticks="",
                     title_font=dict(size=12, color=INK_2), tickfont=dict(size=11, color=INK_2))
    return fig


PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
                 "toImageButtonOptions": {"format": "png", "scale": 2}}


# --- feuille de style de l'application --------------------------------------------
CSS = f"""
<style>
html, body, [class*="css"], .stMarkdown, .stText {{ font-family: {FONT}; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}

.page-head {{ border-bottom: 1px solid {LIGNE}; padding-bottom: .9rem; margin-bottom: 1.4rem; }}
.page-head .eyebrow {{ font-size: .74rem; font-weight: 600; letter-spacing: .09em; text-transform: uppercase;
                       color: {COL_B}; margin-bottom: .25rem; }}
.page-head h1 {{ font-size: 1.85rem; font-weight: 700; margin: 0; padding: 0; }}
.page-head p {{ color: {INK_2}; font-size: .98rem; margin: .4rem 0 0 0; max-width: 860px; line-height: 1.5; }}

.kpi {{ background: #fff; border: 1px solid {LIGNE}; border-radius: 12px; padding: 1rem 1.15rem;
        height: 100%; box-shadow: 0 1px 2px rgba(16,24,40,.04); }}
.kpi .label {{ font-size: .78rem; color: {INK_2}; font-weight: 500; text-transform: uppercase; letter-spacing: .05em; }}
.kpi .value {{ font-size: 1.85rem; font-weight: 700; color: {INK}; line-height: 1.15; margin-top: .3rem;
               font-variant-numeric: tabular-nums; }}
.kpi .sub {{ font-size: .82rem; color: {INK_2}; margin-top: .3rem; line-height: 1.35; }}
.kpi.b {{ border-top: 3px solid {COL_B}; }} .kpi.m {{ border-top: 3px solid {COL_M}; }}
.kpi.n {{ border-top: 3px solid {ACCENT}; }}

.section {{ font-size: 1.05rem; font-weight: 650; color: {INK}; margin: 1.6rem 0 .2rem 0; }}
.section-sub {{ font-size: .88rem; color: {INK_2}; margin: 0 0 .6rem 0; line-height: 1.45; }}

.card {{ background: #fff; border: 1px solid {LIGNE}; border-radius: 12px; padding: 1rem 1.2rem;
         box-shadow: 0 1px 2px rgba(16,24,40,.04); height: 100%; }}
.card .step {{ font-size: .72rem; font-weight: 700; color: {COL_B}; letter-spacing: .08em; text-transform: uppercase; }}
.card .title {{ font-weight: 650; color: {INK}; margin: .2rem 0 .35rem 0; font-size: 1rem; }}
.card .body {{ font-size: .87rem; color: {INK_2}; line-height: 1.45; }}

.verdict {{ border-radius: 12px; padding: 1.1rem 1.3rem; border: 1px solid {LIGNE}; background: #fff;
            box-shadow: 0 1px 2px rgba(16,24,40,.04); }}
.verdict .tag {{ display: inline-block; font-size: .72rem; font-weight: 700; letter-spacing: .08em;
                 text-transform: uppercase; padding: .18rem .55rem; border-radius: 999px; color: #fff; }}
.verdict .titre {{ font-size: 1.45rem; font-weight: 700; color: {INK}; margin-top: .45rem; }}
.verdict .detail {{ font-size: .88rem; color: {INK_2}; margin-top: .3rem; font-variant-numeric: tabular-nums; }}

.note {{ font-size: .85rem; color: {INK_2}; background: #f6f8fb; border: 1px solid {LIGNE};
         border-radius: 10px; padding: .75rem 1rem; line-height: 1.5; }}
.note b {{ color: {INK}; }}
.alert {{ font-size: .88rem; border-radius: 10px; padding: .75rem 1rem; line-height: 1.5;
          border: 1px solid #f3c9b3; background: #fff6f1; color: #6b2f12; }}
.ok {{ font-size: .88rem; border-radius: 10px; padding: .75rem 1rem; line-height: 1.5;
       border: 1px solid #bfd8f6; background: #f2f7fe; color: #12355f; }}

[data-testid="stSidebar"] {{ background: #f7f8fa; border-right: 1px solid {LIGNE}; }}
.brand {{ padding: .2rem 0 1rem 0; border-bottom: 1px solid {LIGNE}; margin-bottom: .6rem; }}
.brand .t {{ font-weight: 700; color: {INK}; font-size: 1.02rem; line-height: 1.3; }}
.brand .s {{ font-size: .8rem; color: {INK_2}; margin-top: .25rem; line-height: 1.4; }}
.side-foot {{ font-size: .76rem; color: {INK_2}; line-height: 1.45; margin-top: 1rem; }}

div[data-testid="stPlotlyChart"] {{ background: #fff; border: 1px solid {LIGNE}; border-radius: 12px;
                                     padding: .4rem .5rem .2rem .5rem; }}
</style>
"""


# --- composants ----------------------------------------------------------------
def page_header(eyebrow: str, title: str, intro: str = "") -> str:
    return (f'<div class="page-head"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1>'
            + (f"<p>{intro}</p>" if intro else "") + "</div>")


def kpi(label: str, value: str, sub: str = "", tone: str = "n") -> str:
    return (f'<div class="kpi {tone}"><div class="label">{label}</div><div class="value">{value}</div>'
            + (f'<div class="sub">{sub}</div>' if sub else "") + "</div>")


def section(title: str, sub: str = "") -> str:
    return f'<div class="section">{title}</div>' + (f'<div class="section-sub">{sub}</div>' if sub else "")


def card(step: str, title: str, body: str) -> str:
    return f'<div class="card"><div class="step">{step}</div><div class="title">{title}</div><div class="body">{body}</div></div>'


def fr(x: float, d: int = 1, pct: bool = False) -> str:
    """Nombre au format français (virgule décimale)."""
    s = f"{x * 100 if pct else x:.{d}f}".replace(".", ",")
    return s + (" %" if pct else "")
