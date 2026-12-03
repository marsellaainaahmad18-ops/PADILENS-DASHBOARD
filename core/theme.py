"""Design system PadiLens: CSS, template Plotly, dan komponen HTML kecil."""
import base64
import html
import os
from functools import lru_cache

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from core.config import (ASSETS, CHARCOAL, CLASS_COLOR, CLASSES, DEEP_FOREST, GOLD, IVORY, LINE, MUTED,
                         RICE_GREEN, SAGE, WHITE)

LOGO_SVG = """<svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<circle cx="28" cy="28" r="19" fill="none" stroke="{ring}" stroke-width="4"/>
<path d="M28 13c7 6 8.5 16 0 30c-8.5-14-7-24 0-30z" fill="{leaf}"/>
<path d="M28 18v22" stroke="{vein}" stroke-width="1.6" stroke-linecap="round"/>
<path d="M42 42l12 12" stroke="{ring}" stroke-width="5" stroke-linecap="round"/>
</svg>"""


def logo(ring=GOLD, leaf=SAGE, vein=DEEP_FOREST):
    return LOGO_SVG.format(ring=ring, leaf=leaf, vein=vein)


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Fraunces:opsz,wght@9..144,500;9..144,600&family=DM+Serif+Display&display=swap');
:root {{ --forest:{DEEP_FOREST}; --green:{RICE_GREEN}; --sage:{SAGE}; --gold:{GOLD}; --ivory:{IVORY}; --ink:{CHARCOAL}; --muted:{MUTED}; --line:{LINE}; }}
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea, button, table, td, th {{ font-family: 'Plus Jakarta Sans', 'Inter', system-ui, sans-serif; }}
[class^='pl-'], [class*=' pl-'], [data-testid='stMarkdownContainer'] {{ font-family: 'Plus Jakarta Sans', 'Inter', system-ui, sans-serif; }}
h1, h2, h3, h4 {{ font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important; color: var(--ink); letter-spacing: -0.01em; }}
[data-testid="stAppViewContainer"] {{ background: var(--ivory); }}
header[data-testid="stHeader"] {{ background: transparent; height: 2.6rem; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], footer {{ display: none !important; }}
[data-testid="stMainBlockContainer"], .block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px; }}

/* Sidebar */
[data-testid="stSidebar"] {{ background: var(--forest); border-right: 0; }}
[data-testid="stSidebar"] * {{ color: #E8ECE3; }}
[data-testid="stSidebarNav"] {{ padding-top: .2rem; }}
[data-testid="stSidebarNavLink"] {{ border-radius: 4px; margin: 1px 0; padding: .42rem .7rem; }}
[data-testid="stSidebarNavLink"] span {{ font-size: .9rem; font-weight: 500; color: #D6DDD2 !important; }}
[data-testid="stSidebarNavLink"]:hover {{ background: rgba(255,255,255,.06); }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: rgba(213,181,104,.14); }}
[data-testid="stSidebarNavLink"][aria-current="page"] span {{ color: var(--gold) !important; font-weight: 600; }}
[data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] {{ color: var(--sage) !important; }}
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {{ color: var(--gold) !important; }}
[data-testid="stSidebarNavSeparator"] {{ border-color: rgba(255,255,255,.12); }}
.pl-brand {{ display:flex; align-items:center; gap:.7rem; padding:.2rem 0 1rem 0; border-bottom:1px solid rgba(255,255,255,.12); margin-bottom:1rem; }}
.pl-brand svg {{ width:42px; height:42px; flex:none; }}
.pl-brand .n {{ font-family:'DM Serif Display', serif; font-size:1.55rem; color:#F3F1E7; line-height:1; }}
.pl-brand .t {{ font-size:.68rem; color:var(--sage) !important; letter-spacing:.04em; margin-top:.25rem; }}
.pl-side-foot {{ font-size:.72rem; line-height:1.5; color:#AEBAA9 !important; border-top:1px solid rgba(255,255,255,.12); padding-top:.8rem; margin-top:1.2rem; }}
.pl-side-foot b {{ color:#E8ECE3 !important; font-weight:600; }}

/* Header halaman */
.pl-kicker {{ font-size:.74rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; color:#9A7F3B; margin-bottom:.35rem; }}
.pl-title {{ font-size:2.05rem; font-weight:700; color:var(--ink); line-height:1.15; margin:0 0 .5rem 0; letter-spacing:-.02em; }}
.pl-lead {{ font-size:1.02rem; color:var(--muted); max-width:820px; line-height:1.6; margin-bottom:1.3rem; }}
.pl-h2 {{ font-size:1.22rem; font-weight:700; color:var(--ink); margin:1.6rem 0 .25rem 0; }}
.pl-sub {{ font-size:.92rem; color:var(--muted); margin:0 0 .8rem 0; max-width:860px; line-height:1.55; }}

/* Kontainer */
.pl-panel {{ background:#fff; border:1px solid var(--line); border-radius:6px; padding:1.1rem 1.25rem; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-color: var(--line) !important; border-radius: 6px !important; background: #fff; }}
.pl-statband {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); background:#fff; border:1px solid var(--line); border-radius:6px; }}
.pl-stat {{ padding:1rem 1.1rem; border-right:1px solid var(--line); }}
.pl-stat:last-child {{ border-right:0; }}
.pl-stat .v {{ font-size:1.65rem; font-weight:700; color:var(--forest); line-height:1.1; }}
.pl-stat .l {{ font-size:.78rem; font-weight:600; color:var(--ink); margin-top:.3rem; }}
.pl-stat .s {{ font-size:.72rem; color:var(--muted); margin-top:.15rem; }}
@media (max-width: 700px) {{ .pl-stat {{ border-right:0; border-bottom:1px solid var(--line); }} .pl-title {{ font-size:1.6rem; }} }}

.pl-note {{ border-radius:6px; padding:.85rem 1rem; font-size:.9rem; line-height:1.55; margin:.6rem 0 1rem 0; }}
.pl-note .h {{ font-size:.7rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.25rem; }}
.pl-note.insight {{ background:#EEF2EA; color:#2C3E33; }} .pl-note.insight .h {{ color:{RICE_GREEN}; }}
.pl-note.caveat {{ background:#F7F0DE; color:#4A3F22; }} .pl-note.caveat .h {{ color:#9A7F3B; }}
.pl-note.method {{ background:#fff; border:1px solid var(--line); color:var(--ink); }} .pl-note.method .h {{ color:var(--muted); }}
.pl-note.danger {{ background:#F6E7E1; color:#5A2E1E; }} .pl-note.danger .h {{ color:#9C4A2C; }}

.pl-chip {{ display:inline-flex; align-items:center; gap:.4rem; padding:.28rem .65rem; border-radius:999px; font-size:.82rem; font-weight:600; margin:.15rem .3rem .15rem 0; border:1px solid var(--line); background:#fff; color:var(--ink); }}
.pl-chip i {{ width:.62rem; height:.62rem; border-radius:50%; display:inline-block; }}

.pl-finding {{ display:grid; grid-template-columns: 2.2rem 1fr; gap:.2rem .6rem; padding:.75rem 0; border-bottom:1px solid var(--line); }}
.pl-finding:last-child {{ border-bottom:0; }}
.pl-finding .no {{ font-family:'DM Serif Display', serif; font-size:1.5rem; color:var(--gold); line-height:1; }}
.pl-finding .tx b {{ color:var(--ink); }} .pl-finding .tx {{ font-size:.92rem; color:#3A4740; line-height:1.55; }}

table.pl-table {{ width:100%; border-collapse:collapse; font-size:.86rem; background:#fff; }}
table.pl-table th {{ text-align:left; font-weight:600; color:var(--muted); border-bottom:1px solid var(--ink); padding:.45rem .5rem; font-size:.76rem; text-transform:uppercase; letter-spacing:.04em; }}
table.pl-table td {{ border-bottom:1px solid var(--line); padding:.45rem .5rem; color:var(--ink); }}
table.pl-table td.num {{ text-align:right; font-variant-numeric: tabular-nums; }}
table.pl-table tr.hl td {{ background:#F3F5EE; font-weight:600; }}

/* Komponen Streamlit */
.stButton > button, [data-testid="stDownloadButton"] button {{ border-radius:4px; font-weight:600; border:1px solid var(--line); }}
[data-testid="stBaseButton-primary"] {{ background: var(--green) !important; border-color: var(--green) !important; color:#fff !important; }}
@media (hover: hover) and (pointer: fine) {{ [data-testid="stBaseButton-primary"]:hover {{ background: #46694F !important; }} }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.4rem; border-bottom:1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{ padding: .55rem 0; font-weight:600; color: var(--muted); }}
.stTabs [aria-selected="true"] {{ color: var(--forest) !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: var(--gold) !important; height:3px; }}
[data-testid="stExpander"] {{ border:1px solid var(--line); border-radius:6px; background:#fff; }}
[data-testid="stFileUploaderDropzone"] {{ background:#FAFBF7; border:1.5px dashed var(--sage); border-radius:6px; }}
[data-testid="stImageCaption"] {{ color: var(--muted); font-size:.78rem; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:6px; }}

/* Hero */
.pl-hero {{ position:relative; border-radius:8px; overflow:hidden; min-height:400px; display:flex; align-items:flex-end; background-size:cover; background-position:center; }}
.pl-hero .ov {{ position:absolute; inset:0; background: linear-gradient(90deg, rgba(20,40,32,.94) 0%, rgba(25,48,38,.82) 45%, rgba(25,48,38,.25) 100%); }}
.pl-hero .ct {{ position:relative; padding:2.4rem 2.6rem; max-width:690px; }}
.pl-hero .eyebrow {{ font-size:.74rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; color:var(--gold); }}
.pl-hero h1 {{ font-family:'DM Serif Display', serif !important; font-size:4.1rem; font-weight:400; color:#F5F3EA; margin:.2rem 0 .1rem 0; line-height:1; letter-spacing:0; }}
.pl-hero .tag {{ font-family:'DM Serif Display', serif; font-style:italic; font-size:1.45rem; color:var(--gold); margin-bottom:.8rem; }}
.pl-hero p {{ color:#DCE3D7; font-size:1rem; line-height:1.6; margin:0; }}
.pl-hero .sub {{ font-size:.84rem; color:#B9C6B3; margin-top:.7rem; }}
@media (max-width: 700px) {{ .pl-hero h1 {{ font-size:2.8rem; }} .pl-hero .ct {{ padding:1.5rem; }} .pl-hero {{ min-height:340px; }} }}
[data-testid="stPageLink"] a {{ border:1px solid var(--line); border-radius:4px; background:#fff; padding:.45rem .9rem; }}
@media (hover: hover) and (pointer: fine) {{ [data-testid="stPageLink"] a:hover {{ border-color: var(--green); background:#F3F5EE; }} }}
[data-testid="stPageLink"] p {{ font-weight:600; color:var(--forest); }}

/* Kartu penyakit */
.pl-cls {{ background:#fff; border:1px solid var(--line); border-radius:6px; overflow:hidden; height:100%; }}
.pl-cls img {{ width:100%; height:150px; object-fit:cover; display:block; }}
.pl-cls .b {{ padding:.75rem .9rem .9rem; }}
.pl-cls .nm {{ font-weight:700; font-size:.98rem; color:var(--ink); display:flex; align-items:center; gap:.45rem; }}
.pl-cls .en {{ font-size:.76rem; color:var(--muted); font-style:italic; margin:.1rem 0 .4rem; }}
.pl-cls .ds {{ font-size:.84rem; color:#3A4740; line-height:1.5; }}

/* Alur */
.pl-flow {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap:.6rem; }}
.pl-step {{ background:#fff; border:1px solid var(--line); border-radius:6px; padding:.75rem .85rem; position:relative; }}
.pl-step .k {{ font-size:.68rem; font-weight:700; color:#9A7F3B; letter-spacing:.1em; }}
.pl-step .t {{ font-weight:700; font-size:.9rem; color:var(--ink); margin:.2rem 0; }}
.pl-step .d {{ font-size:.78rem; color:var(--muted); line-height:1.45; }}
.pl-step.dark {{ background: var(--forest); border-color: var(--forest); }}
.pl-step.dark .t {{ color:#F3F1E7; }} .pl-step.dark .d {{ color:#BFCBB9; }}
.pl-stage {{ font-size:.72rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); margin:1rem 0 .45rem; }}

/* Hasil prediksi */
.pl-result {{ background:#fff; border:1px solid var(--line); border-radius:6px; padding:1.1rem 1.25rem; }}
.pl-result .lbl {{ font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); }}
.pl-result .main {{ font-size:1.6rem; font-weight:700; color:var(--ink); display:flex; align-items:center; gap:.55rem; margin:.2rem 0; }}
.pl-result .main i {{ width:.85rem; height:.85rem; border-radius:50%; display:inline-block; }}
.pl-result .pr {{ font-size:.9rem; color:var(--muted); }}
</style>
"""


def inject_css():
    st.markdown(CSS + MOBILE_CSS + REVAMP_CSS + MOBILE_V2_CSS, unsafe_allow_html=True)
    _inject_meta()


def _tmpl():
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", size=12.5, color=CHARCOAL), separators=",.",
        paper_bgcolor=WHITE, plot_bgcolor=WHITE, colorway=[RICE_GREEN, GOLD, "#956544", "#C77C40", SAGE, "#7E9C88", DEEP_FOREST],
        margin=dict(l=70, r=20, t=50, b=60), title=dict(font=dict(size=14, color=CHARCOAL), x=0, xanchor="left"),
        xaxis=dict(gridcolor="#EDF0EA", linecolor="#C9D1C4", zeroline=False, ticks="outside", tickcolor="#C9D1C4", automargin=True),
        yaxis=dict(gridcolor="#EDF0EA", linecolor="#C9D1C4", zeroline=False, automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11.5)),
        hoverlabel=dict(bgcolor=WHITE, bordercolor=LINE, font=dict(family="Plus Jakarta Sans, sans-serif", color=CHARCOAL)))
    return t


pio.templates["padilens"] = _tmpl()
pio.templates.default = "padilens"
PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"], "toImageButtonOptions": {"format": "png", "scale": 2}}


def show(fig, height=None, key=None):
    has_title = bool(fig.layout.title.text)
    has_legend = sum(1 for t in fig.data if t.showlegend is not False) > 1 or any(t.showlegend for t in fig.data)
    if has_title and has_legend:
        t = fig.layout.margin.t if fig.layout.margin.t is not None else 50
        fig.update_layout(margin_t=max(t, 88), title_y=0.985, title_yanchor="top", legend_y=1.02, legend_yanchor="bottom")
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, config=PLOT_CFG, key=key, theme=None)


def esc(t):
    return html.escape(str(t))


EMBED = {"on": False}


def page_header(num, kicker, title, lead=None, image=None):
    if EMBED["on"]:
        st.markdown(f'<div class="pl-sec"><div class="pl-sec-t">{esc(title)}</div>' + (f'<div class="pl-sec-l">{lead}</div>' if lead else "") + '</div>',
                    unsafe_allow_html=True)
        return
    bg = f"background-image:url('{img_uri(image)}');" if image and os.path.exists(image) else ""
    st.markdown(f'<div class="pl-banner{" has-img" if bg else ""}" style="{bg}"><div class="ov"></div><div class="ct">'
                f'<div class="pl-kicker">{esc(kicker)}</div><div class="pl-title">{esc(title)}</div>'
                + (f'<div class="pl-lead">{lead}</div>' if lead else "") + '</div></div>', unsafe_allow_html=True)


def h2(title, sub=None):
    st.markdown(f'<div class="pl-h2"><span class="bar"></span>{esc(title)}</div>' + (f'<div class="pl-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


def note(text, kind="insight", head=None):
    heads = {"insight": "Interpretasi", "caveat": "Perlu diperhatikan", "method": "Cara membaca", "danger": "Batasan"}
    st.markdown(f'<div class="pl-note {kind}"><div class="h">{esc(head or heads[kind])}</div>{text}</div>', unsafe_allow_html=True)


def statband(items):
    cells = "".join(f'<div class="pl-stat"><div class="v">{esc(v)}</div><div class="l">{esc(l)}</div>'
                    + (f'<div class="s">{esc(s)}</div>' if s else "") + '</div>' for v, l, s in items)
    st.markdown(f'<div class="pl-statband">{cells}</div>', unsafe_allow_html=True)


def chip(text, color):
    return f'<span class="pl-chip"><i style="background:{color}"></i>{esc(text)}</span>'


def class_legend():
    from core.config import CLASS_ID
    st.markdown("".join(chip(CLASS_ID[k], CLASS_COLOR[k]) for k in CLASSES), unsafe_allow_html=True)


@lru_cache(maxsize=256)
def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def img_uri(path):
    ext = os.path.splitext(path)[1].lower().strip(".")
    return f"data:image/{'jpeg' if ext in ('jpg', 'jpeg') else ext};base64,{b64(path)}"


def html_table(df, num_cols=(), highlight=None, fmt=None):
    fmt = fmt or {}
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cls = ' class="hl"' if highlight is not None and highlight(r) else ""
        tds = []
        for c in df.columns:
            v = r[c]
            v = fmt[c](v) if c in fmt else v
            tds.append(f'<td class="num">{esc(v)}</td>' if c in num_cols else f"<td>{esc(v)}</td>")
        rows.append(f"<tr{cls}>{''.join(tds)}</tr>")
    st.markdown(f'<table class="pl-table"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>', unsafe_allow_html=True)


def fnum(x, d=3):
    """Format angka gaya Indonesia (koma desimal)."""
    try:
        return f"{float(x):,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    except (TypeError, ValueError):
        return str(x)


def fint(x):
    return f"{int(x):,}".replace(",", ".")


NAV_CSS = """
<style>
.pl-navgrp { font-size:.66rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; color:#8FA08A !important; margin:1.2rem 0 .6rem .7rem; }
[data-testid='stSidebar'] [data-testid='stPageLink'] p { white-space: normal !important; }
@media (min-width: 900px) { [data-testid='stSidebar'][aria-expanded='true'] { min-width: 292px !important; max-width: 292px !important; } }
[data-testid="stSidebar"] [data-testid="stPageLink"] a { background:transparent; border:0; border-left:3px solid transparent; border-radius:0 4px 4px 0; padding:.38rem .6rem; }
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover { background:rgba(255,255,255,.06); }
[data-testid="stSidebar"] [data-testid="stPageLink"] p { color:#D6DDD2 !important; font-weight:500; font-size:.9rem; }
[data-testid="stSidebar"] [data-testid="stPageLink"] [data-testid="stIconMaterial"] { color:#A8B9A0 !important; }
.pl-navactive { display:flex; align-items:center; gap:.55rem; padding:.42rem .6rem; margin:.1rem 0 .45rem 0; border-left:3px solid #D5B568;
  background:rgba(213,181,104,.13); border-radius:0 4px 4px 0; color:#D5B568 !important; font-weight:600; font-size:.9rem; }
.pl-navactive .ic { font-family:'Material Symbols Rounded'; font-size:1.25rem; line-height:1; color:#D5B568 !important; font-weight:400; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.1rem; }
[data-testid="stSidebarHeader"] { height:1rem; padding:0; }
</style>
"""


def inject_nav_css():
    st.markdown(NAV_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=200)
def square(path, size=360):
    """Potongan persegi dari tengah foto, hanya untuk tampilan galeri."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (size, size))


MOBILE_CSS = """<style>@media (max-width: 700px) { table.pl-table { display:block; overflow-x:auto; white-space:nowrap; } .pl-flow { grid-template-columns: 1fr 1fr; } }</style>"""


def section_switch(key, options, header, image=None, icons=None):
    """Pemilih bagian di dalam satu menu. Hanya bagian terpilih yang dijalankan, jadi halaman tetap ringan."""
    num, kicker, title, lead = header
    page_header(num, kicker, title, lead, image=image)
    names = list(options)
    fmt = (lambda o: f"{icons[o]} {o}") if icons else (lambda o: o)
    choice = st.segmented_control("Bagian", names, default=names[0], key=key, label_visibility="collapsed", format_func=fmt)
    choice = choice or names[0]
    EMBED["on"] = True
    try:
        options[choice]()
    finally:
        EMBED["on"] = False


REVAMP_CSS = """
<style>
html, body, [data-testid="stAppViewContainer"] { font-size: 16.5px; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display:none !important; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 1280px; padding-top: .6rem !important; }
.pl-title, .pl-sec-t, .pl-stat .v, .pl-finding .no, .pl-cls .nm, .pl-result .main { font-family: 'Fraunces', 'DM Serif Display', Georgia, serif !important; }

/* Bar navigasi atas */
.pl-top { display:flex; align-items:center; gap:.7rem; }
.pl-top svg { width:38px; height:38px; }
.pl-top .n { font-family:'DM Serif Display', serif; font-size:1.6rem; color:#203D32; line-height:1; }
.pl-top .t { font-size:.72rem; color:#7A866F; letter-spacing:.02em; margin-top:.15rem; }
.pl-topline { border-bottom:1px solid #DCE2D8; margin:.35rem 0 1.1rem 0; }
.st-key-topnav [data-testid="stPageLink"] a { border:1px solid transparent; border-radius:999px; padding:.42rem 1rem; background:transparent; justify-content:center; }
@media (hover: hover) and (pointer: fine) { .st-key-topnav [data-testid="stPageLink"] a:hover { background:#EAF0E6; border-color:#D3DDCD; } }
.st-key-topnav [data-testid="stPageLink"] p { font-weight:600; color:#3A4A40 !important; font-size:.95rem; }
.st-key-topnav [data-testid='stMarkdownContainer'] { margin-bottom:0 !important; }
.st-key-topnav [data-testid='stElementContainer'] { margin-bottom:0 !important; }
.pl-navon { margin:0; display:flex; align-items:center; justify-content:center; gap:.45rem; border-radius:999px; padding:.42rem 1rem; background:#203D32; color:#F2E6C4; font-weight:600; font-size:.95rem; }
.pl-navon .ic { font-family:'Material Symbols Rounded'; font-size:1.2rem; color:#D5B568; font-weight:400; }

/* Banner halaman */
.pl-banner { position:relative; border-radius:14px; overflow:hidden; background:#203D32; background-size:cover; background-position:center; margin:.2rem 0 1.2rem 0; }
.pl-banner .ov { position:absolute; inset:0; background: linear-gradient(90deg, rgba(25,48,38,.97) 0%, rgba(25,48,38,.90) 55%, rgba(25,48,38,.55) 100%); }
.pl-banner:not(.has-img) .ov { background: transparent; }
.pl-banner .ct { position:relative; padding:1.8rem 2.2rem 1.7rem; max-width:860px; }
.pl-banner .pl-kicker { color:#D5B568; }
.pl-banner .pl-title { color:#F7F3E6; font-size:2.35rem; font-weight:600; letter-spacing:-.01em; }
.pl-banner .pl-lead { color:#CBD6C6; margin-bottom:0; font-size:1rem; }
.pl-banner .pl-lead b { color:#F2E6C4; }

/* Judul bagian */
.pl-sec { margin: 1.1rem 0 .4rem 0; padding: .2rem 0 .2rem 1rem; border-left:4px solid #D5B568; border-radius:0; }
.pl-sec-t { font-size:1.65rem; font-weight:600; color:#203D32; line-height:1.2; }
.pl-sec-l { font-size:.95rem; color:#5E6B63; margin-top:.35rem; max-width:900px; line-height:1.6; }
.pl-h2 { display:flex; align-items:center; gap:.55rem; font-size:1.18rem; font-weight:700; color:#203D32; margin:1.9rem 0 .3rem 0; }
.pl-h2 .bar { width:10px; height:10px; border-radius:3px; background:#D5B568; flex:none; }

/* Pemilih bagian */
[data-testid="stSegmentedControl"], div[data-testid="stButtonGroup"] { margin: .2rem 0 .4rem 0; }
div[data-testid="stButtonGroup"] button { border-radius:999px !important; padding:.45rem 1.05rem !important; border:1px solid #D3DDCD !important; background:#fff !important; margin-right:.4rem !important; }
div[data-testid="stButtonGroup"] button p { font-weight:600 !important; color:#3A4A40 !important; }
div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"], div[data-testid="stButtonGroup"] button[aria-checked="true"], div[data-testid="stButtonGroup"] button[aria-pressed="true"] { background:#52785B !important; border-color:#52785B !important; }
div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] p, div[data-testid="stButtonGroup"] button[aria-checked="true"] p, div[data-testid="stButtonGroup"] button[aria-pressed="true"] p, div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] span { color:#fff !important; }

/* KPI berwarna */
.pl-statband { border:0; background:transparent; gap:.8rem; }
.pl-stat { background:#fff; border:1px solid #DCE2D8 !important; border-radius:12px; border-top:4px solid #52785B !important; }
.pl-stat:nth-child(2) { border-top-color:#A8B9A0 !important; }
.pl-stat:nth-child(3) { border-top-color:#D5B568 !important; }
.pl-stat:nth-child(4) { border-top-color:#C77C40 !important; }
.pl-stat:nth-child(5) { border-top-color:#956544 !important; }
.pl-stat .v { font-size:2rem; font-weight:600; color:#203D32; }
.pl-stat .l { font-size:.82rem; }

/* Panel, catatan, kartu lebih lembut */
.pl-panel, .pl-result, .pl-cls, [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stExpander"] { border-radius:12px !important; }
.pl-note { border-radius:10px; border-left:4px solid transparent; }
.pl-note.insight { border-left-color:#52785B; } .pl-note.caveat { border-left-color:#D5B568; } .pl-note.danger { border-left-color:#C77C40; }
.pl-note.method { border-left:4px solid #A8B9A0; }
.pl-cls { transition: transform 150ms cubic-bezier(0.23, 1, 0.32, 1); } @media (hover: hover) and (pointer: fine) { .pl-cls:hover { transform: translateY(-2px); } }
.pl-cls img { height:170px; }
.pl-finding .no { font-size:1.9rem; }
.pl-result { border-top:5px solid #D5B568; }
.pl-result .main { font-size:2rem; font-weight:600; }
table.pl-table { border-radius:10px; overflow:hidden; }
table.pl-table th { background:#F3F5EE; }
.pl-hero { border-radius:16px; min-height:430px; }
.pl-hero h1 { font-size:4.4rem; }

.pl-empty { background:#fff; border:1px solid #DCE2D8; border-radius:12px; padding:1.2rem 1.3rem; }
.pl-empty .hd { font-family:'Fraunces', serif; font-size:1.3rem; font-weight:600; color:#203D32; margin-bottom:.6rem; }
.pl-empty .st { display:flex; gap:.8rem; align-items:flex-start; padding:.55rem 0; border-top:1px solid #EEF1EA; font-size:.92rem; color:#26332D; }
.pl-empty .st span { color:#5E6B63; font-size:.86rem; }
.pl-empty .no { flex:none; width:1.9rem; height:1.9rem; border-radius:50%; background:#EAF0E6; color:#203D32 !important; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:.9rem !important; }
@media (max-width: 760px) { .pl-hero h1 { font-size:2.8rem !important; } .pl-hero { min-height:0 !important; } .pl-banner .pl-title { font-size:1.7rem; } .pl-banner .ct { padding:1.3rem; } .pl-top .t { display:none; } }
</style>
"""


MOBILE_V2_CSS = """
<style>
/* Dasar rasa native di HP: tanpa kilatan abu-abu saat ketuk, tanpa tunda ketuk ganda, tanpa pembesaran font otomatis */
html { -webkit-tap-highlight-color: transparent; -webkit-text-size-adjust: 100%; }
button, a, [role="button"], summary, label { touch-action: manipulation; }
[data-testid="stMain"] { overscroll-behavior-y: contain; }

/* Angka tidak bergeser lebar saat berubah */
.pl-stat .v, .pl-result .main, .pl-finding .no, table.pl-table td, table.pl-table th { font-variant-numeric: tabular-nums; }

/* Umpan balik saat ditekan: segera, kecil, ease-out */
[data-testid^="stBaseButton"], [data-testid="stPageLink"] a, div[data-testid="stButtonGroup"] button, .pl-navon {
  transition: transform 160ms cubic-bezier(0.23, 1, 0.32, 1), background-color 150ms ease-out, border-color 150ms ease-out;
}
[data-testid^="stBaseButton"]:active, [data-testid="stPageLink"] a:active, div[data-testid="stButtonGroup"] button:active { transform: scale(0.97); }

/* Layar sentuh: kolom isian minimal 16px (mencegah halaman membesar sendiri di iPhone), toolbar Plotly disembunyikan */
@media (pointer: coarse) {
  input, textarea, select { font-size: 16px !important; }
  .modebar-container { display: none !important; }
}

/* Gerak dikurangi: tanpa transisi gerak, tampilan tetap utuh */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { transition-duration: .01ms !important; animation-duration: .01ms !important; scroll-behavior: auto !important; }
  [data-testid^="stBaseButton"]:active, [data-testid="stPageLink"] a:active, div[data-testid="stButtonGroup"] button:active { transform: none; }
}

/* Komponen penyuntik meta tidak boleh memakan ruang */
[data-testid="stElementContainer"]:has(> iframe[height="0"]), [data-testid="stElementContainer"]:has(iframe[title*="components.v1.html"][height="0"]) {
  position: absolute !important; height: 0 !important; margin: 0 !important; overflow: hidden !important; }

@media (max-width: 900px) {
  /* Navigasi atas: logo satu baris, tiga menu sejajar satu baris */
  [data-testid="stMain"] .st-key-topnav [data-testid="stHorizontalBlock"] { flex-direction: row !important; flex-wrap: wrap !important; gap: .35rem !important; }
  [data-testid="stMain"] .st-key-topnav [data-testid="stColumn"] { flex: 1 1 0 !important; min-width: 0 !important; width: auto !important; }
  [data-testid="stMain"] .st-key-topnav [data-testid="stColumn"]:first-child { flex: 1 1 100% !important; }
  .st-key-topnav [data-testid="stPageLink"] a, .pl-navon { padding: .55rem .3rem !important; font-size: .82rem !important; justify-content: center; text-align: center; min-height: 44px; }
  .st-key-topnav [data-testid="stPageLink"] p { font-size: .82rem !important; white-space: normal; line-height: 1.15; text-align: center; }
  .st-key-topnav [data-testid="stIconMaterial"], .pl-navon .ic { display: none !important; }
  .pl-top .n { font-size: 1.4rem; } .pl-top svg { width: 32px; height: 32px; }
  .pl-topline { margin: .3rem 0 .8rem 0; }

  /* Kolom dua dan tiga menumpuk di tablet; baris empat kolom (navigasi) tetap */
  [data-testid="stMain"] [data-testid="stHorizontalBlock"]:not(:has(> [data-testid="stColumn"]:nth-child(4))) { flex-wrap: wrap !important; row-gap: .8rem !important; }
  [data-testid="stMain"] [data-testid="stHorizontalBlock"]:not(:has(> [data-testid="stColumn"]:nth-child(4))) > [data-testid="stColumn"] { flex: 1 1 100% !important; min-width: 100% !important; width: auto !important; }
}

@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"], .block-container {
    padding-top: .5rem !important; padding-bottom: calc(2.2rem + env(safe-area-inset-bottom, 0px)) !important;
    padding-left: max(.9rem, env(safe-area-inset-left, 0px)) !important; padding-right: max(.9rem, env(safe-area-inset-right, 0px)) !important; }
  html, body, [data-testid="stAppViewContainer"] { font-size: 16px; }

  /* Baris empat kolom (kartu kelas, KPI) jadi 2 x 2, bukan empat tumpukan panjang */
  [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(4):last-child) { flex-direction: row !important; flex-wrap: wrap !important; gap: .7rem !important; }
  [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(4):last-child) > [data-testid="stColumn"] { flex: 1 1 calc(50% - .5rem) !important; min-width: calc(50% - .5rem) !important; width: auto !important; }
  [data-testid="stMain"] .st-key-topnav [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(4):last-child) { flex-wrap: wrap !important; gap: .35rem !important; }
  [data-testid="stMain"] .st-key-topnav [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(4):last-child) > [data-testid="stColumn"] { flex: 1 1 0 !important; min-width: 0 !important; }
  [data-testid="stMain"] .st-key-topnav [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(4):last-child) > [data-testid="stColumn"]:first-child { flex: 1 1 100% !important; }
  .pl-cls img { height: 120px; }
  /* foto unggahan potret jangan menguasai layar */
  [data-testid="stImage"] img { max-height: 55dvh; width: auto !important; max-width: 100%; object-fit: contain; }
  .pl-stat .v { font-size: 1.7rem; }
  .pl-sec-t { font-size: 1.4rem; } .pl-h2 { font-size: 1.08rem; margin-top: 1.4rem; }
  .pl-banner .pl-title { font-size: 1.6rem; }
  .pl-result .main { font-size: 1.7rem; }
  div[data-testid="stButtonGroup"] button { padding: .5rem .9rem !important; min-height: 40px; }
  /* Galeri enam atau delapan foto: tiga per baris */
  [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(5)) { flex-direction: row !important; flex-wrap: wrap !important; gap: .5rem !important; }
  [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(5)) > [data-testid="stColumn"] { flex: 1 1 calc(33.333% - .4rem) !important; min-width: calc(33.333% - .4rem) !important; width: auto !important; }
}
</style>
"""


def _inject_meta():
    """Meta untuk HP: layar penuh sampai tepi (area takik), warna bilah status senada halaman, keyboard mengubah ukuran area."""
    import streamlit.components.v1 as components
    components.html(f"""<script>
    try {{
      const d = window.parent.document;
      const set = (n, c) => {{ let e = d.querySelector('meta[name="' + n + '"]'); if (!e) {{ e = d.createElement('meta'); e.name = n; d.head.appendChild(e); }} e.content = c; }};
      const vp = d.querySelector('meta[name="viewport"]');
      if (vp) {{ if (!/viewport-fit/.test(vp.content)) vp.content += ', viewport-fit=cover'; if (!/interactive-widget/.test(vp.content)) vp.content += ', interactive-widget=resizes-content'; }}
      set('theme-color', '{IVORY}'); set('mobile-web-app-capable', 'yes'); set('apple-mobile-web-app-capable', 'yes');
      set('apple-mobile-web-app-status-bar-style', 'default'); set('apple-mobile-web-app-title', 'PadiLens');
    }} catch (e) {{}}
    </script>""", height=0)
