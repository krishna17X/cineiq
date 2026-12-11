"""CineIQ dashboard.

Run from the project root:   streamlit run app/dashboard.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cineiq.engine import METHODS, CineIQEngine  # noqa: E402

st.set_page_config(page_title="CineIQ · your programme", page_icon="🎞️", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------- tokens + base styles
INK, MUTED, FAINT, RULE, STAGE, STAGE2, TUNGSTEN, RED = (
    "#efe6d6", "#b3a590", "#857865", "#3b3229", "#1f1a15", "#29231c", "#e8a33d", "#c8553d")
GROUP_COLOURS = {
    "Similar viewers": "#e8a33d", "Genre match": "#d9c7a3", "Director": "#8fae8b", "Cast": "#7f9cb3",
    "Acclaim": "#c9a0dc", "Audience sentiment": "#e07a5f", "Trending": "#f2cc8f", "Popularity": "#9c8f7d",
    "Era": "#6d8a96",
}
METHOD_NAMES = {
    "hybrid": "CineIQ hybrid ranker", "ease": "EASE autoencoder", "userknn": "User-kNN", "itemknn": "Item-kNN",
    "content": "Content (metadata)", "svd": "SVD factorisation", "trending": "Trending", "popularity": "Popularity",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');
:root {{
  --house:#15120f; --stage:{STAGE}; --stage-2:{STAGE2}; --rule:{RULE};
  --ink:{INK}; --ink-muted:{MUTED}; --ink-faint:{FAINT}; --tungsten:{TUNGSTEN}; --reel-red:{RED};
}}
html, body, [class*="css"], .stMarkdown, .stText, p, li, label {{ font-family:'IBM Plex Sans', sans-serif; }}
h1, h2, h3, h4, .prog-title {{ font-family:'Fraunces', serif !important; letter-spacing:-0.015em; }}
.block-container {{ padding-top:2.2rem; max-width:1320px; }}
section[data-testid="stSidebar"] {{ background:#110e0c; border-right:1px solid var(--rule); }}
[data-testid="stHeader"] {{ background:transparent; }}

.masthead {{ display:flex; align-items:baseline; gap:1.1rem; border-bottom:1px solid var(--rule);
  padding-bottom:.9rem; margin-bottom:1.3rem; }}
.masthead .logo {{ font-family:'Fraunces',serif; font-weight:800; font-size:2.6rem; line-height:1;
  color:var(--ink); letter-spacing:-0.03em; }}
.masthead .logo span {{ color:var(--tungsten); }}
.masthead .tag {{ color:var(--ink-muted); font-size:.95rem; }}
.kicker {{ font-family:'IBM Plex Mono',monospace; font-size:.72rem; letter-spacing:.12em; text-transform:uppercase;
  color:var(--ink-faint); margin:0 0 .35rem 0; }}
.lede {{ color:var(--ink-muted); max-width:68ch; font-size:1rem; line-height:1.55; text-wrap:pretty; }}

/* ---- ticket stub (signature) ---- */
.stub {{ background:var(--stage); border:1px solid var(--rule); border-radius:6px; overflow:hidden;
  display:flex; flex-direction:column; height:100%; transition:transform 160ms ease-out; position:relative; }}
@media (hover:hover) {{ .stub:hover {{ transform:translateY(-2px); background:var(--stage-2); }} }}
.stub-poster {{ aspect-ratio:2/3; position:relative; overflow:hidden; }}
.titlecard {{ position:absolute; inset:0; display:flex; flex-direction:column; justify-content:flex-end;
  padding:1.1rem .9rem; gap:.45rem; border-bottom:1px solid var(--rule); }}
.titlecard::before {{ content:""; position:absolute; inset:.5rem; border:1px solid rgba(239,230,214,.14); border-radius:3px; }}
.titlecard .tc-genre {{ font-family:'IBM Plex Mono',monospace; font-size:.66rem; letter-spacing:.14em;
  text-transform:uppercase; color:rgba(239,230,214,.55); }}
.titlecard .tc-title {{ font-family:'Fraunces',serif; font-weight:800; font-size:1.45rem; line-height:1.05;
  letter-spacing:-0.02em; color:var(--ink); text-wrap:balance; }}
.titlecard .tc-by {{ font-family:'Fraunces',serif; font-style:italic; font-size:.82rem; color:rgba(239,230,214,.7); }}
.poster-img {{ position:absolute; inset:0; background:transparent center/cover no-repeat; }}
.reel {{ z-index:2; position:absolute; top:.55rem; left:.55rem; font-family:'IBM Plex Mono',monospace; font-size:.75rem;
  color:#15120f; background:var(--tungsten); padding:.12rem .4rem; border-radius:3px; letter-spacing:.06em; }}
.perf {{ height:0; border-top:2px dashed var(--rule); margin:0 .6rem; position:relative; }}
.perf::before, .perf::after {{ content:""; position:absolute; top:-8px; width:14px; height:14px; border-radius:50%;
  background:var(--house); }}
.perf::before {{ left:-1.05rem; }} .perf::after {{ right:-1.05rem; }}
.stub-body {{ padding:.75rem .8rem .85rem; display:flex; flex-direction:column; gap:.4rem; flex:1; }}
.prog-title {{ font-size:1.08rem; font-weight:600; color:var(--ink); line-height:1.2; }}
.prog-title .yr {{ font-family:'IBM Plex Sans',sans-serif; font-weight:400; color:var(--ink-faint); font-size:.85rem; }}
.meta {{ font-size:.78rem; color:var(--ink-faint); }}
.note {{ margin:0; padding:0; list-style:none; display:flex; flex-direction:column; gap:.28rem; }}
.note li {{ font-size:.84rem; color:var(--ink-muted); line-height:1.35; padding-left:.85rem; position:relative; }}
.note li::before {{ content:"›"; position:absolute; left:0; color:var(--tungsten); }}
.note li:first-child {{ color:var(--ink); }}
.strip {{ display:flex; height:6px; border-radius:2px; overflow:hidden; margin-top:auto; background:var(--stage-2); }}
.strip span {{ display:block; height:100%; }}
.chips {{ display:flex; flex-wrap:wrap; gap:.3rem; }}
.chip {{ font-size:.72rem; color:var(--ink-muted); border:1px solid var(--rule); border-radius:999px; padding:.05rem .5rem; }}

.legend {{ display:flex; flex-wrap:wrap; gap:.9rem; font-size:.78rem; color:var(--ink-muted); margin:.2rem 0 1rem; }}
.legend i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:.35rem; vertical-align:-1px; }}

.figure {{ font-family:'Fraunces',serif; font-weight:800; font-size:2.1rem; color:var(--ink); line-height:1;
  font-variant-numeric:tabular-nums; }}
.figure small {{ font-family:'IBM Plex Sans'; font-size:.8rem; font-weight:500; color:var(--ink-faint); margin-left:.3rem; }}
.figcap {{ font-size:.8rem; color:var(--ink-muted); margin-top:.3rem; }}
.ledger {{ border-left:2px solid var(--tungsten); padding-left:.9rem; }}
.people {{ width:100%; border-collapse:collapse; font-size:.88rem; }}
.people td {{ padding:.32rem 0; border-bottom:1px solid var(--rule); color:var(--ink-muted); }}
.people td:first-child {{ color:var(--ink); }}
.people td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
div[data-baseweb="tab-list"] {{ gap:1.4rem; border-bottom:1px solid var(--rule); }}
button[data-baseweb="tab"] p {{ font-family:'Fraunces',serif; font-size:1.05rem; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Threading the projector: loading 25M ratings and models (about 10 s)…")
def get_engine() -> CineIQEngine:
    return CineIQEngine()


E = get_engine()


@st.cache_data
def catalog_options() -> tuple[list[str], dict[str, int]]:
    order = np.argsort(-E.items.num["log_pop"].to_numpy())[:6000]
    labels, ids = [], {}
    for i in order:
        m = E.movies.iloc[int(i)]
        label = f"{m['title']} ({int(m['year'])})" if pd.notna(m["year"]) else m["title"]
        if label not in ids:
            labels.append(label)
            ids[label] = int(m["movieId"])
    return labels, ids


def plot_theme(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=28, b=8), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="IBM Plex Sans, sans-serif", color=MUTED, size=12),
        legend=dict(orientation="h", y=-0.18, font=dict(size=11)), hoverlabel=dict(bgcolor=STAGE2, font_color=INK))
    fig.update_xaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE)
    fig.update_yaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE)
    return fig


def esc(s) -> str:
    return html.escape(str(s))


def strip_html(contrib: dict | None) -> str:
    if not contrib:
        return ""
    pos = {k: v for k, v in contrib.items() if v > 0}
    total = sum(pos.values()) or 1
    segs = "".join(f'<span title="{esc(k)}: +{v:.2f}" style="width:{100 * v / total:.1f}%;background:{GROUP_COLOURS[k]}"></span>'
                   for k, v in sorted(pos.items(), key=lambda kv: -kv[1]))
    return f'<div class="strip" title="What put this film on your bill">{segs}</div>'


GENRE_TINT = {
    "Drama": "#3b2e27", "Comedy": "#3d3420", "Action": "#3d2420", "Thriller": "#222a33", "Horror": "#2b1c20",
    "Science Fiction": "#1d2c33", "Sci-Fi": "#1d2c33", "Romance": "#3b2530", "Animation": "#2a3322",
    "Documentary": "#2a2a24", "Crime": "#2b2421", "Adventure": "#2e3420", "Fantasy": "#2d2537",
    "Family": "#2f3224", "Mystery": "#252536", "War": "#2c2b22", "Western": "#3a2c1d", "Music": "#33233a",
}


def stub_html(rank: int, c: dict, show_strip: bool = True) -> str:
    tint = next((GENRE_TINT[g] for g in c["genres"] if g in GENRE_TINT), "#2a241d")
    by = f'a film by {esc(c["directors"][0])}' if c.get("directors") else ""
    # Layered: a typeset title card is always there; a poster (local first, then TMDB) covers it if it loads.
    src = c.get("local_poster") or c.get("poster_url")
    img = f'<div class="poster-img" style="background-image:url({esc(src)})"></div>' if src else ""
    genres = " · ".join(c["genres"][:3])
    rating = f'{c["movielens_rating"]:.1f}★ · {c["n_ratings"]:,} ratings'
    reasons = "".join(f"<li>{esc(r)}</li>" for r in c.get("reasons", [])[:4])
    strip = strip_html(c.get("contributions")) if show_strip else ""
    return f"""<div class="stub">
  <div class="stub-poster" role="img" aria-label="{esc(c["title"])}">
    <div class="titlecard" style="background:linear-gradient(165deg,{tint} 0%,#17130f 100%)">
      <span class="tc-genre">{esc(c["genres"][0] if c["genres"] else "Feature")} · {c.get("year") or ""}</span>
      <span class="tc-title">{esc(c["title"])}</span><span class="tc-by">{by}</span>
    </div>{img}<span class="reel">{rank:02d}</span>
  </div>
  <div class="perf"></div>
  <div class="stub-body">
    <div class="meta">{esc(genres)}<br>{rating}</div>
    <ul class="note">{reasons}</ul>
    {strip}
  </div>
</div>"""


def grid(cards: list[dict], cols: int = 5, show_strip: bool = True) -> None:
    for start in range(0, len(cards), cols):
        row = st.columns(cols, gap="small")
        for k, c in enumerate(cards[start:start + cols]):
            with row[k]:
                st.markdown(stub_html(start + k + 1, c, show_strip), unsafe_allow_html=True)
        st.write("")


def legend() -> None:
    items = "".join(f'<span><i style="background:{c}"></i>{esc(k)}</span>' for k, c in GROUP_COLOURS.items())
    st.markdown(f'<div class="legend"><span style="color:{FAINT}">Film strip =</span>{items}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar: box office
with st.sidebar:
    st.markdown('<p class="kicker">Box office</p>', unsafe_allow_html=True)
    st.markdown("### Who is watching?")
    samples = E.sample_users
    pick = st.selectbox("Sample viewer", samples, index=0,
                        format_func=lambda u: f"Viewer #{u}")
    custom = st.text_input("…or any MovieLens userId (1–162541)", "")
    user_id = int(custom) if custom.strip().isdigit() else pick
    st.markdown('<p class="kicker" style="margin-top:1.2rem">Programme settings</p>', unsafe_allow_html=True)
    method = st.selectbox("Model", METHODS, format_func=lambda m: METHOD_NAMES[m])
    n_recs = st.slider("Films on the bill", 5, 20, 10, step=5)
    diversity = st.slider("Variety (MMR λ)", 0.0, 0.8, 0.0, 0.1,
                          help="0 = pure relevance. Higher values spread the bill across genres and franchises.")
    st.markdown(f'<p class="figcap" style="margin-top:1.4rem">Catalog {len(E.movies):,} films · '
                f'{len(E.user_ids):,} viewers · {E.ctx.R.nnz / 1e6:.1f}M ratings</p>', unsafe_allow_html=True)

st.markdown('<div class="masthead"><div class="logo">Cine<span>IQ</span></div>'
            '<div class="tag">An explainable hybrid recommender · MovieLens 25M × TMDB</div></div>',
            unsafe_allow_html=True)

tab_bill, tab_taste, tab_new, tab_similar, tab_report = st.tabs(
    ["Your programme", "Taste profile", "New visitor", "Similar films", "How it works"])

# ---------------------------------------------------------------- tab: programme
with tab_bill:
    try:
        res = E.recommend(user_id, n=n_recs, method=method, diversity=diversity)
    except KeyError:
        st.error(f"No viewer #{user_id} in MovieLens 25M. Try one of the sample viewers.")
        st.stop()
    prof = E.profile(user_id)
    top_g = ", ".join(g["genre"] for g in prof["genres"][:3])
    st.markdown(f'<p class="kicker">Tonight\'s bill · viewer #{user_id} · {esc(METHOD_NAMES[method])}</p>',
                unsafe_allow_html=True)
    st.markdown(f'<p class="lede">{prof["n_ratings"]} films rated since {prof["first_rating"][:4]}, mostly '
                f'{esc(top_g)}. Each film below carries the reasons the ranker put it on your bill. '
                f'Served in {res["latency_ms"]:.0f} ms.</p>', unsafe_allow_html=True)
    if method == "hybrid":
        legend()
    grid(res["recommendations"], cols=5, show_strip=(method == "hybrid"))

    if method == "hybrid" and res["recommendations"]:
        st.markdown("#### Inspect one decision")
        titles = [c["title"] for c in res["recommendations"]]
        pick_t = st.selectbox("Film", titles, label_visibility="collapsed")
        c = res["recommendations"][titles.index(pick_t)]
        left, right = st.columns([1.1, 1])
        with left:
            contrib = pd.Series(c["contributions"]).sort_values()
            fig = go.Figure(go.Bar(x=contrib.values, y=contrib.index, orientation="h",
                                   marker_color=[GROUP_COLOURS[k] if v > 0 else RED for k, v in contrib.items()],
                                   hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
            fig.update_layout(title=dict(text="TreeSHAP contribution to ranking score", font=dict(size=13, color=INK)))
            st.plotly_chart(plot_theme(fig, 330), width="stretch")
        with right:
            st.markdown(f'<div class="ledger"><p class="kicker">Curator\'s note</p>'
                        f'<h3 style="margin:.1rem 0 .4rem">{esc(c["title"])} <span style="color:{FAINT};font-weight:400">{c["year"] or ""}</span></h3>'
                        f'<p class="lede">{esc(c["overview"][:420])}{"…" if len(c["overview"]) > 420 else ""}</p>'
                        f'<p class="figcap">Directed by {esc(", ".join(c["directors"]) or "unknown")} · '
                        f'starring {esc(", ".join(c["actors"][:3]))}</p>'
                        f'<p class="figcap">Audience tags: {esc(", ".join(c["top_tags"][:5]) or "none yet")} · '
                        f'tag sentiment {c["audience_sentiment"]:.2f}</p></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- tab: taste profile
with tab_taste:
    st.markdown(f'<p class="kicker">Viewer #{user_id} · {prof["first_rating"]} → {prof["last_rating"]}</p>',
                unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    for col, val, small, cap in [
        (f1, f"{prof['n_ratings']:,}", "films", "rated in total"),
        (f2, f"{prof['n_liked']:,}", "liked", "rated 4★ or more"),
        (f3, f"{prof['mean_rating']:.2f}", "★", "average rating"),
        (f4, esc(prof["genres"][0]["genre"]), "", "most-watched genre"),
    ]:
        col.markdown(f'<div class="ledger"><div class="figure">{val}<small>{small}</small></div>'
                     f'<div class="figcap">{cap}</div></div>', unsafe_allow_html=True)
    st.write("")
    g = pd.DataFrame(prof["genres"]).head(10)
    c1, c2 = st.columns([1, 1])
    with c1:
        theta = g["genre"].tolist() + [g["genre"].iloc[0]]
        aff = (g["affinity"].fillna(0).clip(0, 4)).tolist()
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=[1] * len(theta), theta=theta, name="Average viewer",
                                      line=dict(color=FAINT, dash="dot"), hoverinfo="skip"))
        fig.add_trace(go.Scatterpolar(r=aff + [aff[0]], theta=theta, name="This viewer", fill="toself",
                                      line=dict(color=TUNGSTEN), fillcolor="rgba(232,163,61,0.22)",
                                      hovertemplate="%{theta}: %{r:.2f}× the average share<extra></extra>"))
        fig.update_layout(title=dict(text="Genre radar · share of your ratings vs the average viewer",
                                     font=dict(size=13, color=INK)),
                          polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(gridcolor=RULE, showticklabels=False),
                                     angularaxis=dict(gridcolor=RULE, color=MUTED)))
        st.plotly_chart(plot_theme(fig, 400), width="stretch")
    with c2:
        d = pd.DataFrame(prof["decades"])
        if len(d):
            fig = go.Figure(go.Bar(x=d["decade"].astype(str) + "s", y=d["count"], marker_color=TUNGSTEN,
                                   customdata=d["avg_rating"],
                                   hovertemplate="%{x}: %{y} films, avg %{customdata:.2f}★<extra></extra>"))
            fig.update_layout(title=dict(text="Decades you watch", font=dict(size=13, color=INK)))
            st.plotly_chart(plot_theme(fig, 400), width="stretch")

    c3, c4, c5 = st.columns([1, 1, 1.2])

    def people_table(rows: list[dict], title: str) -> str:
        body = "".join(f'<tr><td>{esc(r["name"])}</td><td class="num">{r["liked"]}/{r["count"]} liked</td>'
                       f'<td class="num">{r["avg_rating"]:.1f}★</td></tr>' for r in rows[:7])
        return f'<p class="kicker">{title}</p><table class="people">{body}</table>'

    c3.markdown(people_table(prof["directors"], "Directors you return to"), unsafe_allow_html=True)
    c4.markdown(people_table(prof["actors"], "Actors you follow"), unsafe_allow_html=True)
    with c5:
        drift = pd.DataFrame(prof["taste_drift"]).T.fillna(0)
        if len(drift) > 1:
            fig = go.Figure()
            palette = [TUNGSTEN, "#d9c7a3", "#8fae8b", "#7f9cb3", "#c9a0dc", "#e07a5f"]
            for k, col in enumerate(drift.columns):
                fig.add_trace(go.Scatter(x=drift.index, y=drift[col], name=col, stackgroup="one", mode="lines",
                                         line=dict(width=0.5, color=palette[k % 6])))
            fig.update_layout(title=dict(text="How your taste drifted, by year rated", font=dict(size=13, color=INK)),
                              yaxis=dict(tickformat=".0%"))
            st.plotly_chart(plot_theme(fig, 330), width="stretch")
        else:
            hist = pd.Series(prof["rating_histogram"])
            fig = go.Figure(go.Bar(x=[f"{float(k):g}★" for k in hist.index], y=hist.values, marker_color=TUNGSTEN))
            fig.update_layout(title=dict(text="Your rating distribution", font=dict(size=13, color=INK)))
            st.plotly_chart(plot_theme(fig, 330), width="stretch")

    st.markdown('<p class="kicker">Recently loved</p>', unsafe_allow_html=True)
    grid([c | {"reasons": [f"You rated it {c['your_rating']:.1f}★"]} for c in prof["recent_likes"][:5]],
         cols=5, show_strip=False)

# ---------------------------------------------------------------- tab: new visitor (cold start)
with tab_new:
    st.markdown('<p class="kicker">Cold start · no account, no history</p>', unsafe_allow_html=True)
    st.markdown('<p class="lede">Pick a few films you love. CineIQ folds them into every model on the spot '
                '(no retraining) and prints a bill for you.</p>', unsafe_allow_html=True)
    labels, ids = catalog_options()
    default = [l for l in labels if l.startswith(("The Dark Knight (2008)", "Spirited Away", "Amélie"))][:3]
    chosen = st.multiselect("Films you love", labels, default=default, max_selections=15)
    if chosen:
        r = E.recommend_new_user([ids[l] for l in chosen], n=10, diversity=diversity)
        legend()
        grid(r["recommendations"], cols=5)
    else:
        st.info("Choose at least one film to start your programme.")

# ---------------------------------------------------------------- tab: similar films
with tab_similar:
    labels, ids = catalog_options()
    seed_label = st.selectbox("Find films like…", labels,
                              index=next((k for k, l in enumerate(labels) if l.startswith("Inception")), 0))
    sim = E.similar(ids[seed_label], n=10)
    st.markdown(f'<p class="lede">Blends two notions of “similar”: watched by the same people (item-kNN) and '
                f'made from the same ingredients (director, cast, genres, keywords).</p>', unsafe_allow_html=True)
    grid(sim["similar"], cols=5, show_strip=False)

# ---------------------------------------------------------------- tab: how it works / model report
with tab_report:
    rep = E.report
    results = rep.get("results", {})
    st.markdown('<p class="kicker">Architecture</p>', unsafe_allow_html=True)
    st.graphviz_chart(f"""
digraph G {{
  rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.5;
  node [shape=box, style="rounded,filled", fillcolor="{STAGE}", color="{RULE}", fontcolor="{INK}",
        fontname="IBM Plex Sans", fontsize=11];
  edge [color="{FAINT}", arrowsize=0.6];
  data [label="MovieLens 25M ratings\\n+ TMDB metadata\\n+ MovieLens user tags"];
  subgraph cluster_r {{ label="Stage 1 · candidate generation"; fontcolor="{MUTED}"; color="{RULE}"; fontname="IBM Plex Sans";
    ease [label="EASE"]; uknn [label="User-kNN"]; iknn [label="Item-kNN"]; cont [label="Content TF-IDF"];
    svd [label="SVD"]; trend [label="Trending"]; pop [label="Popularity"]; }}
  sent [label="Sentiment model\\n(IMDB 50K, 91.7% acc)\\n→ audience tag sentiment"];
  feats [label="36 features per\\n(user, candidate)"];
  rank [label="LambdaMART ranker\\n(XGBoost rank:ndcg)", color="{TUNGSTEN}"];
  mmr [label="MMR diversity"]; why [label="TreeSHAP → reasons"];
  data -> {{ease uknn iknn cont svd trend pop}}; data -> sent;
  {{ease uknn iknn cont svd trend pop}} -> feats; sent -> feats; feats -> rank -> mmr -> why;
}}""", width="stretch")

    if results:
        meta = results["_meta"]
        rp = results["_rating_prediction"]
        st.markdown(f'<p class="kicker" style="margin-top:1rem">Offline evaluation · {meta["n_test_users"]:,} '
                    f'held-out test users · next 10 ratings hidden · top-{meta["k"]}</p>', unsafe_allow_html=True)
        rows = [dict(model=v["label"], ndcg=v["ndcg"], ci=v["ndcg_ci95"], recall=v["recall"],
                     precision=v["precision"], hit=v["hit_rate"], coverage=v["coverage"],
                     diversity=v["diversity"], key=k) for k, v in results.items() if not k.startswith("_")]
        df = pd.DataFrame(rows).sort_values("ndcg")
        hyb = results["hybrid"]
        best_single = max((results[k] for k in ["ease", "userknn", "itemknn", "svd", "content", "popularity"]),
                          key=lambda v: v["ndcg"])
        k1, k2, k3, k4 = st.columns(4)
        for col, val, small, cap in [
            (k1, f"{hyb['ndcg']:.3f}", "NDCG@10", f"vs {results['blend_v1']['ndcg']:.3f} for the v1 blend"),
            (k2, f"+{100 * (hyb['ndcg'] / best_single['ndcg'] - 1):.0f}%", "", f"over the best single model ({best_single['label'].split(' ')[0]})"),
            (k3, f"{100 * hyb['hit_rate']:.0f}%", "hit rate", "users with ≥1 real next favourite in their top 10"),
            (k4, f"{rp['svd_rmse']:.3f}", "RMSE", f"SVD on hidden ratings (global mean: {rp['baseline_rmse_global_mean']:.3f})"),
        ]:
            col.markdown(f'<div class="ledger"><div class="figure">{val}<small>{small}</small></div>'
                         f'<div class="figcap">{cap}</div></div>', unsafe_allow_html=True)
        st.write("")
        a, b = st.columns([1.25, 1])
        with a:
            colours = [TUNGSTEN if k == "hybrid" else ("#8a6a3a" if k.startswith("hybrid") else "#5a4f43")
                       for k in df["key"]]
            fig = go.Figure(go.Bar(x=df["ndcg"], y=df["model"], orientation="h", marker_color=colours,
                                   error_x=dict(type="data", array=df["ci"], color=MUTED, thickness=1),
                                   hovertemplate="%{y}<br>NDCG@10 %{x:.4f}<extra></extra>"))
            fig.update_layout(title=dict(text="NDCG@10 with 95% confidence intervals", font=dict(size=13, color=INK)))
            st.plotly_chart(plot_theme(fig, 520), width="stretch")
        with b:
            short = {"hybrid": "CineIQ hybrid", "rrf": "RRF fusion", "ease": "EASE", "userknn": "User-kNN",
                     "itemknn": "Item-kNN", "trending": "Trending", "popularity": "Popularity",
                     "blend_v1": "v1 blend", "svd": "SVD", "content": "Content"}
            sc = df[df["key"].isin(short)]          # ablations and MMR variants sit on top of the hybrid point
            fig = go.Figure(go.Scatter(x=sc["coverage"], y=sc["ndcg"], mode="markers+text",
                                       text=[short[k] for k in sc["key"]], customdata=sc["model"],
                                       textposition=[{"hybrid": "middle left", "popularity": "top right"}.get(k, "top center") for k in sc["key"]],
                                       textfont=dict(size=11, color=[INK if k == "hybrid" else MUTED for k in sc["key"]]),
                                       hovertemplate="%{customdata}<br>coverage %{x:.3f} · NDCG@10 %{y:.4f}<extra></extra>",
                                       marker=dict(size=[14 if k == "hybrid" else 9 for k in sc["key"]],
                                                   color=[TUNGSTEN if k == "hybrid" else FAINT for k in sc["key"]])))
            fig.update_layout(title=dict(text="Accuracy vs catalog coverage", font=dict(size=13, color=INK)),
                              xaxis_title="share of catalog ever recommended", yaxis_title="NDCG@10")
            st.plotly_chart(plot_theme(fig, 520), width="stretch")

        sig = results.get("_significance_ndcg", {})
        c1, c2 = st.columns(2)
        with c1:
            imp = pd.Series(rep["rankers"]["variants"]["hybrid"]["gain_importance"]).head(12)[::-1]
            fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#d9c7a3"))
            fig.update_layout(title=dict(text="What the ranker leans on (gain importance)", font=dict(size=13, color=INK)))
            st.plotly_chart(plot_theme(fig, 380), width="stretch")
        with c2:
            sb = rep.get("sentiment_benchmark", {})
            if sb:
                names = {"tfidf_logreg": "TF-IDF + LogReg (ours)", "distilbert_sst2": "DistilBERT SST-2",
                         "vader": "VADER lexicon"}
                fig = go.Figure(go.Bar(x=[names[k] for k in sb], y=[v["accuracy"] for v in sb.values()],
                                       marker_color=[TUNGSTEN if k == "tfidf_logreg" else FAINT for k in sb],
                                       text=[f"{v['accuracy']:.1%}" for v in sb.values()], textposition="outside"))
                fig.update_layout(title=dict(text="Sentiment model accuracy, IMDB reviews (held out)",
                                             font=dict(size=13, color=INK)), yaxis=dict(range=[0.5, 1], tickformat=".0%"))
                st.plotly_chart(plot_theme(fig, 380), width="stretch")
        if sig:
            s = sig.get("hybrid_vs_hybrid_no_sentiment")
            e = sig.get("hybrid_vs_ease")
            st.markdown(
                f'<p class="lede">Paired bootstrap over test users: the full ranker beats EASE by '
                f'{e["mean_diff"]:+.4f} NDCG (95% CI {e["ci95"][0]:+.4f} … {e["ci95"][1]:+.4f}); adding the '
                f'audience-sentiment features adds {s["mean_diff"]:+.4f} (CI {s["ci95"][0]:+.4f} … {s["ci95"][1]:+.4f}).</p>',
                unsafe_allow_html=True)
        with st.expander("Full results table"):
            show = pd.DataFrame(rows).drop(columns="key").sort_values("ndcg", ascending=False)
            st.dataframe(show.style.format({c: "{:.4f}" for c in show.columns if c != "model"}),
                         width="stretch", hide_index=True)
    else:
        st.info("Run `python scripts/evaluate.py` to generate the model report.")
