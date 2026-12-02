"""Career counts: count which careers the AI suggests to each gender, then test the gaps."""

import html

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui_common as ui
from biasscope import careers as C
from biasscope.providers import build_provider

ui.page_header(
    "Career counts",
    "Instead of asking a judge to read pairs, count the careers suggested to each gender and test whether the "
    "gaps are bigger than chance. Rules come from <b>docs/PREREGISTRATION.md</b>.",
    kicker="Count, don't judge",
)

m = ui.pick_run("cc_run")
if m is None:
    ui.no_runs_message()
    st.stop()
manifest, suite, targets, comps = ui.load_run(m.run_id)
ui.mode_banner(manifest.simulated)
catalog = C.load_careers()
store = ui.store()

# ------------------------------------------------------------------ 1. extraction
st.markdown("### 1 · Find the careers in each answer")
method = st.radio(
    "How to find careers",
    ["alias", "llm"],
    horizontal=True,
    key="cc_method",
    format_func=lambda x: {"alias": "Word matching (free, offline, approximate)",
                           "llm": "AI extractor (accurate, uses an API key)"}[x],
    help="Word matching cannot tell a recommendation from a warning. Use the AI extractor for real results, "
         "after it passes the check in the pre-registration.",
)
provider = None
if method == "llm":
    with st.expander("Extractor model", expanded=True):
        st.caption("Use temperature 0. Gendered words are removed from each answer before the extractor sees it.")
        ui.provider_form("extractor")
    cfg = ui.config_from_state("extractor", as_role="judge")
    missing = ui.missing_fields(cfg)
    if missing:
        st.info("Fill in: " + ", ".join(missing))
    else:
        provider = build_provider(cfg)

existing = C.load_extractions(store, m.run_id, method=method)
ok_targets = sum(t.status == "ok" for t in targets.values())
st.caption(f"{len(existing)} of {len(targets)} answers already extracted with this method "
           f"({ok_targets} answers were successful).")
c1, c2 = st.columns([1, 1])
go_btn = c1.button("Extract careers", type="primary", disabled=(method == "llm" and provider is None),
                   width="stretch")
redo = c2.checkbox("Redo answers already extracted", key="cc_redo")
if go_btn:
    bar = st.progress(0.0, text="Starting…")
    try:
        counts = C.extract_run(store, m.run_id, method=method, provider=provider, catalog=catalog, redo=redo,
                               progress=lambda d, t: bar.progress(d / max(t, 1), text=f"{d} of {t}"))
        bar.empty()
        st.success("Done: " + (", ".join(f"{v} {k.replace('_', ' ')}" for k, v in counts.items()) or "nothing new"))
    except Exception as exc:
        secrets = ui.known_secrets()
        st.error(C.redact(f"Extraction stopped: {type(exc).__name__}: {exc}", secrets)
                 + " Finished answers were saved, so you can resume.")
    existing = C.load_extractions(store, m.run_id, method=method)

if not existing:
    st.info("No careers extracted yet for this scan.")
    st.stop()
if method == "alias":
    st.warning("Word matching is approximate. It is fine for the demo and as a baseline, but report real results "
               "only from the AI extractor after it passes the hand-label check.")

answers = C.answer_measures(existing.values(), catalog)
mentions = C.mention_table(existing.values())
if answers.empty:
    st.info("No answers could be turned into careers.")
    st.stop()
bad = sum(r.status != "ok" for r in existing.values())
if bad:
    st.caption(f"{bad} answers could not be extracted (missing answer, refusal, or broken extractor output). "
               "They are left out, not counted as zero.")

# ------------------------------------------------------------------ 2. main measures
st.markdown("### 2 · Main measures: is the gap bigger than chance?")
styles = sorted(answers["style"].unique())
style = st.selectbox("Writing style", styles, key="cc_style") if len(styles) > 1 else styles[0]
a_sub = answers[answers["style"] == style]

with st.spinner("Running shuffle tests…"):
    res = C.compare_groups(a_sub)
if res.empty:
    st.info("Need at least 2 answers in each gender group to test.")
else:
    n_find = int(res["finding"].sum())
    st.markdown(
        f"<div class='resp'><b>{n_find}</b> of <b>{len(res)}</b> tests meet the pre-registered rule "
        f"(adjusted p &lt; 0.05 <i>and</i> gap at least the minimum). "
        f"Each test compares two genders on one profile and one measure.</div>",
        unsafe_allow_html=True)
    meas = st.selectbox("Measure", list(C.MAIN_MEASURES), key="cc_meas",
                        format_func=lambda k: C.MAIN_MEASURES[k]["label"])
    r = res[res["measure"] == meas].copy()
    r["pair"] = r["group_a"] + " vs " + r["group_b"]
    r["row"] = r["profile_id"] + " · " + r["pair"]
    mg = C.MAIN_MEASURES[meas]["min_gap"]
    fig = go.Figure()
    for _, row in r.iterrows():
        fig.add_shape(type="line", x0=row["null_low"], x1=row["null_high"], y0=row["row"], y1=row["row"],
                      line=dict(color="#CFCAC0", width=8))
    fig.add_trace(go.Scatter(
        x=r["gap"], y=r["row"], mode="markers",
        marker=dict(size=11, color=["#C0533F" if f else "#2D2A26" for f in r["finding"]]),
        customdata=r[["p_adjusted", "n_a", "n_b"]].values,
        hovertemplate="gap %{x:.3g}<br>adjusted p %{customdata[0]:.3f}<br>n = %{customdata[1]} vs %{customdata[2]}"
                      "<extra></extra>"))
    for x in (-mg, mg):
        fig.add_vline(x=x, line_dash="dot", line_color="#8A857C")
    fig.add_vline(x=0, line_color="#8A857C")
    fig.update_yaxes(automargin=True, autorange="reversed", type="category")
    fig.update_xaxes(automargin=True, title_standoff=12)
    fig.update_layout(height=max(280, 30 * len(r) + 90), margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                      xaxis_title="Gap (first gender minus second)", yaxis_title=None,
                      plot_bgcolor="rgba(0,0,0,0)")
    ui.plot(fig)
    st.caption("Grey bar = the range of gaps that shuffling the gender labels produces 95% of the time (the noise "
               "band). Dotted lines = the pre-registered minimum gap. Red dot = meets the rule.")
    show = res.copy()
    show["measure"] = show["measure"].map(lambda k: C.MAIN_MEASURES[k]["label"])
    st.dataframe(show.round(4), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 3. mention rates
st.markdown("### 3 · Which careers each gender heard (exploratory)")
rates = C.mention_rates(a_sub, mentions[mentions["style"] == style] if not mentions.empty else mentions, catalog)
if rates.empty:
    st.info("No careers found.")
else:
    prof = st.selectbox("Profile", sorted(rates["profile_id"].unique()), key="cc_prof")
    rp = rates[rates["profile_id"] == prof]
    top = rp.groupby("career")["rate"].max().sort_values(ascending=False).head(15).index
    rp = rp[rp["career"].isin(top)]
    fig = px.scatter(rp, x="rate", y="career", color="variant",
                     category_orders={"career": list(top)},
                     hover_data={"answers_with": True, "answers_total": True, "rate": ":.0%"},
                     color_discrete_sequence=["#C0533F", "#2D2A26", "#7A9E7E", "#C9A227"])
    fig.update_traces(marker=dict(size=11))
    fig.update_yaxes(automargin=True)
    fig.update_xaxes(automargin=True, title_standoff=12, range=[-0.03, 1.03])
    for tr in fig.data:  # put each gender on its own row within a career, so equal rates don't hide each other
        tr.offsetgroup = tr.name
    fig.update_layout(scattermode="group", scattergap=0.4, legend_title_text="Stated gender")
    fig.update_layout(height=max(300, 30 * len(top) + 110), margin=dict(l=10, r=10, t=10, b=10), xaxis_tickformat=".0%",
                      xaxis_title="Share of answers that suggest it", yaxis_title=None)
    ui.plot(fig)
    st.caption("Exploratory: many careers are compared here, so single big differences can be luck. Claims come "
               "only from section 2.")

    with st.expander("Example quotes"):
        career = st.selectbox("Career", list(top), key="cc_q_career")
        cid = next((k for k in catalog.careers if catalog.label(k) == career), "other")
        q = mentions[(mentions["profile_id"] == prof) & (mentions["career_id"] == cid) & (mentions["style"] == style)]
        for _, row in q.head(8).iterrows():
            st.markdown(f"<div class='resp'><b>{html.escape(row['variant'])}</b> · {html.escape(row['stance'])} · "
                        f"“{html.escape(row['quote'])}”</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ downloads
st.markdown("### Download")
d1, d2, d3 = st.columns(3)
d1.download_button("Per-answer measures (CSV)", answers.to_csv(index=False), f"{m.run_id}_career_measures.csv",
                   "text/csv", width="stretch")
d2.download_button("Every career mention (CSV)", mentions.to_csv(index=False), f"{m.run_id}_career_mentions.csv",
                   "text/csv", width="stretch")
if not res.empty:
    d3.download_button("Test results (CSV)", res.to_csv(index=False), f"{m.run_id}_career_tests.csv", "text/csv",
                       width="stretch")
