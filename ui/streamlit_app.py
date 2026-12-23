"""Streamlit dashboard for the crop health monitoring and advisory system."""

import json

import pandas as pd
import streamlit as st

from crop_advisor.advisor import Advisor
from crop_advisor.config import ROOT
from crop_advisor.data import FEATURE_BOUNDS, FEATURE_INFO, FEATURES

st.set_page_config(page_title="Crop Health Advisor", page_icon="🌱", layout="wide")


@st.cache_resource
def get_advisor() -> Advisor:
    a = Advisor()
    _ = a.bundle, a.retriever
    return a


advisor = get_advisor()
samples = json.loads((ROOT / "data" / "sample_readings.json").read_text())
STATUS_COLOR = {"Healthy": "green", "At risk": "orange", "Stressed": "red"}

st.title("🌱 Crop Health Monitoring & Advisory")
st.caption(
    "Soil and weather readings in, stress diagnosis and grounded advice out. Runs fully offline."
)

tab_check, tab_ask, tab_model = st.tabs(
    ["Field health check", "Ask the agronomist", "Model & metrics"]
)

with tab_check:
    left, right = st.columns([1, 2], gap="large")
    with left:
        names = [s["name"] for s in samples]
        choice = st.selectbox("Load a sample field", names, index=1)
        sample = samples[names.index(choice)]
        crop = st.selectbox("Crop", advisor.crops, index=advisor.crops.index(sample["crop"]))
        readings = {}
        for f in FEATURES:
            info, (lo, hi) = FEATURE_INFO[f], FEATURE_BOUNDS[f]
            label = f"{info['name']} ({info['unit']})" if info["unit"] else info["name"]
            readings[f] = st.number_input(
                label, float(lo), float(hi), float(sample["readings"][f]), key=f"{choice}-{f}"
            )
    with right:
        r = advisor.analyze(crop, readings)
        c1, c2, c3 = st.columns(3)
        c1.metric("Health score", f"{r['health_score']}/100")
        c2.markdown(f"**Status**  \n:{STATUS_COLOR[r['status']]}[{r['status']}]")
        c3.metric(f"Condition match for {crop}", f"{r['suitability']['probability']:.0%}")
        st.info(r["summary"])
        if r["flags"]:
            st.subheader("Stress indicators")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Parameter": f["name"],
                            "Value": f["value"],
                            "Healthy range": f"{f['healthy_min']} – {f['healthy_max']}",
                            "Condition": f["condition"],
                            "Severity": f["severity"],
                            "Type": f["stress_type"],
                        }
                        for f in r["flags"]
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
            st.subheader("Recommended actions")
            for a in r["actions"]:
                st.markdown(
                    f"**{a['condition']}** ({a['severity']}): {a['action']}  \n"
                    f"<sub>Source: `{a['source']}`</sub>",
                    unsafe_allow_html=True,
                )
        st.subheader("Best-suited crops for these conditions")
        st.bar_chart(
            pd.DataFrame(r["suitability"]["top_crops"]).set_index("crop"),
            horizontal=True,
            height=180,
        )
        st.caption(r["disclaimer"])

with tab_ask:
    st.write(
        "Ask about nutrients, soil pH, water, temperature or disease risk. "
        f"Answer provider: `{advisor.settings.llm_provider}`."
    )
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    if q := st.chat_input("e.g. Lower leaves of my maize are turning yellow"):
        st.session_state.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        res = advisor.ask(q)
        srcs = "\n".join(
            f"{i}. {s['title']} › {s['section']}" for i, s in enumerate(res["sources"], 1)
        )
        answer = f"{res['answer']}\n\n**Sources**\n{srcs}" if srcs else res["answer"]
        if res["fallback_reason"]:
            answer += f"\n\n_LLM unavailable, used offline answer: {res['fallback_reason']}_"
        st.session_state.chat.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)

with tab_model:
    m = advisor.bundle.metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected model", m["selected_model"])
    c2.metric("Test accuracy", f"{m['test_accuracy']:.2%}")
    c3.metric("Test macro-F1", f"{m['test_f1_macro']:.2%}")
    c4.metric("Accuracy, 10% sensor noise", f"{m['test_accuracy_noisy_10pct']:.2%}")
    st.subheader("5-fold cross-validation (training split)")
    st.dataframe(pd.DataFrame(m["model_comparison_cv5"]).T, use_container_width=True)
    rpath = ROOT / "reports" / "retrieval_metrics.json"
    if rpath.exists():
        st.subheader("Retrieval quality (32 hand-labelled queries)")
        rm = json.loads(rpath.read_text())
        st.dataframe(
            pd.DataFrame({k: v for k, v in rm.items() if isinstance(v, dict)}).T,
            use_container_width=True,
        )
    st.caption(f"Dataset: {m['dataset_rows']} rows, {m['n_classes']} crops, seed {m['seed']}.")
