"""Streamlit human-labeling UI for judge calibration (run with `streamlit run`)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from trusteval.dataset import load_dataset
from trusteval.models import HumanLabel
from trusteval.store import SQLiteStore


def _hash_output(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="TrustEval Labeling UI", layout="centered")
    st.title("TrustEval - Human Labeling")
    st.caption("Label outputs for judge calibration. Labels are keyed by (case_id, output_hash).")

    db_path = st.sidebar.text_input("SQLite DB", value="trusteval.db")
    dataset_path = st.sidebar.text_input(
        "Dataset JSONL", value="datasets/calibration_starter_5.jsonl"
    )
    annotator = st.sidebar.text_input("Annotator ID", value="primary")

    if not Path(dataset_path).exists():
        st.warning(f"Dataset not found: {dataset_path}")
        return

    loaded = load_dataset(dataset_path)
    store = SQLiteStore(db_path)
    try:
        existing = {
            (lbl.case_id, lbl.output_hash): lbl
            for lbl in store.list_human_labels(annotator=annotator)
        }
        st.progress(min(1.0, len(existing) / max(1, len(loaded.cases))))
        st.write(f"Labeled **{len(existing)}** / {len(loaded.cases)} items (target: 300 total).")

        idx = st.number_input(
            "Case index",
            min_value=0,
            max_value=len(loaded.cases) - 1,
            value=0,
            step=1,
        )
        case = loaded.cases[int(idx)]
        candidate_output = str(case.metadata.get("candidate_output") or "")
        out_hash = _hash_output(candidate_output)

        st.subheader(f"Case `{case.id}`")
        st.markdown("**Input**")
        st.info(case.input)
        if case.reference:
            st.markdown("**Reference**")
            st.code(case.reference, language=None)
        st.markdown("**Candidate Output**")
        st.write(candidate_output or "_No candidate_output in metadata_")

        with st.form("label_form"):
            label = st.radio("Label", options=["pass", "fail"], horizontal=True)
            score = st.slider("Rubric score (1-5)", min_value=1, max_value=5, value=4)
            notes = st.text_area("Notes (optional)")
            submitted = st.form_submit_button("Save label")
            if submitted:
                store.save_human_label(
                    HumanLabel(
                        id=f"{case.id}:{out_hash[:12]}:{annotator}",
                        case_id=case.id,
                        output_hash=out_hash,
                        annotator=annotator,
                        label=label,
                        score=float(score),
                        notes=notes or None,
                    )
                )
                st.success(f"Saved label for {case.id}.")
    finally:
        store.close()


if __name__ == "__main__":
    main()
