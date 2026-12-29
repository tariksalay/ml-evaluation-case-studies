"""Review drafted cases and compare runs:  streamlit run app.py"""
import duckdb
import streamlit as st

from evalgen.__main__ import DB, read_cases, write_cases

st.title("Eval dataset review")
cases = read_cases()
st.caption(f"{sum(c.approved for c in cases)} of {len(cases)} approved")
edited = st.data_editor(
    [c.model_dump() for c in cases], hide_index=True,
    disabled=["id", "prompt", "cluster", "traffic", "thumbs_down"])
if st.button("Save review"):
    write_cases([type(cases[0]).model_validate(row) for row in edited])
    st.success("Saved")
if DB.exists():
    with duckdb.connect(str(DB), read_only=True) as db:
        st.subheader("Runs")
        st.dataframe(db.execute("SELECT version, count(*) AS cases, avg(passed::INT) AS pass_rate "
                                "FROM runs GROUP BY version ORDER BY version").df(), hide_index=True)
