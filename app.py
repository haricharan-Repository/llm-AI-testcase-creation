"""Streamlit UI: generate Gherkin/BDD test cases from a requirement using a local LLM (Ollama)."""

import streamlit as st

from gherkin_generator import (
    DEFAULT_MODEL,
    analyze_requirement,
    check_ollama,
    clean_gherkin,
    feature_filename,
    generate_gherkin_from_analysis_stream,
    generate_gherkin_stream,
)

st.set_page_config(page_title="Gherkin Test Case Generator", page_icon="🥒", layout="wide")

st.title("🥒 Gherkin/BDD Test Case Generator")
st.caption(
    "Paste a requirement, generate Gherkin test cases with a local, open-source LLM "
    "via Ollama — no API key required."
)

status = check_ollama()

with st.sidebar:
    st.header("Settings")
    if not status.reachable:
        st.error(
            "Can't reach Ollama. Install it from https://ollama.com, run `ollama serve`, "
            "then pull a model, e.g.:\n\n`ollama pull llama3.2:3b`"
        )
        st.code(f"Connection error:\n{status.error}", language="text")
        model = DEFAULT_MODEL
    elif not status.models:
        st.warning(
            "Ollama is running but no models are pulled yet. Run e.g. "
            "`ollama pull llama3.2:3b` in a terminal, then refresh this page."
        )
        model = DEFAULT_MODEL
    else:
        st.success(f"Connected to Ollama ({len(status.models)} model(s) available)")
        default_index = status.models.index(DEFAULT_MODEL) if DEFAULT_MODEL in status.models else 0
        model = st.selectbox("Model", status.models, index=default_index)

    mode = st.radio(
        "Coverage mode",
        ["Quick (recommended)", "Deep coverage"],
        help=(
            "Quick mode is one fast LLM call targeting a scenario count — the best fit "
            "for a small, lightweight model. Deep coverage runs two passes (analyze, "
            "then generate against that checklist) for more thorough coverage, but "
            "takes noticeably longer and asks more of the model per call."
        ),
    )
    deep_mode = mode.startswith("Deep")

    if deep_mode:
        st.caption(
            "No scenario cap — the model covers every rule and edge case found "
            "during analysis. Takes longer (two generation passes)."
        )
        num_scenarios = None
        include_edge_cases = True
    else:
        num_scenarios = st.slider("Target number of scenarios", min_value=1, max_value=10, value=3)
        include_edge_cases = st.checkbox("Include edge cases / negative scenarios", value=True)

requirement = st.text_area(
    "Requirement",
    height=220,
    placeholder=(
        "Example: Users must be able to reset their password via an emailed link. "
        "The link expires after 24 hours. Passwords must be at least 8 characters "
        "and contain a number."
    ),
)

generate_clicked = st.button("Generate test cases", type="primary", disabled=not status.reachable)

if "gherkin_output" not in st.session_state:
    st.session_state.gherkin_output = ""
if "analysis_output" not in st.session_state:
    st.session_state.analysis_output = ""

if generate_clicked:
    if not requirement.strip():
        st.warning("Enter a requirement first.")
    else:
        st.session_state.analysis_output = ""
        try:
            if deep_mode:
                with st.status(f"Step 1/2: Analyzing requirement with {model}...", expanded=False) as step:
                    analysis = analyze_requirement(requirement, model=model)
                    st.session_state.analysis_output = analysis
                    step.update(label="Step 1/2: Analysis complete", state="complete")

                placeholder = st.empty()
                collected = ""
                with st.spinner(f"Step 2/2: Generating comprehensive Gherkin with {model}..."):
                    for chunk in generate_gherkin_from_analysis_stream(requirement, analysis, model=model):
                        collected += chunk
                        placeholder.code(collected, language="gherkin")
                st.session_state.gherkin_output = clean_gherkin(collected)
            else:
                placeholder = st.empty()
                collected = ""
                with st.spinner(f"Generating with {model}..."):
                    for chunk in generate_gherkin_stream(
                        requirement,
                        model=model,
                        num_scenarios=num_scenarios,
                        include_edge_cases=include_edge_cases,
                    ):
                        collected += chunk
                        placeholder.code(collected, language="gherkin")
                st.session_state.gherkin_output = clean_gherkin(collected)
        except Exception as exc:  # noqa: BLE001 - surface generation errors to the UI
            st.error(f"Generation failed: {exc}")
            st.session_state.gherkin_output = ""

if st.session_state.analysis_output:
    with st.expander("Requirements analysis (coverage checklist used for generation)"):
        st.markdown(st.session_state.analysis_output)

if st.session_state.gherkin_output:
    st.subheader("Generated Gherkin")
    scenario_count = st.session_state.gherkin_output.count("Scenario")
    st.caption(f"{scenario_count} scenario block(s) generated.")
    st.code(st.session_state.gherkin_output, language="gherkin")
    st.download_button(
        "Download .feature file",
        data=st.session_state.gherkin_output,
        file_name=feature_filename(requirement or "requirement"),
        mime="text/plain",
    )
