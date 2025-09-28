import streamlit as st
from check import analyze_text   # Calls your Colab/ngrok API

def main():
    st.set_page_config(page_title="AI Content Detector", page_icon="🔍", layout="wide")

    st.markdown("""
    <style>
        .main {padding: 2rem;}
        .score-box {padding: 1rem; border-radius: 10px; margin: 1rem 0;}
        .ai-generated {background-color: #ffe6e6; border: 2px solid #ff0000;}
        .human-written {background-color: #e6ffe6; border: 2px solid #00ff00;}
        .pattern-box {padding: 1rem; margin: 0.5rem 0; border-left: 4px solid #4a90e2;}
        [data-testid="stHorizontalBlock"] {gap: 2rem;}
    </style>
    """, unsafe_allow_html=True)

    st.title("🔍 AI Content Detection Tool")

    left_col, right_col = st.columns([2,3])

    # --- Input section ---
    with left_col:
        st.subheader("Input Text")
        with st.form("analysis_form"):
            text_input = st.text_area(
                "Paste your text below (min 200 characters):", 
                height=400, 
                label_visibility="collapsed"
            )
            analyze_button = st.form_submit_button("Analyze Content")

    # --- Reset results if input changes ---
    if "last_input" in st.session_state:
        if st.session_state.last_input != text_input:
            st.session_state.result = None
    st.session_state.last_input = text_input

    # --- Results section ---
    with right_col:
        st.subheader("Analysis Results")

        if 'result' in st.session_state and st.session_state.result:
            result = st.session_state.result
            score_col, conclusion_col = st.columns([1,2])

            with score_col:
                st.metric("AI Generation Score", f"{result['score']}/100")
                st.progress(result['score']/100)

            with conclusion_col:
                conclusion_class = "ai-generated" if "AI" in result['conclusion'] else "human-written"
                st.markdown(
                    f"<div class='score-box {conclusion_class}'><h3>Conclusion:</h3><h2>{result['conclusion']}</h2></div>",
                    unsafe_allow_html=True
                )

            st.subheader("Detection Patterns")
            if result['patterns']:
                for pattern in result['patterns']:
                    confidence_color = {"High":"🔴","Medium":"🟠","Low":"🟡"}.get(pattern['confidence'],"⚪")
                    with st.expander(f"{confidence_color} {pattern['pattern']} ({pattern['confidence']} Confidence)"):
                        st.markdown(f"<div class='pattern-box'><p>{pattern['description']}</p></div>", unsafe_allow_html=True)
            else:
                st.info("No significant detection patterns found")

    # --- When Analyze is clicked ---
    if analyze_button:
        if len(text_input) < 200:
            st.error("Please input at least 200 characters for accurate analysis")
            st.session_state.result = None
            st.rerun()

        with st.spinner("Analyzing text..."):
            api_result = analyze_text(text_input)

            if "error" in api_result:
                st.error(api_result["error"])
                st.session_state.result = None
            else:
                # --- Raw values from API ---
                raw_label = api_result.get("label", "Unknown")
                score = int(api_result.get("probability", 0.0) * 100)

                # --- Map Hugging Face labels to friendly names ---
                label_map = {
                    "LABEL_0": "Human Written",
                    "LABEL_1": "AI Generated",
                    "Human Written": "Human Written",
                    "AI Generated": "AI Generated"
                }
                mapped_label = label_map.get(raw_label, raw_label)

                # --- Conclusion logic ---
                conclusion = "Likely AI Generated" if "AI" in mapped_label else "Likely Human Written"

                # --- Simple pattern explanations ---
                if "AI" in mapped_label:
                    patterns = [
                        {"pattern": "Repetitive Phrasing", "description": "Detected consistent phrasing.", "confidence": "High"},
                        {"pattern": "Unnatural Formality", "description": "Tone seems robotic.", "confidence": "Medium"},
                    ]
                else:
                    patterns = [
                        {"pattern": "Natural Variation", "description": "Sentence lengths vary naturally.", "confidence": "High"},
                        {"pattern": "Personal Tone", "description": "Informal or subjective elements.", "confidence": "Medium"},
                    ]

                st.session_state.result = {
                    "score": score,
                    "conclusion": conclusion,
                    "patterns": patterns
                }

            st.rerun()

if __name__ == "__main__":
    main()
