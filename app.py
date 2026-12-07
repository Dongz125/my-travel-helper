"""Streamlit interface for MyTravelHelper."""

import logging

import streamlit as st

from travel_nlp import MAX_CHARACTERS, analyze_request, analyze_review


REVIEW_EXAMPLE = (
    "The room was clean and comfortable. The staff were wonderful. "
    "The breakfast was awful and the price was far too high."
)
REQUEST_EXAMPLE = "Can you book a flight from London to Paris on May 12 for less than $300?"
MODES = {
    "Travel review": ("Paste a travel review", REVIEW_EXAMPLE, analyze_review),
    "Travel request": ("Enter a travel request", REQUEST_EXAMPLE, analyze_request),
}


def show_review(result):
    st.metric("Overall sentiment", result["sentiment"]["label"])
    st.caption(f'Model score · {result["sentiment"]["score"]:.0%}')

    aspects_column, topics_column = st.columns([3, 2])
    with aspects_column:
        st.subheader("Aspect sentiment")
        if not result["aspects"]:
            st.write("No price, service, room, or food mentions found.")
        for aspect in result["aspects"]:
            with st.expander(f'{aspect["aspect"]} · {aspect["label"]}'):
                for evidence in aspect["evidence"]:
                    st.text(evidence["text"])
                    st.caption(f'{evidence["label"]} · {evidence["score"]:.0%}')

    with topics_column:
        st.subheader("Review topics")
        if not result["topics"]:
            st.write("No topic met the score threshold.")
        for topic in result["topics"]:
            st.progress(topic["score"], text=f'{topic["label"]} · {topic["score"]:.0%}')


def show_request(result):
    st.metric("Top intent", result["intent"]["label"])
    st.caption(f'Model score · {result["intent"]["score"]:.0%}')
    with st.expander("Other candidate intents"):
        for intent in result["alternatives"]:
            st.write(f'{intent["label"]} · {intent["score"]:.0%}')

    st.subheader("Extracted entities")
    if not result["entities"]:
        st.write("No travel entities found.")
        return
    rows = [
        {
            "Text": entity["text"],
            "Type": entity["type"],
            "Source": entity["source"],
            "Model score": f'{entity["score"]:.0%}' if entity["score"] is not None else "—",
        }
        for entity in result["entities"]
    ]
    st.dataframe(rows, hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="MyTravelHelper", page_icon="🧭")
    st.title("MyTravelHelper")
    st.write("Analyze an English travel review or extract details from a travel request.")
    mode = st.radio("Analysis mode", MODES.keys(), horizontal=True)
    label, example, analyze = MODES[mode]
    input_key = f"input_{mode}"
    if st.button("Load an example"):
        st.session_state[input_key] = example

    with st.form(f"form_{mode}"):
        text = st.text_area(label, height=165, max_chars=MAX_CHARACTERS, key=input_key)
        submitted = st.form_submit_button("Analyze", type="primary")

    if submitted:
        st.session_state.pop("analysis_result", None)
        if not text.strip():
            st.warning("Enter some text to analyze.")
            return
        try:
            with st.spinner("Analyzing text. The first run downloads the required models."):
                result = analyze(text)
        except (OSError, RuntimeError):
            logging.exception("Travel analysis failed")
            st.error("Analysis failed. Check the model download and try again.")
            return
        st.session_state["analysis_result"] = (mode, text, result)

    saved = st.session_state.get("analysis_result")
    if saved is not None and saved[:2] == (mode, text):
        st.divider()
        if mode == "Travel review":
            show_review(saved[2])
        else:
            show_request(saved[2])


if __name__ == "__main__":
    main()
