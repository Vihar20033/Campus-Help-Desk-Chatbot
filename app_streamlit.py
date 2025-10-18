import streamlit as st
import os, json
from utils.embeddings import embed_query
from utils import search
from pathlib import Path
import pandas as pd

INDEX_DIR = Path("index")
DATA_PATH = Path("data/kb.csv")

st.set_page_config(page_title="Campus Helpdesk", layout="centered")

def load_kb_df():
    return pd.read_csv(DATA_PATH)

def show_user_page():
    st.title("Campus Helpdesk — Demo (Medium-scale)")
    st.write("Ask campus-related questions. Uses semantic search over a small KB.")
    if "history" not in st.session_state:
        st.session_state.history = []
    q = st.text_input("Your question")
    if st.button("Ask"):
        if not q.strip():
            st.warning("Please type a question.")
            return
        # embed query
        with st.spinner("Searching..."):
            q_emb = embed_query(q)
            scores, ids = search.semantic_search(q_emb, top_k=3)
            meta = search.load_meta()
            results = []
            for s,i in zip(scores, ids):
                try:
                    m = meta[int(i)]
                except Exception:
                    m = meta[i] if i < len(meta) else None
                if m:
                    results.append({"score": float(s), "title": m.get("title"), "answer": m.get("answer"), "source": m.get("source")})
        if not results:
            st.info("No relevant info found. Try rephrasing.")
        else:
            st.subheader("Top answers")
            for i,r in enumerate(results, start=1):
                st.markdown(f"**{i}. {r['title']}**")
                st.write(r['answer'])
                st.caption(f"Source: {r.get('source','KB')} — Score: {r['score']:.3f}")
            # update history
            st.session_state.history.append({"q": q, "results": results})
            st.markdown("---")
            st.write("Was this helpful?")
            c1, c2 = st.columns(2)
            if c1.button("👍 Yes"):
                st.success("Thanks for feedback!")
            if c2.button("👎 No"):
                st.info("Noted — admin will review.")

def show_admin_page():
    st.title("Admin — Manage KB")
    st.write("Edit the knowledge base (`data/kb.csv`) and rebuild index.")
    pwd = st.text_input("Admin password", type="password")
    from dotenv import load_dotenv
    load_dotenv()
    admin_pw = os.getenv("ADMIN_PASSWORD", "admin123")
    if pwd != admin_pw:
        st.warning("Enter admin password to continue.")
        return
    df = load_kb_df()
    st.subheader("Current KB (first 50 rows)")
    st.dataframe(df)
    st.markdown("---")
    st.subheader("Add new KB row")
    with st.form("add_row_form"):
        rid = st.text_input("id")
        title = st.text_input("title")
        question = st.text_area("question")
        answer = st.text_area("answer")
        keywords = st.text_input("keywords (semicolon separated)")
        source = st.text_input("source")
        submitted = st.form_submit_button("Add row")
        if submitted:
            if not rid or not question or not answer:
                st.error("id, question and answer are required.")
            else:
                new_row = {"id":rid,"title":title,"question":question,"answer":answer,"keywords":keywords,"source":source}
                df = df.append(new_row, ignore_index=True)
                df.to_csv(DATA_PATH, index=False)
                st.success("Row added. Please rebuild index.")
    st.markdown("---")
    if st.button("Rebuild index (runs build_index.py)"):
        st.info("Building index... This may take a minute.")
        import subprocess
        subprocess.Popen(["python","build_index.py"])
        st.success("Index rebuild started (background). Check index/ when done.")

def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["User","Admin"])
    if page == "User":
        show_user_page()
    else:
        show_admin_page()

if __name__ == '__main__':
    main()
