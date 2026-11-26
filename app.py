import io, re, hashlib
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="NEXUS · Semantic Search",page_icon="✦",layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--bg:#080e1b;--panel:#111d32;--line:#263b5c;--muted:#9eafcb;--text:#eff4ff;--violet:#8795ff;--cyan:#5de0d0}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(ellipse at 10% 0%,#1b2e52 0%,#0b1425 43%,#070d18 100%);color:var(--text)}
.block-container{max-width:1500px;padding-top:1.4rem;padding-bottom:3rem}
h1,h2,h3{font-family:'Space Grotesk',sans-serif;letter-spacing:-.04em}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#101b30,#0a1323);border-right:1px solid #263b5c}
[data-testid="stMetric"]{background:linear-gradient(145deg,#172744,#101a2c);border:1px solid #2a4165;padding:17px 19px;border-radius:17px}
[data-testid="stMetricLabel"]{color:#aabbd7}
[data-testid="stMetricValue"]{font-family:'Space Grotesk';color:#f6f8ff}
.stButton>button,.stDownloadButton>button{border-radius:12px;border:1px solid #5269a0;background:linear-gradient(105deg,#7183ff,#5669dc);color:white;font-weight:700;min-height:2.8rem}
.stTextInput input,.stTextArea textarea{background:#101c31;color:#f4f7ff;border:1px solid #30496f;border-radius:11px}
div[data-testid="stExpander"]{border:1px solid #2a4165;border-radius:14px;background:#111b2d}
.hero{padding:30px 34px;border:1px solid #344d78;border-radius:24px;background:linear-gradient(115deg,rgba(42,61,111,.95),rgba(20,42,70,.94) 58%,rgba(13,74,81,.86));box-shadow:0 18px 60px #0005;margin-bottom:22px}
.eyebrow{color:#b3c0ff;font-weight:700;letter-spacing:.16em;text-transform:uppercase;font-size:.72rem}
.hero h1{font-size:2.65rem;color:#fff;margin:.3rem 0}
.hero p{color:#d2def6;font-size:1.02rem;max-width:900px;margin:0}
.pill{display:inline-block;border:1px solid #506a99;background:#1b2e50;color:#d1ddff;border-radius:99px;padding:5px 11px;font-size:.73rem;margin:3px}
.result{background:linear-gradient(145deg,#152540,#101a2c);border:1px solid #2a4165;border-radius:16px;padding:16px;margin:9px 0}
div[data-testid="stDataFrame"]{border:1px solid #2a4165;border-radius:12px}
.callout{background:#102b38;border-left:3px solid #5de0d0;padding:13px 16px;border-radius:9px;color:#d9edf0}
small,.muted{color:#9eafcb}
</style>""",unsafe_allow_html=True)

@st.cache_data
def load_data():
    d=pd.read_csv("dataset.csv").fillna("")
    d["source"]="Curated sample corpus";d["page"]="";d["chunk_id"]=d.doc_id
    return d[["doc_id","title","text","category","source","page","chunk_id"]]
@st.cache_resource(show_spinner="Loading semantic model…")
def model(name): return SentenceTransformer(name)
def pdf_chunks(files):
    out=[]
    for f in files:
        reader=PdfReader(io.BytesIO(f.getvalue()))
        fid=hashlib.md5(f.getvalue()).hexdigest()[:8]
        for pno,p in enumerate(reader.pages,1):
            words=re.sub(r"\s+"," ",p.extract_text() or "").split()
            start=0; partno=1
            while start<len(words):
                txt=" ".join(words[start:start+170])
                if len(txt)>40: out.append(dict(doc_id=f"PDF-{fid}-{pno}-{partno}",title=f"{f.name} · page {pno}",text=txt,category="Uploaded PDF",source=f.name,page=pno,chunk_id=f"{fid}-{pno}-{partno}"))
                start+=135;partno+=1
    return pd.DataFrame(out,columns=["doc_id","title","text","category","source","page","chunk_id"])
def retrieve(query,frame,model_name):
    texts=(frame.title.astype(str)+". "+frame.text.astype(str)).tolist()
    vec=TfidfVectorizer(stop_words="english",ngram_range=(1,2),sublinear_tf=True)
    mat=vec.fit_transform(texts); qv=vec.transform([query]); lexical=cosine_similarity(qv,mat).ravel()
    enc=model(model_name)
    emb=enc.encode(texts,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
    qemb=enc.encode([query],normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
    semantic=cosine_similarity(qemb,emb).ravel()
    terms=vec.get_feature_names_out(); qw=qv.toarray().ravel(); explanations={}
    for i in np.argsort(lexical)[::-1][:15]:
        contributions=qw*mat[i].toarray().ravel()
        explanations[str(frame.iloc[i].doc_id)]=[terms[j] for j in np.argsort(contributions)[::-1] if contributions[j]>0][:6]
    return lexical,semantic,explanations
def ranked(frame,scores,k):
    ix=np.argsort(scores)[::-1][:k]; out=frame.iloc[ix].copy()
    out["rank"]=range(1,len(out)+1);out["score"]=scores[ix]
    return out
def metrics(order,relevant,k):
    rel=set(relevant); top=order[:k]; hits=rel.intersection(top)
    rr=next((1/(i+1) for i,x in enumerate(top) if x in rel),0)
    return len(hits)/k,len(hits)/len(rel) if rel else 0,rr
def hero(no,title,desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">{no} / NEXUS WORKSPACE</div><h1>{title}</h1><p>{desc}</p></div>',unsafe_allow_html=True)

if "uploads" not in st.session_state: st.session_state.uploads={}
if "history" not in st.session_state: st.session_state.history=[]
if "last" not in st.session_state: st.session_state.last=None
if "benchmark" not in st.session_state: st.session_state.benchmark=None
with st.sidebar:
    st.markdown("# ✦ NEXUS")
    st.caption("SEMANTIC RETRIEVAL STUDIO")
    page=st.radio("NAVIGATION",["⌕  Search Studio","▤  PDF Library","◈  Benchmark Lab","▥  Corpus Explorer","◎  Project Guide"],label_visibility="collapsed")
    st.markdown("---")
    st.caption("MODEL CONFIGURATION")
    model_name=st.selectbox("Sentence encoder",["all-MiniLM-L6-v2"])
    st.caption("First semantic search downloads the model. Internet required once.")
    st.markdown("---")
    st.markdown('<span class="pill">TF-IDF</span><span class="pill">EMBEDDINGS</span><span class="pill">COSINE</span>',unsafe_allow_html=True)
    st.caption("Problem 15 · NLP Practical Workbook")
sample=load_data()
pdfs=pdf_chunks(list(st.session_state.uploads.values())) if st.session_state.uploads else pd.DataFrame(columns=sample.columns)
corpus=pd.concat([sample,pdfs],ignore_index=True).drop_duplicates("doc_id").reset_index(drop=True)

if page=="⌕  Search Studio":
    hero("01","Search by words. Search by meaning.","Compare lexical retrieval and semantic retrieval side by side. Inspect why results appear and trace passages back to their source.")
    a,b,c=st.columns(3);a.metric("Indexed passages",f"{len(corpus):,}");b.metric("Curated documents",len(sample));c.metric("PDF passages",len(pdfs))
    st.markdown("### Ask your collection")
    query=st.text_input("Query",placeholder="Try: How can a computer find things in a photograph?",label_visibility="collapsed")
    c1,c2,c3=st.columns([1,1,1]);k=c1.select_slider("Results per method",[3,5,7,10],value=3);scope=c2.selectbox("Search scope",["All content","PDFs only","Sample corpus only"]);threshold=c3.slider("Display score threshold",0.0,0.8,0.0,0.05)
    frame=corpus if scope=="All content" else pdfs if scope=="PDFs only" else sample
    if st.button("✦  Compare retrieval methods",use_container_width=True):
        if not query.strip(): st.warning("Enter a query first.")
        elif frame.empty: st.warning("No documents in this collection yet.")
        else:
            with st.spinner("Comparing both retrieval engines…"):
                l,s,e=retrieve(query.strip(),frame,model_name)
                st.session_state.last=dict(query=query,tf=ranked(frame,l,k),sem=ranked(frame,s,k),exp=e,scope=scope)
                st.session_state.history.insert(0,{"Time":datetime.now().strftime("%H:%M:%S"),"Query":query,"Scope":scope})
    r=st.session_state.last
    if r:
        st.markdown("---");st.markdown(f"### Results for “{r['query']}”")
        t=set(r["tf"].doc_id);s=set(r["sem"].doc_id)
        x,y,z=st.columns(3);x.metric("Top-1 agreement","Yes" if r["tf"].iloc[0].doc_id==r["sem"].iloc[0].doc_id else "Different");y.metric("Shared top-K",f"{len(t&s)} / {len(t|s)}");z.metric("Scope",r["scope"])
        left,right=st.columns(2,gap="large")
        for col,data,title,kind in [(left,r["tf"],"01 · TF-IDF","lexical"),(right,r["sem"],"02 · EMBEDDINGS","semantic")]:
            with col:
                st.markdown("#### "+title)
                for _,row in data.iterrows():
                    if row.score<threshold: continue
                    with st.container(border=True):
                        st.markdown(f"**#{row['rank']} · {row['title']}**")
                        st.caption(f"{row['source']} · {row['category']} · cosine {row['score']:.4f}")
                        st.write(row.text[:520]+("…" if len(row.text)>520 else ""))
                        if str(row.page): st.caption(f"Source page: {row.page}")
                        if kind=="lexical":
                            terms=r["exp"].get(str(row.doc_id),[])
                            st.markdown("**Matched query terms:** "+(", ".join(f"`{t}`" for t in terms) if terms else "No shared weighted terms"))
                        else: st.caption("Dense-vector similarity reflects learned semantic proximity; it is not a token-level explanation.")
                        st.progress(float(np.clip(row.score,0,1)))
        chart=pd.concat([r["tf"][["title","score"]].assign(Method="TF-IDF"),r["sem"][["title","score"]].assign(Method="Embeddings")])
        fig=px.bar(chart,x="title",y="score",color="Method",barmode="group",template="plotly_dark",title="Retrieved passage similarity")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",xaxis_tickangle=-25,yaxis_range=[0,1])
        st.plotly_chart(fig,use_container_width=True)
        st.download_button("↓ Export search comparison",chart.to_csv(index=False).encode(),"search_comparison.csv","text/csv")
        st.markdown('<div class="callout"><b>How to interpret:</b> TF-IDF rewards shared terms. Embeddings may connect paraphrases. Similarity scores are not probabilities and are not directly calibrated against each other.</div>',unsafe_allow_html=True)
    with st.expander("Recent searches"): st.dataframe(pd.DataFrame(st.session_state.history),use_container_width=True,hide_index=True)

elif page=="▤  PDF Library":
    hero("02","Your documents. Searchable.","Upload text-based PDFs. NEXUS extracts text page by page, creates overlapping passages, and preserves source page references.")
    st.markdown('<div class="callout">Text-based PDFs are supported. Scanned image-only documents require OCR, which is not included. Uploads are retained in the current app session only.</div>',unsafe_allow_html=True)
    files=st.file_uploader("ADD PDF DOCUMENTS",type=["pdf"],accept_multiple_files=True)
    if files:
        for f in files: st.session_state.uploads[f.name]=f
        st.success(f"{len(st.session_state.uploads)} file(s) in this session.")
    if st.session_state.uploads:
        st.dataframe(pd.DataFrame([{"File":n,"Size KB":round(len(f.getvalue())/1024,1)} for n,f in st.session_state.uploads.items()]),hide_index=True,use_container_width=True)
        st.metric("Extracted passages",len(pdfs))
        if not pdfs.empty: st.dataframe(pdfs[["title","source","page","text"]].head(15),hide_index=True,use_container_width=True)
        remove=st.selectbox("Remove document",["Keep all"]+list(st.session_state.uploads))
        if remove!="Keep all" and st.button("Remove selected"): del st.session_state.uploads[remove];st.rerun()
    else: st.info("Upload your first PDF to build a searchable document library.")

elif page=="◈  Benchmark Lab":
    hero("03","Prove it with measurements.","Evaluate both retrieval methods using Precision@K, Recall@K and Mean Reciprocal Rank on the supplied test queries.")
    tests=pd.read_csv("test_queries.csv")
    st.markdown('<div class="callout"><b>Research integrity:</b> relevance IDs are starter human judgments. Inspect and correct them before reporting the metrics as experimental findings.</div>',unsafe_allow_html=True)
    st.dataframe(tests,hide_index=True,use_container_width=True)
    k=st.select_slider("K for evaluation",[1,2,3],value=3)
    if st.button("▶ Run complete benchmark",use_container_width=True):
        results=[];bar=st.progress(0)
        for i,row in tests.iterrows():
            rel=str(row.relevant_doc_ids).split("|");l,s,_=retrieve(row["query"],sample,model_name)
            lo=sample.iloc[np.argsort(l)[::-1]].doc_id.astype(str).tolist();so=sample.iloc[np.argsort(s)[::-1]].doc_id.astype(str).tolist()
            lp,lr,lm=metrics(lo,rel,k);sp,sr,sm=metrics(so,rel,k)
            results.append({"Query":row["query"],"TF-IDF P@K":lp,"Embeddings P@K":sp,"TF-IDF R@K":lr,"Embeddings R@K":sr,"TF-IDF RR":lm,"Embeddings RR":sm})
            bar.progress((i+1)/len(tests))
        st.session_state.benchmark=pd.DataFrame(results)
    if st.session_state.benchmark is not None:
        out=st.session_state.benchmark
        avg=pd.DataFrame({"Metric":["Precision@K","Recall@K","MRR"],"TF-IDF":[out["TF-IDF P@K"].mean(),out["TF-IDF R@K"].mean(),out["TF-IDF RR"].mean()],"Embeddings":[out["Embeddings P@K"].mean(),out["Embeddings R@K"].mean(),out["Embeddings RR"].mean()]})
        st.markdown("### Aggregate performance");st.dataframe(avg.round(3),hide_index=True,use_container_width=True)
        fig=px.bar(avg.melt("Metric",var_name="Method",value_name="Score"),x="Metric",y="Score",color="Method",barmode="group",template="plotly_dark")
        fig.update_layout(yaxis_range=[0,1],paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
        st.markdown("### Per-query results");st.dataframe(out.round(3),hide_index=True,use_container_width=True)
        st.download_button("↓ Download benchmark CSV",out.to_csv(index=False).encode(),"benchmark_results.csv","text/csv")
    st.caption("Precision@K = relevant retrieved / K. Recall@K = relevant retrieved / all labelled relevant. MRR = mean reciprocal rank of the first relevant result.")

elif page=="▥  Corpus Explorer":
    hero("04","Explore the knowledge base.","Inspect corpus coverage, source distribution, categories and the underlying indexed text.")
    a,b,c=st.columns(3);a.metric("Passages",len(corpus));b.metric("Categories",corpus.category.nunique());c.metric("Sources",corpus.source.nunique())
    l,r=st.columns(2)
    with l: st.plotly_chart(px.bar(corpus.category.value_counts().rename_axis("Category").reset_index(name="Count"),x="Category",y="Count",template="plotly_dark",title="Documents by category"),use_container_width=True)
    with r: st.plotly_chart(px.pie(corpus.source.value_counts().rename_axis("Source").reset_index(name="Count"),names="Source",values="Count",template="plotly_dark",title="Corpus sources"),use_container_width=True)
    st.dataframe(corpus[["doc_id","title","category","source","page","text"]],hide_index=True,use_container_width=True)
    st.download_button("↓ Export corpus CSV",corpus.to_csv(index=False).encode(),"corpus_inventory.csv","text/csv")

else:
    hero("05","The science behind the search.","Problem 15 — Mini Semantic Search Comparison: TF-IDF vs Embeddings.")
    st.markdown("### Research question")
    st.write("How do lexical TF-IDF retrieval and sentence-embedding retrieval differ on the same document search task, especially for paraphrased queries?")
    st.markdown("### Architecture")
    st.code("Document corpus → TF-IDF vectors ─┐\nQuery → TF-IDF vector → cosine similarity → ranked results\n\nDocument corpus → Sentence embeddings ─┐\nQuery → Sentence embedding → cosine similarity → ranked results\n\nCompare top-3 → inspect paraphrases → evaluate P@K, R@K, MRR",language="text")
    a,b=st.columns(2)
    with a: st.markdown("**TF-IDF baseline**");st.write("Sparse word and phrase weighting. Interpretable matched terms, but dependent on lexical overlap.")
    with b: st.markdown("**Sentence embeddings**");st.write("Dense learned representations. Can connect related meanings despite different wording, but may still return irrelevant context.")
    st.markdown("### Limitations")
    st.write("- Model quality depends on training data and domain fit.")
    st.write("- Similarity scores are not probabilities and are not calibrated across methods.")
    st.write("- A small curated corpus limits generalization; relevance labels require human review.")
    st.write("- PDF extraction may be incomplete for scanned pages, tables and complex layouts.")
    st.markdown("### Reproducibility")
    st.write("Encoder: all-MiniLM-L6-v2 · TF-IDF: English stop words, unigrams and bigrams, sublinear term frequency · Similarity: cosine · UI: Streamlit · PDF parser: pypdf.")
