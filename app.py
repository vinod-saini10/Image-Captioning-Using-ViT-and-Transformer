import streamlit as st,torch
from PIL import Image
from src import config as C
from src.data import transform
from src.inference import load_model
from src.decoding import generate
st.set_page_config(page_title="VizWiz Captioning",page_icon="🖼️")
st.title("ViT + Transformer Image Captioning")
st.caption("Greedy, Beam Search and Nucleus Sampling")
@st.cache_resource
def model_load():
    d=torch.device("cuda" if torch.cuda.is_available() else "cpu"); m,v=load_model(C.BEST_CHECKPOINT,d); return m,v,d
f=st.file_uploader("Upload image",type=["jpg","jpeg","png","webp"])
strategy=st.selectbox("Decoding strategy",["beam","greedy","nucleus"])
if f:
    im=Image.open(f).convert("RGB"); st.image(im,use_container_width=True)
    if st.button("Generate caption"):
        m,v,d=model_load(); x=transform()(im).unsqueeze(0).to(d)
        with torch.no_grad(): result=generate(m,m.encode_image(x),v,strategy,C.MAX_LENGTH,C.BEAM_WIDTH,C.LENGTH_PENALTY,C.TOP_P,C.TEMPERATURE)
        st.success(result)
