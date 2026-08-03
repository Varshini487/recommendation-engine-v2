import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Embedding, Flatten, Dense, Concatenate, Multiply

st.set_page_config(page_title="NCF Recommender", layout="wide")
st.title("🎯 Neural Collaborative Filtering Recommender")
st.caption("A runnable educational NCF demo with learned user and item embeddings")

@st.cache_data
def make_data(n_users=30, n_items=40):
    rng=np.random.default_rng(7)
    rows=[]
    for u in range(n_users):
        liked=rng.choice(n_items, size=8, replace=False)
        for i in liked: rows.append((u,int(i),1))
        negatives=[i for i in range(n_items) if i not in liked]
        for i in rng.choice(negatives,size=8,replace=False): rows.append((u,int(i),0))
    return pd.DataFrame(rows,columns=['user','item','label'])

@st.cache_resource
def train_model(n_users,n_items):
    data=make_data(n_users,n_items); users=data.user.values; items=data.item.values; y=data.label.values
    ui=Input(shape=(1,),name='user'); ii=Input(shape=(1,),name='item')
    ue=Flatten()(Embedding(n_users,16)(ui)); ie=Flatten()(Embedding(n_items,16)(ii))
    gmf=Multiply()([ue,ie]); mlp=Concatenate()([ue,ie]); mlp=Dense(32,activation='relu')(mlp); mlp=Dense(16,activation='relu')(mlp)
    out=Dense(1,activation='sigmoid')(Concatenate()([gmf,mlp]))
    model=Model([ui,ii],out); model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['AUC'])
    model.fit([users,items],y,epochs=12,batch_size=32,verbose=0,validation_split=.2)
    return model,data

model,data=train_model(30,40)
user=st.slider('Choose a user',0,29,0); k=st.slider('Recommendations',3,10,5)
seen=set(data[(data.user==user)&(data.label==1)].item)
candidates=[i for i in range(40) if i not in seen]
scores=model.predict([np.full(len(candidates),user),np.array(candidates)],verbose=0).ravel()
ranked=sorted(zip(candidates,scores),key=lambda x:x[1],reverse=True)[:k]
left,right=st.columns([2,1])
with left:
    st.subheader('Personalized ranking')
    st.dataframe(pd.DataFrame([{'rank':r+1,'item_id':i,'predicted_affinity':round(float(s),3)} for r,(i,s) in enumerate(ranked)]),use_container_width=True)
with right:
    st.metric('Training interactions',len(data)); st.metric('Items already liked',len(seen)); st.info('In production, log impressions and clicks, then retrain on time-based splits.')
