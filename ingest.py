import os #(Connects your script to the operating system, allowing you to create folders, look up file paths
#and safely read environment variables (like API keys))

import pickle #(Saves your Python objects (like dictionaries, lists, or processed text chunks) directly to your hard drive 
#as binary files so you can reload them instantly later.)

import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer #(Loads pre-trained AI models that convert your text chunks (e.g., product descriptions, sales data) into numerical lists
#called embeddings that capture semantic meaning.)

import faiss  #( A highly optimized library created by Facebook AI Research that stores your text embeddings and performs ultra-fast similarity searches 
#to find the most relevant context when a user asks a question.)

#load dataset
from utils.data_loader import load_dataset
df=load_dataset("data/sales.csv")

#document creatation
document=[]

for _, row in df.iterrows(): # loop goes through the rows one by one from last to first
    text=f"""

Order Date: {row['Order Date']}
Ship Mode: {row['Ship Mode']}
Segment: {row['Segment']}
State: {row['State']}
Region: {row['Region']}
Category: {row['Category']}
Sub Category: {row['Sub-Category']}
Sales: {row['Sales']}
Quantity: {row['Quantity']}
Discount: {row['Discount']}
Profit: {row['Profit']}
"""
    document.append(text)

print("Number of documents :",len(document))
print(document[0])

#Embeddings
model=SentenceTransformer("all-MiniLM-L6-v2")
embedding = model.encode(document)
print("number of Document :",len(document))
print("Embedding shape :",embedding.shape)

#FAISS
index=faiss.IndexFlatL2(384)
index.add(embedding.astype("float32"))

print("Index :",index.ntotal)
#Then we'll save both the index and the documents so we can use them later without recomputing embeddings every time.
os.makedirs("vector_store", exist_ok=True)
faiss.write_index(index, "vector_store/sales.index")

with open("vector_store/sales_chunks.pkl", "wb") as f:
    pickle.dump(document, f)

print("Vector stored successfully.....")








