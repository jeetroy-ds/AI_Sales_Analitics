import faiss
import pickle
from sentence_transformers import SentenceTransformer

#model
model=SentenceTransformer("all-MiniLM-L6-v2")

#index
index=faiss.read_index("vector_store/sales.index")

with open("vector_store/sales_chunks.pkl", "rb") as f:

    document=pickle.load(f)

print("Total Vector :",index.ntotal)
print("Total document :",len(document))

#single query
#query="Which category has the highest profit?"

#function for multiple query
def retrieve(query,k=3):

    query_embedding=model.encode([query])
    query_embedding=query_embedding.astype("float32")
    print("Query Embedding shape :",query_embedding.shape)


    distance,indices=index.search(query_embedding,k)
    print("Distance :",distance)
    print("Indices :",indices)

    result=[]
    for id in indices[0]:
        result.append(document[id])

    return result

if __name__=="__main__":
    context=retrieve("which category has the highest sale?")
    for doc in context:
        print(doc)

        


