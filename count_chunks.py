from app.vector_store import FAISSVectorStore

store = FAISSVectorStore()
store.load("data/index")

print(f"Total chunks stored: {len(store.chunks)}")


print("muslim but first rag specialist")
