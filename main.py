import pandas as pd 
import numpy as np
import gradio as gr
from langchain_core.documents import Document
import faiss
import re 
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")

books = pd.read_csv("dataset/books_with_emotion.csv")

books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"
books["large_thumbnail"] = np.where(books["large_thumbnail"].isna(),"cover-not-found.jpg",books["large_thumbnail"])




documents = []

# make Embediing for Vector search 

with open("tagged_description.txt", "rb") as f:
    for line in f:
        line = line.decode("utf-8", errors="ignore").strip()
        if not line:
            continue

        # split only on FIRST space
        book_id, text = line.split(" ", 1)

        documents.append(
            Document(
                page_content=text,
                metadata={"book_id": book_id}
            )
        )

texts = [doc.page_content for doc in documents]
book_ids = [doc.metadata["book_id"] for doc in documents]

# Generate embeddings
embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)  # Inner Product = cosine similarity
index.add(embeddings)


# first we convert our query to embedding then do cosine similarity get top 50 and then take out  isbn13 number from the result 

def retrieve_semantic_recommendations(
    query: str,
    category: str = None,
    tone: str =None,
    initial_top_k: int = 50,
    final_top_k:int =16,
) -> pd.DataFrame:
    query_emb=model.encode([query],convert_to_numpy=True,normalize_embeddings=True)
    scores,idxs =index.search(query_emb,initial_top_k)
    book_list = []
    for idx, score in zip(idxs[0], scores[0]):
        
        idx = re.sub(r"^\D+", "", book_ids[idx])
        book_list += [int(idx)]
    books_recs= books[books["isbn13"].isin(book_list)].head(final_top_k)
    if category != "ALL":
        books_recs = books_recs[books_recs["simple_categories"] == category].head(final_top_k)
    else:
        books_recs = books_recs.head(final_top_k)
    
    if tone == "Happy":
        books_recs.sort_value(by="joy",ascending=False,inplace =True)
    elif tone == "Surprising":
        books_recs.sort_values(by="surprise", ascending=False, inplace=True)
    elif tone == "Angry":
        books_recs.sort_values(by="anger", ascending=False, inplace=True)
    elif tone == "Suspenseful":
        books_recs.sort_values(by="fear", ascending=False, inplace=True)
    elif tone == "Sad":
        books_recs.sort_values(by="sadness", ascending=False, inplace=True)

    return books_recs


def recommend_books(
    query:str,
    category:str,
    tone:str
):
    recommendations =  retrieve_semantic_recommendations(query,category,tone)
    results = []
    for _, row in recommendations.iterrows():
        description = row["description"]
        trunc_des_split =  description.split()
        truncated_descri = " ".join(trunc_des_split[:30])+ "..."

        author_split =  row["authors"].split(";")
        if len(author_split)==2:
            author_str = F"{author_split[0]} and {author_split[1]}"
        elif len(author_split)>2:
            author_str = f"{',',join(author_split[:-1])} and {author_split[-1]}"

        else:
            author_str = row["authors"]

        caption = f"{row['title']} by {author_str}: {truncated_descri}"
        results.append((row["thumbnail"],caption))
    return results

categories = ["ALL"] + sorted(books["simple_categories"].unique())
tones = ["All"] + ["Happy", "Surprising", "Angry", "Suspenseful", "Sad"]


with gr.Blocks() as dashboard:
    gr.Markdown("# semantic Book recommender")

    with gr.Row():
        user_query = gr.Textbox(label = "please enter a descriprion of a book:", placeholder = "e.g. books for children")
        category_dropdown = gr.Dropdown(choices = categories, label ="select a category:", value = "ALL")
        tone_dropdown = gr.Dropdown(choices = tones,label ="Selecta emontional tone",value="ALL")
        submit_button=gr.Button("Find Recommendation") 

    gr.Markdown("## Recommendation")
    output =  gr.Gallery(label = "recommended Book", columns =8 ,rows=2)
    submit_button.click(fn = recommend_books,
    inputs = [user_query,category_dropdown,tone_dropdown],
    outputs = output)



if __name__ == "__main__":
    dashboard.launch(theme=gr.themes.Glass())
