import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
import os
import io

load_dotenv()


@st.cache_resource
def create_vector_store(file_bytes):
    print("**** Read given PDF file")
    pdf_reader = PdfReader(io.BytesIO(file_bytes))

    text = ""

    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    print("**** split into chunk")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(text)

    # This code is the actual Vector DB creation:
    # This does internally:
    # chunks
    #     ↓
    # create embeddings for all chunks
    #     ↓
    # store vectors in FAISS
    #     ↓
    # keep mapping back to original chunk text
    print("**** Start embedding")
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_texts(
        texts=chunks,
        embedding=embeddings
    )
    print("**** Completed embedding and stored in Vevtor DB")
    return vector_store, chunks, text


st.set_page_config(page_title="PDF Chatbot RAG", page_icon="📄")

st.title("📄 PDF Chatbot using RAG")
st.write("Upload a PDF and ask questions about it.")

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OPENAI_API_KEY not found in .env file")
    st.stop()

client = OpenAI(api_key=api_key)

SYSTEM_PROMPT = """
You are a PDF assistant.

Rules:
1. Answer only using the provided PDF context.
2. If answer is not found in the context, say: "I could not find this in the PDF."
3. Use simple English.
4. Keep the answer short and clear.
"""

# Sidebar settings
with st.sidebar:
    st.header("⚙️ Settings")

    model_name = st.selectbox(
        "Model",
        ["gpt-4o-mini","gpt-5-mini"],
        index=0
    )

    max_tokens = st.slider(
        "Max response tokens",
        min_value=100,
        max_value=800,
        value=300,
        step=50
    )

    memory_count = st.slider(
        "Messages sent to LLM",
        min_value=2,
        max_value=20,
        value=4,
        step=2
    )

    temperature = st.slider(
        "Creativity",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1
    )

    max_chunk_count = st.slider(
        "chunk_count",
        min_value=1,
        max_value=10,
        value=4,
        step=1
    )

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()


#upload pdf
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    print("Proecss PDF file")
    file_bytes = uploaded_file.getvalue()
    vector_store, chunks, text = create_vector_store(file_bytes)
    print("PDF uploaded successfully!")
    st.success("PDF uploaded successfully!")
    st.write(f"File name: {uploaded_file.name}")

    if not text.strip():
        st.error("No text found in this PDF. It may be a scanned PDF.")
        st.stop()

    # display data in app
    with st.expander("Debug - Extracted Text"):
        print("*** Debug - Extracted Text")
        st.subheader("Extracted Text Preview")
        st.write(text[:1000])

    st.subheader("Text Chunks")
    st.write(f"Total chunks created: {len(chunks)}")
  

    # Initialize memory
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display full UI history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
          st.write(message["content"])

    # Retrieve Relevant Chunks
    question = st.chat_input("Ask a question about the PDF")

    if question:
       with st.chat_message("user"):
            st.write(question)

       rewrite_messages = [
         {
          "role": "system",
                "content": """
            You rewrite follow-up questions into standalone search questions.

        Rules:
        1. Do not answer the question.
        2. Do not list technologies, tools, or details.
        3. Only rewrite the user's latest question.
        4. Use chat history only to resolve references like first one, second one, it, this project, that project.
        5. Return one short question only.

        Example:
        User: What technologies were used in that project?
            Rewritten: What technologies were used in the Titanic Survival Prediction project?
        """
        }
        ]

       recent_messages = st.session_state.messages[-memory_count:]

       for msg in recent_messages:
        rewrite_messages.append({
        "role": msg["role"],
        "content": msg["content"]
         })

       rewrite_messages.append({
         "role": "user",
         "content": question
            })

       rewrite_response = client.chat.completions.create(
         model=model_name,
         messages=rewrite_messages,
         max_tokens=100,
         temperature=0
         )

       search_question = rewrite_response.choices[0].message.content
       print("search_question:",search_question)
       print("question:",question)
       with st.expander("Debug - Rewritten Question"):
            st.write(search_question)
       docs_with_scores = vector_store.similarity_search_with_score(
           search_question,
           k=max_chunk_count
       )
        #  Below code is to display the retreived chunks which is similar to question
       with st.expander("Debug - Retrieved Chunks"): 
        st.subheader("Retrieved Chunks")
        for i, (doc,score) in enumerate(docs_with_scores):
            st.write( f"Result {i+1} | Distance: {score:.4f}")
            st.write(doc.page_content)



       # 7. Convert retrieved docs into plain text context
       context = "\n\n".join([doc.page_content for (doc,score) in docs_with_scores])

       user_prompt = f"""
        Answer the current question using the PDF context and recent chat history.

        If the user asks for a list of projects, return only project names.
        Do not include project details unless the user asks "explain", "details", "tell me more", or "describe".

        If the user asks "first one", "second one", or "that project",
        use recent chat history to understand what they mean.

        PDF Context:
        {context}

        Question:
        {question}
        """

        #    add system prompt
       messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    #    get previous chat hostory 
       recent_messages = st.session_state.messages[-memory_count:]

    #    append the previous chat history 
       for msg in recent_messages:
            messages.append({
             "role": msg["role"],
                "content": msg["content"]
            })

    #    append the lastest user question
       messages.append({
         "role": "user",
         "content": user_prompt
        })

        # 8. Generate answer
       st.subheader("Answer")

       with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            # uses retrieved context to generate answer
            try:
                stream = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stream=True,
                )

                for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        full_response += delta
                        message_placeholder.write(full_response)
                
                st.session_state.messages.append({
                    "role": "user",
                        "content": question
                    })

                st.session_state.messages.append({
                 "role": "assistant",
                 "content": full_response
                })

                st.subheader("Sources Used")
                for i, (doc, score) in enumerate(docs_with_scores[:2]):
                    with st.expander(
                        f"Source {i+1} | Distance: {score:.4f}"):
                         st.write(doc.page_content)

            except Exception as e:
                st.error(f"Error: {e}")


    print("***iterstion completed***")

       