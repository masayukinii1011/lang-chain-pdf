from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain

def qa_agent(openai_api_key,file,memory,question):
  model = ChatOpenAI(model="gpt-4o-mini", temperature=1, api_key=openai_api_key)

  file_content = file.read()
  temp_file_path = "temp.pdf"
  with open(temp_file_path, "wb") as f:
    f.write(file_content)

  loader = PyPDFLoader(temp_file_path)
  docs = loader.load()

  # 1つのチャンク最大1000トークン。前後50トークン重複。
  text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50,separators = ["\n","。", "！", "？", "、", " ", ""])
  text = text_splitter.split_documents(docs)
  
  # text をベクトル化する、埋め込みモデル。
  embedding_model = OpenAIEmbeddings(openai_api_key=openai_api_key)
  # FAISS（Facebook AI Similarity Search）ベクトル検索エンジンに、 text をベクトルとして埋め込んで登録
  db = FAISS.from_documents(text, embedding_model)
  # Retriever（検索インターフェース）。質問を投げると、関係ありそうな文書を返すオブジェクト
  retriever = db.as_retriever()
  # LLM ベクトル検索 メモリ を組み合わせた会話型質問応答チェーン
  qa = ConversationalRetrievalChain.from_llm(llm=model, retriever=retriever,memory=memory)
  response = qa.invoke({"chat_history": memory, "question": question})
  return response
