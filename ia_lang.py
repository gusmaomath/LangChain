import os
import pandas as pd
import re
from typing import List, Optional

# Bibliotecas do LangChain
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.embeddings import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.chat_models import ChatOllama
from langchain_classic.chains.retrieval_qa import RetrievalQA


class AnalisadorDocumentos:
    def __init__(self, model_name="llama3", embedding_model="nomic-embed-text"):
        print("--- Inicializando Modelos ---")
        self.llm = ChatOllama(model=model_name)
        self.embeddings = OllamaEmbeddings(model=embedding_model)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        self.vector_store = None

    def _otimizar_texto_pdf(self, text: str) -> str:
        """Limpa ruídos comuns de PDFs como quebras de linha no meio de frases."""
        # Substitui quebras de linha por espaço
        text = text.replace('\n', ' ')
        # Remove múltiplos espaços em branco
        text = re.sub(' +', ' ', text)
        return text

    def _processar_csv(self, file_path: str, colunas_interesse: Optional[List[str]]) -> List[Document]:
        """Lê CSV e transforma linhas em frases narrativas baseadas nas colunas escolhidas."""
        try:
            df = pd.read_csv(file_path)
            
            # Se o usuário não definir colunas, usa todas. Se definir, filtra.
            if colunas_interesse:
                # Verifica se as colunas existem para evitar erro
                cols_existentes = [c for c in colunas_interesse if c in df.columns]
                if not cols_existentes:
                    print(f"Aviso: Nenhuma das colunas solicitadas existe em {file_path}. Usando todas.")
                else:
                    df = df[cols_existentes]

            docs = []
            for index, row in df.iterrows():
                # CRUCIAL: Transforma a linha em texto semântico: "Coluna A: Valor, Coluna B: Valor"
                conteudo = "; ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
                
                # Adiciona metadados para saber de onde veio a linha
                metadata = {"source": file_path, "row": index}
                docs.append(Document(page_content=conteudo, metadata=metadata))
            
            return docs
        except Exception as e:
            print(f"Erro ao processar CSV {file_path}: {e}")
            return []

    def _processar_pdf(self, file_path: str) -> List[Document]:
        """Lê PDF, limpa o texto e quebra em chunks."""
        try:
            loader = PyPDFLoader(file_path)
            raw_docs = loader.load()
            
            # Limpeza do texto
            for doc in raw_docs:
                doc.page_content = self._otimizar_texto_pdf(doc.page_content)
            
            # Quebra o texto limpo em pedaços menores
            return self.text_splitter.split_documents(raw_docs)
        except Exception as e:
            print(f"Erro ao processar PDF {file_path}: {e}")
            return []

    def carregar_arquivos(self, arquivos: List[str], colunas_csv: List[str] = None):
        """Recebe uma lista de caminhos (PDF e CSV misturados) e processa todos."""
        todos_documentos = []
        
        print(f"--- Processando {len(arquivos)} arquivos ---")
        
        for arquivo in arquivos:
            ext = os.path.splitext(arquivo)[1].lower()
            
            if ext == '.pdf':
                print(f"Lendo PDF: {arquivo}...")
                docs = self._processar_pdf(arquivo)
                todos_documentos.extend(docs)
                
            elif ext in ['.csv', '.txt']: # Pode adicionar .xlsx aqui trocando o read_csv por read_excel
                print(f"Lendo CSV: {arquivo} (Focando colunas: {colunas_csv})...")
                docs = self._processar_csv(arquivo, colunas_csv)
                todos_documentos.extend(docs)
            
            else:
                print(f"Formato não suportado ignorado: {arquivo}")

        print(f"Total de fragmentos gerados: {len(todos_documentos)}")
        print("--- Criando Banco Vetorial (Isso pode demorar um pouco) ---")
        
        # Cria o banco de dados em memória
        self.vector_store = Chroma.from_documents(
            documents=todos_documentos,
            embedding=self.embeddings
        )
        print("--- Banco de Dados Pronto ---")

    def perguntar(self, query: str):
        if not self.vector_store:
            return "Erro: Nenhum arquivo carregado. Use carregar_arquivos() primeiro."
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 5}), # Busca os top 5 trechos mais relevantes
            return_source_documents=True
        )
        
        resposta = qa_chain.invoke({"query": query})
        return resposta['result']

# --- EXECUÇÃO ---

if __name__ == "__main__":
    # 1. Instancia o sistema
    bot = AnalisadorDocumentos(model_name="llama3")

    # 2. Define seus arquivos (Coloque seus arquivos na mesma pasta ou passe o caminho completo)
    # Exemplo: um relatório financeiro em PDF e uma base de vendas em CSV
    meus_arquivos = ["contrato.pdf", "dados_vendas.csv"] 
    
    # 3. Define quais colunas do CSV são importantes (para otimizar o contexto)
    colunas_importantes = ["Produto", "Valor", "Data_Venda", "Cliente"]

    # 4. Carrega tudo junto
    # Nota: Se os arquivos não existirem, o código vai avisar e continuar
    bot.carregar_arquivos(meus_arquivos, colunas_csv=colunas_importantes)

    # 5. Loop de interação (Interface simples no terminal)
    print("\n--- Sistema Pronto. Digite 'sair' para encerrar. ---")
    while True:
        pergunta = input("\nSua pergunta: ")
        if pergunta.lower() in ['sair', 'exit']:
            break
        
        resposta = bot.perguntar(pergunta)
        print(f"\nOllama: {resposta}")