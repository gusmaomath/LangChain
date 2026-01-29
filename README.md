# Analisador de Documentos (PDF/CSV) com LangChain + Ollama

Documentação detalhada para o script [ia_lang.py](ia_lang.py). Este projeto cria um pipeline de RAG (Retrieval-Augmented Generation) local para consultar PDFs e CSVs com modelos do Ollama.

## Sumário
- [Visão geral](#visão-geral)
- [Arquitetura e fluxo](#arquitetura-e-fluxo)
- [Requisitos](#requisitos)
- [Instalação passo a passo](#instalação-passo-a-passo)
- [Configuração de modelos](#configuração-de-modelos)
- [Estrutura do código](#estrutura-do-código)
- [Como usar (passo a passo)](#como-usar-passo-a-passo)
- [Formato dos arquivos](#formato-dos-arquivos)
- [Casos de uso recomendados](#casos-de-uso-recomendados)
- [Melhores casos para teste](#melhores-casos-para-teste)
- [Boas práticas de qualidade](#boas-práticas-de-qualidade)
- [Ajustes e personalização](#ajustes-e-personalização)
- [Limitações conhecidas](#limitações-conhecidas)
- [Solução de problemas](#solução-de-problemas)
- [FAQ](#faq)
- [Licença](#licença)

## Visão geral
O script lê PDFs e CSVs, limpa e quebra o texto em chunks, gera embeddings com o Ollama, indexa em um banco vetorial Chroma e responde perguntas usando um modelo LLM local via LangChain.

Fluxo geral:
1. Carregar documentos.
2. Limpar e normalizar texto (especialmente de PDF).
3. Fragmentar o texto em chunks.
4. Gerar embeddings localmente.
5. Indexar no Chroma em memória.
6. Recuperar trechos relevantes e responder com `RetrievalQA`.

## Arquitetura e fluxo
- **Loader**: `PyPDFLoader` para PDFs.
- **Pré-processamento**: limpeza de texto e transformação de linhas do CSV em frases narrativas.
- **Splitter**: `RecursiveCharacterTextSplitter` com `chunk_size=1000` e `chunk_overlap=200`.
- **Embeddings**: `OllamaEmbeddings`.
- **Vector Store**: `Chroma` em memória.
- **LLM**: `ChatOllama`.
- **Orquestração**: `RetrievalQA` com top-$k=5$ trechos.

## Requisitos
- **Python**: 3.10+ (recomendado 3.11)
- **Ollama** instalado e rodando localmente
- Sistema operacional: Windows, macOS ou Linux

## Instalação passo a passo
### 1) Criar ambiente virtual (opcional, recomendado)
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2) Instalar dependências
```bash
pip install pandas langchain langchain-community langchain-core langchain-text-splitters langchain-chroma chromadb pypdf
```

### 3) Instalar e verificar o Ollama
Baixe e instale em https://ollama.com.

Verificação rápida:
```bash
ollama list
```

Se o comando retornar uma lista (mesmo vazia), o serviço está ativo.

## Configuração de modelos
O script usa por padrão:
- **LLM**: `llama3`
- **Embeddings**: `nomic-embed-text`

Baixe os modelos necessários:
```bash
ollama pull llama3
ollama pull nomic-embed-text
```

Para trocar modelos:
- No construtor `AnalisadorDocumentos(model_name="...")`
- Ou altere `embedding_model` no mesmo construtor

## Estrutura do código
Arquivo principal: [ia_lang.py](ia_lang.py)

Classe principal: `AnalisadorDocumentos`
- `__init__(model_name="llama3", embedding_model="nomic-embed-text")`
   - Configura LLM, embeddings e splitter.
- `_otimizar_texto_pdf(text)`
   - Remove quebras de linha e espaços duplicados.
- `_processar_csv(file_path, colunas_interesse)`
   - Lê o CSV e transforma cada linha em texto semântico.
   - Inclui metadados (`source`, `row`).
- `_processar_pdf(file_path)`
   - Carrega PDF, limpa texto e divide em chunks.
- `carregar_arquivos(arquivos, colunas_csv=None)`
   - Processa PDFs e CSVs e cria o banco vetorial em memória.
- `perguntar(query)`
   - Busca top-$k=5$ trechos e retorna a resposta final.

## Como usar (passo a passo)
### 1) Coloque seus arquivos
Use arquivos na mesma pasta do script ou caminhos completos. Exemplo:
- contrato.pdf
- dados_vendas.csv

### 2) Ajuste os parâmetros no bloco de execução
Edite a lista `meus_arquivos` e `colunas_importantes` no final do arquivo [ia_lang.py](ia_lang.py).

### 3) Execute o script
```bash
python ia_lang.py
```

### 4) Interaja no terminal
O programa abre um loop com perguntas. Digite `sair` para finalizar.

### Exemplo de uso
```text
Sua pergunta: Quais são as cláusulas de rescisão do contrato?
Ollama: ...

Sua pergunta: Qual foi o total de vendas do Produto X em 2023?
Ollama: ...
```

## Formato dos arquivos
### PDF
- Preferência por PDFs com texto selecionável (não apenas imagem).
- PDFs escaneados devem ter OCR para boa qualidade.

### CSV
- O script usa `pandas.read_csv`.
- As colunas são convertidas em texto semântico do tipo:
   - `Coluna A: Valor; Coluna B: Valor`
- Para melhor precisão, informe apenas colunas relevantes.

Exemplo de CSV:
```text
Produto,Valor,Data_Venda,Cliente
Notebook,3500,2023-10-12,Empresa A
Mouse,80,2023-10-13,Empresa B
```

## Casos de uso recomendados
- Consulta semântica em contratos e relatórios PDF.
- Perguntas sobre colunas específicas em CSVs (vendas, estoque, clientes).
- Auditoria rápida de documentos combinando diferentes fontes.
- FAQ interno baseado em documentos corporativos.

## Melhores casos para teste
Use dados que representem o cenário real.

1. **Contrato + Tabela de vendas**
    - Perguntas sobre cláusulas legais e métricas de vendas.
2. **Relatório técnico + Planilha de métricas**
    - Perguntas sobre metodologias e resultados.
3. **Manual PDF + CSV de tickets**
    - Perguntas sobre procedimentos e incidentes frequentes.

Perguntas sugeridas:
- "Resuma as principais obrigações das partes."
- "Quais produtos tiveram maior receita no último trimestre?"
- "Qual é o prazo de vigência do contrato?"
- "Liste as datas de venda do cliente X."

## Boas práticas de qualidade
- **Defina colunas relevantes** para CSV (melhora precisão e reduz ruído).
- **PDFs com OCR** oferecem resultados mais consistentes.
- **Ajuste `chunk_size` e `chunk_overlap`** para textos muito técnicos.
- **Divida PDFs grandes** por seção quando possível.
- **Evite CSVs com campos irrelevantes** (ex.: logs com muitas colunas).

## Ajustes e personalização
- **Top-$k$ de recuperação**: altere `search_kwargs={"k": 5}`.
- **Tamanho de chunks**: ajuste `chunk_size` e `chunk_overlap` no splitter.
- **Modelos**: troque `model_name` e `embedding_model`.
- **Formato adicional**: para XLSX, adapte `_processar_csv` para `read_excel`.

## Limitações conhecidas
- O banco vetorial é **em memória** (não persiste entre execuções).
- PDFs com **texto embutido ruim** podem gerar baixa qualidade.
- CSVs com muitos campos podem gerar contexto excessivo.
- O script não expõe fontes no output final (apenas a resposta).

## Solução de problemas
### 1) "Erro: Nenhum arquivo carregado"
Garanta que `carregar_arquivos()` foi chamado antes de `perguntar()`.

### 2) "Formato não suportado"
O script aceita `.pdf` e `.csv`. Outros formatos são ignorados.

### 3) Respostas genéricas ou imprecisas
- Defina colunas CSV mais específicas.
- Verifique se os arquivos foram lidos corretamente.
- Teste outro modelo do Ollama.
- Reduza `chunk_size` para aumentar granularidade.

### 4) Lentidão no carregamento
- Reduza o número de arquivos ou o tamanho dos PDFs.
- Use PDFs menores ou seções filtradas.
- Aumente a memória disponível para o Python.

### 5) Erros ao ler PDF
- Verifique se o arquivo não está corrompido.
- Teste abrir o PDF em outro leitor.
- Garanta que o PDF tem texto selecionável.

## FAQ
**Posso usar XLSX?**
Não diretamente. É necessário adaptar `_processar_csv` para `read_excel`.

**Posso persistir o Chroma no disco?**
Sim, mas o script atual cria tudo em memória. É possível adicionar `persist_directory`.

**Posso trocar o LLM?**
Sim. Basta alterar `model_name` no construtor.

**Posso retornar as fontes usadas?**
O chain retorna `source_documents`, mas o script atual não imprime isso. É possível ajustar o método `perguntar()`.

## Licença
Defina a licença conforme o objetivo do projeto. Para uso pessoal, pode ser omitido.
