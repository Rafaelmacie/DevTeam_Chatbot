import os
from typing import TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

load_dotenv()


# Definição do Estado
class GraphState(TypedDict):
    pergunta: str
    categoria: str
    analise_especialista: str
    resposta_final: str


# Configuração do Modelo
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)


# 4. DEFINIÇÃO DOS NÓS (NODES)
# Estrutura Pydantic para forçar o Router a responder apenas com essas 3 palavras
class Roteador(BaseModel):
    categoria: Literal["frontend", "backend", "devops"] = Field(
        description="A categoria técnica da pergunta."
    )


def node_router(state: GraphState):
    """Nó 1: Classifica a pergunta."""
    print("--- [Nó Router] Classificando a pergunta... ---")

    # O with_structured_output obriga o LLM a retornar um objeto JSON
    llm_roteador = llm.with_structured_output(Roteador)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Você é um roteador técnico. Classifique a pergunta do usuário estritamente em uma das categorias: frontend, backend ou devops.",
            ),
            ("human", "{pergunta}"),
        ]
    )

    chain = prompt | llm_roteador
    resultado = chain.invoke({"pergunta": state["pergunta"]})

    return {"categoria": resultado.categoria}


def node_frontend(state: GraphState):
    """Nó 2 (Node A): Especialista Frontend."""
    print("--- Roteado para a equipe de Frontend ---")
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Você é um Engenheiro Frontend Sênior. Responda à dúvida com foco em design de interfaces, React e experiência do usuário.",
            ),
            ("human", "{pergunta}"),
        ]
    )
    resultado = (prompt | llm).invoke({"pergunta": state["pergunta"]})
    return {"analise_especialista": resultado.content}


def node_backend(state: GraphState):
    """Nó 3 (Node B): Especialista Backend."""
    print("--- Roteado para a equipe de Backend ---")
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Você é um Engenheiro Backend Sênior. Responda à dúvida com foco em arquitetura de APIs, Clean Code, Node.js e banco de dados.",
            ),
            ("human", "{pergunta}"),
        ]
    )
    resultado = (prompt | llm).invoke({"pergunta": state["pergunta"]})
    return {"analise_especialista": resultado.content}


def node_devops(state: GraphState):
    """Nó 4 (Node C): Especialista DevOps."""
    print("--- Roteado para a equipe de DevOps ---")
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Você é um Engenheiro DevOps. Responda à dúvida com foco em infraestrutura, Docker, containers e CI/CD.",
            ),
            ("human", "{pergunta}"),
        ]
    )
    resultado = (prompt | llm).invoke({"pergunta": state["pergunta"]})
    return {"analise_especialista": resultado.content}


def node_answer(state: GraphState):
    """Nó 5: Sintetiza a resposta final."""
    print("--- [Nó Answer] Montando a resposta final ao usuário... ---")
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Você é o Tech Lead da equipe. Pegue a análise do seu especialista e apresente-a ao usuário de forma amigável e clara.",
            ),
            (
                "human",
                "Categoria identificada: {categoria}\n\nAnálise do Especialista:\n{analise_especialista}",
            ),
        ]
    )
    resultado = (prompt | llm).invoke(
        {
            "categoria": state["categoria"],
            "analise_especialista": state["analise_especialista"],
        }
    )
    return {"resposta_final": resultado.content}


# DEFINIÇÃO DA CONDIÇÂO
def route_to_specialist(state: GraphState):
    """Lê a categoria no estado e decide o próximo nó."""
    return state["categoria"]


# CONSTRUINDO O GRAFO
builder = StateGraph(GraphState)

# Adicionando os 5 nós exigidos
builder.add_node("router", node_router)
builder.add_node("node_frontend", node_frontend)
builder.add_node("node_backend", node_backend)
builder.add_node("node_devops", node_devops)
builder.add_node("answer", node_answer)

# Desenhando o fluxo (Início -> Router)
builder.add_edge(START, "router")

# A Condicional (Router -> Node A, B ou C)
builder.add_conditional_edges(
    "router",
    route_to_specialist,
    {"frontend": "node_frontend", "backend": "node_backend", "devops": "node_devops"},
)

# Direcionando os especialistas para o nó de resposta (Node A, B, C -> Answer)
builder.add_edge("node_frontend", "answer")
builder.add_edge("node_backend", "answer")
builder.add_edge("node_devops", "answer")

# Finalizando (Answer -> Fim)
builder.add_edge("answer", END)

# Compila o grafo
grafo = builder.compile()

# EXECUÇÃO
if __name__ == "__main__":
    print(
        "Bem-vindo ao Tech Lead Router! Faça uma pergunta sobre desenvolvimento (ou digite 'sair')."
    )

    while True:
        pergunta = input("\n> ")
        if pergunta.lower() in ["sair", "encerrar", '0', 'parar', 'tchau']:
            break

        if not pergunta.strip():
            continue

        try:
            # Iniciamos o grafo passando apenas a pergunta inicial no estado
            estado_inicial = {"pergunta": pergunta}

            # O invoke percorre todo o fluxo construído e retorna o estado final
            resultado_final = grafo.invoke(estado_inicial)

            print(f"\n--- Resposta Final ---")
            print(resultado_final["resposta_final"])
            print("-" * 50)

        except Exception as e:
            print(f"Erro ao processar: {e}")
