from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import re

app = FastAPI(title="GraphRAG Pipeline")

# -------------------------------
# Models
# -------------------------------

class ExtractRequest(BaseModel):
    chunk_id: str
    text: str


class GraphEntity(BaseModel):
    name: str
    type: str


class GraphRelationship(BaseModel):
    source: str
    target: str
    relation: str


class Graph(BaseModel):
    entities: List[GraphEntity]
    relationships: List[GraphRelationship]


class QueryRequest(BaseModel):
    question: str
    graph: Graph


class CommunityRequest(BaseModel):
    community_id: str
    entities: List[str]
    relationships: List[GraphRelationship]


# -------------------------------
# Helper
# -------------------------------

ENTITY_TYPES = {
    "OpenAI": "Organization",
    "Google": "Organization",
    "Microsoft": "Organization",
    "Meta": "Organization",
    "LangChain": "Framework",
    "LlamaIndex": "Framework",
    "FAISS": "Framework",
    "ChromaDB": "Framework",
    "Qdrant": "Framework",
    "Python": "Product",
    "Harrison Chase": "Person",
}


def detect_entities(text):
    entities = []

    for name, etype in ENTITY_TYPES.items():
        if name.lower() in text.lower():
            entities.append({
                "name": name,
                "type": etype
            })

    return entities


def detect_relationships(text):

    rels = []

    patterns = [

        (r"(.+?) was created by (.+)", "CREATED"),
        (r"(.+?) was founded by (.+)", "FOUNDED"),
        (r"(.+?) was developed by (.+)", "DEVELOPED"),
        (r"(.+?) integrates with (.+)", "INTEGRATED_INTO"),
        (r"(.+?) authored by (.+)", "AUTHORED"),
        (r"(.+?) hired (.+)", "HIRED"),

    ]

    for pattern, relation in patterns:

        m = re.search(pattern, text, re.I)

        if m:

            target = m.group(1).strip(" .")
            source = m.group(2).strip(" .")

            rels.append({
                "source": source,
                "target": target,
                "relation": relation
            })

    return rels


# -------------------------------
# Endpoint 1
# -------------------------------

@app.post("/extract-graph")
def extract_graph(req: ExtractRequest):

    entities = detect_entities(req.text)

    relationships = detect_relationships(req.text)

    return {
        "entities": entities,
        "relationships": relationships
    }


# -------------------------------
# Endpoint 2
# -------------------------------

@app.post("/graph-query")
def graph_query(req: QueryRequest):

    graph = req.graph

    # Build adjacency

    adj = {}

    for r in graph.relationships:

        adj.setdefault(r.source, []).append(r.target)
        adj.setdefault(r.target, []).append(r.source)

    # Simple BFS

    question = req.question.lower()

    start = None

    for e in graph.entities:
        if e.name.lower() in question:
            start = e.name
            break

    if start is None and graph.entities:
        start = graph.entities[0].name

    from collections import deque

    q = deque([[start]])

    visited = {start}

    best = [start]

    while q:

        path = q.popleft()

        node = path[-1]

        best = path

        for nxt in adj.get(node, []):

            if nxt not in visited:

                visited.add(nxt)

                q.append(path + [nxt])

    answer = best[-1]

    return {
        "answer": answer,
        "reasoning_path": best,
        "hops": max(len(best)-1, 0)
    }


# -------------------------------
# Endpoint 3
# -------------------------------

@app.post("/community-summary")
def community_summary(req: CommunityRequest):

    entity_names = ", ".join(req.entities)

    summary = f"This community contains {entity_names}."

    if req.relationships:

        rel_text = []

        for r in req.relationships:

            rel_text.append(
                f"{r.source} {r.relation.lower()} {r.target}"
            )

        summary += " Relationships: " + "; ".join(rel_text) + "."

    return {
        "community_id": req.community_id,
        "summary": summary
    }


@app.get("/")
def root():
    return {"status": "ok"}