from typing import List, Dict, Any, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

class BiomedicalEntity(BaseModel):
    name: str = Field(description="Name of the biomedical entity, e.g., EGFR, Pembrolizumab, Lung Cancer")
    category: str = Field(description="Entity type: GENE, PROTEIN, COMPOUND, DISEASE, SIDE_EFFECT, TRIAL")

class ExtractedGraphData(BaseModel):
    entities: List[BiomedicalEntity]
    relationships: List[Dict[str, str]] = Field(description="List of dicts with keys: source, relation, target")

class AgentState(TypedDict):
    query: str
    intent: str
    graph_context: List[str]
    vector_context: List[str]
    structured_data: Dict[str, Any]
    critique_passed: bool
    final_response: str
    sources: List[str]