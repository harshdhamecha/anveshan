"""Typed settings for Anveshan.

Loads configs/default.yaml and .env into a single Pydantic settings object.
Stub only: the classes mirror the YAML structure; loading logic is not implemented yet.
"""

from pydantic import BaseModel
from pydantic_settings import BaseSettings


class PathsSettings(BaseModel):
    pass


class VllmSettings(BaseModel):
    pass


class ModelSettings(BaseModel):
    pass


class ModelsSettings(BaseModel):
    pass


class IndexingSettings(BaseModel):
    pass


class AgentSettings(BaseModel):
    pass


class EvalSettings(BaseModel):
    pass


class Settings(BaseSettings):
    pass
