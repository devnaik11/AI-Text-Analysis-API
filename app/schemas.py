from pydantic import BaseModel,Field

class TextRequest(BaseModel):

    text : str = Field(
        min_length=10,
        max_length=10000
    )

class ClassificationRequest(BaseModel):

    text : str = Field(
        min_length=10,
        max_length=10000
    )

    candidate_labels : list[str] = Field(
        min_length=2,
        max_length=10
    )

class QuestionRequest(BaseModel):

    context: str = Field(
        min_length=10,
        max_length=10000
    )

    question: str = Field(
        min_length=3,
        max_length=500
    )