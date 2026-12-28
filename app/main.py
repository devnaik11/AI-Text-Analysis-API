from fastapi import FastAPI,HTTPException

from app.schemas import (
    TextRequest,
    ClassificationRequest,
    QuestionRequest
)

from app.models import (
    summarize_text,
    analyze_sentiment,
    classify_text,
    answer_question
)

app = FastAPI(
    title= "AI - Text - Analysis - API",
    description= "AI Text Analysis API using NLP and LLM",
    version= "1.0.0"
)

@app.get("/")
def home():

    return {
        "message " : "Welcome Ai Text Analysis using API.",
        "features " : [
            "Summarization",
            "Text Classification",
            "Sentiment Analysis",
            "Question & Answer"
        ]
    }

@app.post("/summarize")
def summarize(request : TextRequest):

    try:
        result = summarize_text(request.text)

        return{
            "task " : "summarization",
            "summary " : result
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@app.post("/sentiment")
def sentiment(request : TextRequest):

    try:
        result = analyze_sentiment(request.text)

        return {
            "task" : "sentiment_analysis",
            "result " : result
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@app.post("/classify")
def classification(request : ClassificationRequest):
    try:
        result = classify_text(
            request.text,
            request.candidate_labels
        )

        return {
            "task " : "text_classification",
            "result " : result
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@app.post("/qa")
def question_answering(request : QuestionRequest):
    try:
        result = answer_question(
            request.context,
            request.question
        )

        return{
            "task " : "question_answering",
            "result " : result
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )