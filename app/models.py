from functools import lru_cache

import torch
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForQuestionAnswering
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

@lru_cache(maxsize=1)
def get_summarizer():

    model_name = "t5-small"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    model.to(DEVICE)
    model.eval()

    return tokenizer, model

def summarize_text(text):

    tokenizer, model = get_summarizer()

    input_text = "summarize: " + text

    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            num_beams=4,
            do_sample=False
        )

    summary = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return summary

@lru_cache(maxsize=1)
def get_sentiment_analyzer():

    return pipeline(
        "text-classification",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        device=0 if DEVICE == "cuda" else -1
    )

def analyze_sentiment(text):

    analyzer = get_sentiment_analyzer()

    result = analyzer(text)

    return {
        "sentiment": result[0]["label"],
        "confidence": round(result[0]["score"], 4)
    }

@lru_cache(maxsize=1)
def get_classifier():

    return pipeline(
        "zero-shot-classification",
        model="valhalla/distilbart-mnli-12-1",
        device=0 if DEVICE == "cuda" else -1
    )

def classify_text(text, candidate_labels):

    classifier = get_classifier()

    result = classifier(
        text,
        candidate_labels=candidate_labels
    )

    return {
        "category": result["labels"][0],

        "confidence": round(
            result["scores"][0], 4
        ),

        "all_categories": [
            {
                "label": label,
                "score": round(score, 4)
            }
            for label, score in zip(
                result["labels"],
                result["scores"]
            )
        ]
    }

@lru_cache(maxsize=1)
def get_qa_model():

    model_name = "distilbert/distilbert-base-cased-distilled-squad"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForQuestionAnswering.from_pretrained(
        model_name
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model

def answer_question(context, question):

    tokenizer, model = get_qa_model()

    inputs = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation="only_second",
        max_length=512,
        return_offsets_mapping=True
    )

    sequence_ids = inputs.sequence_ids(0)

    offsets = inputs.pop("offset_mapping")

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model(**inputs)

    start_logits = outputs.start_logits[0]
    end_logits = outputs.end_logits[0]

    context_positions = [
        i for i, sequence_id in enumerate(sequence_ids)
        if sequence_id == 1
    ]

    if not context_positions:
        return {
            "answer": "",
            "confidence": 0.0
        }

    start_probs = torch.softmax(start_logits, dim=0)
    end_probs = torch.softmax(end_logits, dim=0)

    best_score = -1
    best_start = context_positions[0]
    best_end = context_positions[0]

    for start in context_positions:

        for end in context_positions:

            if end < start:
                continue
            if end - start > 30:
                continue

            score = (
                start_probs[start] * end_probs[end]
            ).item()

            if score > best_score:
                best_score = score
                best_start = start
                best_end = end

    answer_tokens = inputs["input_ids"][0][
        best_start:best_end + 1
    ]

    answer = tokenizer.decode(
        answer_tokens,
        skip_special_tokens=True
    )

    return {
        "answer": answer,
        "confidence": round(best_score, 4)
    }