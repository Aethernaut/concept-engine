# emotions.py
from concept_engine.models.document import Document
from concept_engine.models.enhancements import Enhancements
from concept_engine.models.goemotions import GoEmotion, GoEmotionValence
from concept_engine.ingest.processors.base import BaseModelProcessor
from concept_engine.ingest.processors.registry import ProcessorRegistry
from concept_engine.utils.errors import ProcessingError
from concept_engine.utils.helpers import BatchProgressBar
from concept_engine.config import LLM_ROOT
from concept_engine.utils.gpu_context import gpu_model_context
from transformers import BertTokenizer, BertConfig, BertForSequenceClassification
from concept_engine.utils.helpers import BatchProgressBar

import torch
import torch.nn as nn
from typing import List, Union, Optional
from tqdm.auto import tqdm
from pathlib import Path

from transformers import (
    BertTokenizer,
    BertPreTrainedModel, 
    BertModel,
    BertConfig,
    Pipeline,
    PreTrainedModel,
    PreTrainedTokenizer,
    ModelCard
)

import warnings
import logging, gc

logger = logging.getLogger(__name__)

# Suppress the TypedStorage deprecation warning from PyTorch
warnings.filterwarnings('ignore', message='TypedStorage is deprecated.*')

# Set the logging level for the transformers package to ERROR to suppress warning messages
logging.getLogger('transformers').setLevel(logging.ERROR)

goemotion_valences = {
   "NEUTRAL": "AMBIGUOUS",
   "ADMIRATION": "POSITIVE",
   "AMUSEMENT": "POSITIVE",
   "ANGER": "NEGATIVE", 
   "ANNOYANCE": "NEGATIVE",
   "APPROVAL": "POSITIVE",
   "CARING": "POSITIVE",
   "CONFUSION": "AMBIGUOUS",
   "CURIOSITY": "AMBIGUOUS", 
   "DESIRE": "POSITIVE",
   "DISAPPOINTMENT": "NEGATIVE",
   "DISAPPROVAL": "NEGATIVE",
   "DISGUST": "NEGATIVE",
   "EMBARRASSMENT": "NEGATIVE",
   "EXCITEMENT": "POSITIVE",
   "FEAR": "NEGATIVE",
   "GRATITUDE": "POSITIVE",
   "GRIEF": "NEGATIVE",
   "JOY": "POSITIVE",
   "LOVE": "POSITIVE",
   "NERVOUSNESS": "NEGATIVE",
   "OPTIMISM": "POSITIVE",
   "PRIDE": "POSITIVE", 
   "REALIZATION": "AMBIGUOUS",
   "RELIEF": "POSITIVE",
   "REMORSE": "NEGATIVE",
   "SADNESS": "NEGATIVE",
   "SURPRISE": "AMBIGUOUS"
}

class BertForMultiLabelClassification(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)  # Properly pass config to parent
        self.num_labels = config.num_labels

        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, self.num_labels)  
        self.loss_fct = nn.BCEWithLogitsLoss()

    def forward(
            self,
            input_ids=None,
            attention_mask=None,
            token_type_ids=None,
            position_ids=None,
            head_mask=None,
            inputs_embeds=None,
            labels=None,
    ):
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
        )
        pooled_output = outputs[1]

        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        outputs = (logits,) + outputs[2:]  # add hidden states and attention if they are here

        if labels is not None:
            loss = self.loss_fct(logits, labels)
            outputs = (loss,) + outputs

        return outputs  # (loss), logits, (hidden_states), (attentions)

class MultiLabelPipeline(Pipeline):
    def __init__(
            self,
            model: Union["PreTrainedModel", "torch.nn.Module"],
            tokenizer: PreTrainedTokenizer,
            modelcard: Optional[ModelCard] = None,
            framework: Optional[str] = None,
            task: str = "",
            args_parser = None,
            device: int = -1,
            binary_output: bool = False,
            threshold: float = 0.4
    ):
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            modelcard=modelcard,
            framework=framework,
            args_parser=args_parser,
            device=device,
            task=task
        )
        self.binary_output = binary_output
        self.threshold = threshold

    def _sanitize_parameters(
        self, 
        return_all_scores: Optional[bool] = None,
        threshold: Optional[float] = None,
        **kwargs
    ):
        """Sanitize parameters for the pipeline."""
        preprocess_kwargs = {}
        forward_kwargs = {}
        postprocess_kwargs = {}

        if threshold is not None:
            postprocess_kwargs["threshold"] = threshold

        if return_all_scores is not None:
            postprocess_kwargs["return_all_scores"] = return_all_scores

        return preprocess_kwargs, forward_kwargs, postprocess_kwargs

    def preprocess(
        self, 
        inputs: Union[str, List[str]], 
        **kwargs
    ) -> dict:
        """Tokenize the input texts."""
        return self.tokenizer(
            inputs, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            max_length=512               # !! BERT's max sequence length !!
        ).to(self.device)

    def _forward(
        self, 
        model_inputs: dict
    ) -> torch.Tensor:
        """Run the model forward pass."""
        outputs = self.model(**model_inputs)
        # The model returns a tuple where the first element is logits
        if isinstance(outputs, tuple):
            return outputs[0]
        # For models that return an object with a logits attribute
        return outputs.logits if hasattr(outputs, 'logits') else outputs

    def postprocess(
        self,
        model_outputs: torch.Tensor,
        threshold: Optional[float] = None,
        return_all_scores: bool = False
    ) -> List[dict]:
        """Convert model outputs to emotion predictions."""
        if threshold is None:
            threshold = self.threshold

        # Move outputs to CPU for numpy operations
        logits = model_outputs.cpu()
        scores = torch.sigmoid(logits).numpy()

        results = []
        for item in scores:
            if return_all_scores:
                scores_list = [
                    {"label": self.model.config.id2label[idx], "score": float(score)}
                    for idx, score in enumerate(item)
                ]
                results.append({"scores": scores_list})
            else:
                labels = []
                label_scores = []
                for idx, score in enumerate(item):
                    if score > threshold:
                        labels.append(self.model.config.id2label[idx])
                        label_scores.append(float(score))
                results.append({
                    "labels": labels,
                    "scores": label_scores
                })

        return results

    def __call__(self, inputs: Union[str, List[str]], **kwargs):
        """
        Classify the input text(s) according to the emotion labels.
        
        Args:
            inputs: String or list of strings to classify
            **kwargs: Additional keyword arguments
                     - threshold: Optional float to override the default threshold
                     - return_all_scores: Optional bool to return all emotion scores
                     
        Returns:
            List of dicts containing predictions for each input
        """
        return super().__call__(inputs, disable_tqdm=True, **kwargs)

@ProcessorRegistry.register("emotion_detector")
class EmotionDetector(BaseModelProcessor):
    """Performs fine-grained emotion detection on text content"""

    def __init__(self, batch_size: int = 32) -> None:
        super().__init__(batch_size)
        logger.info(f"Starting emotion detection")
        
        # Store model path for lazy loading
        self.model_path = str(LLM_ROOT / "goemotions" / "bert-base-cased-goemotions-original")
        if not Path(self.model_path).exists():
            raise ValueError(f"Emotions classification model path does not exist: {self.model_path}")

    def _load_model(self):
        """Factory function to create a fresh model instance."""
        # Load the tokenizer
        tokenizer = BertTokenizer.from_pretrained(self.model_path)
        
        # Load and modify the config
        config = BertConfig.from_pretrained(self.model_path)
        config.id2label = {
            0: "admiration", 1: "amusement", 2: "anger", 3: "annoyance", 
            4: "approval", 5: "caring", 6: "confusion", 7: "curiosity", 
            8: "desire", 9: "disappointment", 10: "disapproval", 
            11: "disgust", 12: "embarrassment", 13: "excitement", 
            14: "fear", 15: "gratitude", 16: "grief", 17: "joy", 
            18: "love", 19: "nervousness", 20: "optimism", 21: "pride",
            22: "realization", 23: "relief", 24: "remorse", 
            25: "sadness", 26: "surprise", 27: "neutral"
        }
        config.label2id = {v: k for k, v in config.id2label.items()}
        config.num_labels = len(config.id2label)
        config.problem_type = "multi_label_classification"

        # Initialize the model with config
        model = BertForSequenceClassification.from_pretrained(
            self.model_path,
            config=config
        )
        model.gradient_checkpointing_enable()
        
        return model, tokenizer

    async def _process_impl(self, documents: List[Document]) -> List[Document]:
        try:
            if not isinstance(documents, list):
                raise ValueError("Documents must be a list")

            # Filter out documents with no text
            valid_docs = [doc for doc in documents if doc.original_text]
            if not valid_docs:
                logger.warning("No valid documents to process")
                return documents

            texts_to_process = [doc.original_text for doc in valid_docs]
            total_texts = len(texts_to_process)
            effective_batch_size = self.calculate_batch_size(texts_to_process)
            total_batches = (total_texts + effective_batch_size - 1) // effective_batch_size

            # Process in batches with progress tracking
            with BatchProgressBar(
                total_batches, 
                effective_batch_size,
                desc="Performing emotion detection",
            ) as progress:
                # Load model once and reuse across all batches
                with gpu_model_context(self._load_model) as (model, tokenizer):
                    for i in range(0, total_texts, effective_batch_size):
                        batch_texts = texts_to_process[i:i + effective_batch_size]
                        current_batch_size = len(batch_texts)

                        # Process with optimized settings
                        with torch.inference_mode(), torch.cuda.amp.autocast(dtype=torch.float16):
                            # Tokenize inputs
                            inputs = tokenizer(
                                batch_texts,
                                padding=True,
                                truncation=True,
                                max_length=512,
                                return_tensors="pt"
                            )
                            
                            # Move inputs to GPU
                            inputs = {k: v.to(model.device) for k, v in inputs.items()}
                            
                            # Get predictions
                            outputs = model(**inputs)
                            predictions = torch.sigmoid(outputs.logits)
                            
                            # Convert predictions to list of emotions
                            for doc, pred in zip(valid_docs[i:i + effective_batch_size], predictions):
                                # Find the emotion with the highest score
                                max_score = 0.0
                                primary_emotion = None
                                
                                for idx, score in enumerate(pred):
                                    if score > max_score and score > 0.3:  # Threshold for emotion detection
                                        max_score = float(score)
                                        emotion_name = model.config.id2label[idx].upper()
                                        # Map to GoEmotion enum
                                        try:
                                            primary_emotion = GoEmotion[emotion_name]
                                        except KeyError:
                                            # If emotion not found in enum, skip it
                                            continue
                                
                                # Determine valence based on primary emotion
                                primary_emotion_valence = None
                                if primary_emotion:
                                    valence_mapping = {
                                        GoEmotion.ADMIRATION: GoEmotionValence.POSITIVE,
                                        GoEmotion.AMUSEMENT: GoEmotionValence.POSITIVE,
                                        GoEmotion.ANGER: GoEmotionValence.NEGATIVE,
                                        GoEmotion.ANNOYANCE: GoEmotionValence.NEGATIVE,
                                        GoEmotion.APPROVAL: GoEmotionValence.POSITIVE,
                                        GoEmotion.CARING: GoEmotionValence.POSITIVE,
                                        GoEmotion.CONFUSION: GoEmotionValence.AMBIGUOUS,
                                        GoEmotion.CURIOSITY: GoEmotionValence.AMBIGUOUS,
                                        GoEmotion.DESIRE: GoEmotionValence.POSITIVE,
                                        GoEmotion.DISAPPOINTMENT: GoEmotionValence.NEGATIVE,
                                        GoEmotion.DISAPPROVAL: GoEmotionValence.NEGATIVE,
                                        GoEmotion.DISGUST: GoEmotionValence.NEGATIVE,
                                        GoEmotion.EMBARRASSMENT: GoEmotionValence.NEGATIVE,
                                        GoEmotion.EXCITEMENT: GoEmotionValence.POSITIVE,
                                        GoEmotion.FEAR: GoEmotionValence.NEGATIVE,
                                        GoEmotion.GRATITUDE: GoEmotionValence.POSITIVE,
                                        GoEmotion.GRIEF: GoEmotionValence.NEGATIVE,
                                        GoEmotion.JOY: GoEmotionValence.POSITIVE,
                                        GoEmotion.LOVE: GoEmotionValence.POSITIVE,
                                        GoEmotion.NERVOUSNESS: GoEmotionValence.NEGATIVE,
                                        GoEmotion.OPTIMISM: GoEmotionValence.POSITIVE,
                                        GoEmotion.PRIDE: GoEmotionValence.POSITIVE,
                                        GoEmotion.REALIZATION: GoEmotionValence.AMBIGUOUS,
                                        GoEmotion.RELIEF: GoEmotionValence.POSITIVE,
                                        GoEmotion.REMORSE: GoEmotionValence.NEGATIVE,
                                        GoEmotion.SADNESS: GoEmotionValence.NEGATIVE,
                                        GoEmotion.SURPRISE: GoEmotionValence.AMBIGUOUS,
                                        GoEmotion.NEUTRAL: GoEmotionValence.AMBIGUOUS,
                                    }
                                    primary_emotion_valence = valence_mapping.get(primary_emotion, GoEmotionValence.AMBIGUOUS)
                                
                                # Set the enhancements
                                if doc.enhancements is None:
                                    doc.enhancements = Enhancements(
                                        primary_emotion=primary_emotion,
                                        primary_emotion_valence=primary_emotion_valence
                                    )
                                else:
                                    doc.enhancements.primary_emotion = primary_emotion
                                    doc.enhancements.primary_emotion_valence = primary_emotion_valence

                        progress.update(current_batch_size)

            logger.info(f"Successfully performed emotion detection on {len(valid_docs)} out of {len(documents)} documents")
            return documents

        except Exception as e:
            logger.error(f"Error in emotion detection: {str(e)}")
            raise ProcessingError(f"Error in emotion detection: {str(e)}")