from concept_engine.models.document import Document
from concept_engine.models.enhancements import Enhancements
from concept_engine.ingest.processors.base import BaseModelProcessor
from concept_engine.ingest.processors.registry import ProcessorRegistry
from concept_engine.utils.errors import ProcessingError
from concept_engine.utils.helpers import LanguageCodeLookup
from concept_engine.config import LLM_ROOT
from transformers import SeamlessM4Tv2Model, SeamlessM4TTokenizer
from langdetect import detect, LangDetectException
from tqdm.asyncio import tqdm_asyncio
from typing import List, Tuple
import torch
import logging

logger = logging.getLogger(__name__)

class LanguageTranslator(BaseModelProcessor):
    """
    Translates documents from source language to English, as necessary.
    """

    def __init__(self, assume_english: bool=False) -> None:
        super().__init__()
        self.language_lookup = LanguageCodeLookup()
        self.assume_english = assume_english                             # Assume all documents are in English if specified
        self.model = None
        
        logger.info(f"Starting language detection and translation")

        if not self.assume_english:
            # Load language translation model
            logger.info("Loading translation model to GPU...")
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.set_default_dtype(torch.float32)                  # Or torch.float16 for half precision
                torch.set_default_device('cuda')

            model_path = LLM_ROOT / "seamless-m4t-v2-large"
            if not model_path.exists():
                raise ValueError(f"Language translation model path does not exist: {model_path}")

            max_memory = {0: "20GB"}                                    # Max GPU memory to use
            self.model = SeamlessM4Tv2Model.from_pretrained(
                str(model_path),
                device_map="auto",
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                max_memory=max_memory
            ).to(self.device)
            self.processor = SeamlessM4TTokenizer.from_pretrained(str(model_path), use_fast=True)

            if torch.cuda.is_available():
                mem_used = torch.cuda.memory_allocated() / 1024**2
                mem_reserved = torch.cuda.memory_reserved() / 1024**2
                logger.info(f"Language translation model loaded. Memory allocated: {mem_used:.2f}MB, Reserved: {mem_reserved:.2f}MB")

    async def _process_impl(self, documents: List[Document]) -> List[Document]:

        if self.assume_english:
            logger.info(f"Assuming all input text is in English")
            # Just copy the original_text to enhancements.english_text
            async for doc in tqdm_asyncio(documents, desc="Creating documents", unit=" doc"):   # implements per-Document progress bar
                doc.enhancements = Enhancements(
                    original_lang='eng',
                    english_text = doc.original_text.replace("\n", " "),
                    translation_perplexity=None,
                    translation_confidence=None
                )
            return documents
        else:
            # Check to make sure we have a translation model loaded
            if not self.model:
                raise ValueError("Language translation model not loaded")

            async for doc in tqdm_asyncio(documents, desc="Translating documents", unit=" doc"):   # implements per-Document progress bar

                if not doc.original_text:
                    logger.warning(f"Document {doc.id} has no text to process")
                    continue

                doc.enhancements = Enhancements(
                    translation_perplexity=None,
                    translation_confidence=None
                )

                try:
                    original_text = doc.original_text.replace("\n", " ")  # Light cleanup

                    # Detect language
                    lang_code = detect(original_text)
                    lang_code = self.language_lookup.code3_lookup(lang_code)
                    doc.enhancements.original_lang = lang_code

                    if lang_code == "eng":
                        doc.enhancements.english_text = original_text
                        continue

                    # Translate non-English text
                    translation, perplexity, confidence = await self.translate_text(
                        original_text, lang_code, "eng"
                    )
                    doc.enhancements.english_text = translation
                    doc.enhancements.translation_perplexity = perplexity
                    doc.enhancements.translation_confidence = confidence

                except LangDetectException as e:
                    logger.error(f"Language detection failed for document {doc.id}: {str(e)}")
                    raise ProcessingError(f"Language detection failed: {str(e)}")
                except Exception as e:
                    logger.error(f"Processing failed for document {doc.id}: {str(e)}")
                    raise ProcessingError(f"Processing failed: {str(e)}")
                    
                if lang_code != "eng":
                    logger.debug(f"Translated document {doc.id} from {lang_code} to English (perplexity: {perplexity:.2f}, confidence: {confidence:.2f})")

            logger.info(f"Completed language detection and translation")

            return documents

    async def translate_text(self, text: str, src_lang: str, tgt_lang: str) -> Tuple[str, float, float]:
        with torch.inference_mode(), torch.cuda.amp.autocast(dtype=torch.float16):
            inputs = self.processor(
                text=text,
                src_lang=src_lang,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)

            output = self.model.generate(
                **inputs,
                tgt_lang=tgt_lang,
                generate_speech=False,
                max_new_tokens=256,
                num_beams=4,
                length_penalty=0.6,
                early_stopping=True,
                output_scores=True,
                return_dict_in_generate=True
            )

            translation = self.processor.decode(
                output.sequences[0], 
                skip_special_tokens=True
            )
            score = output.sequences_scores[0].item()
            
            perplexity = float(torch.exp(torch.tensor(-score)).item())
            confidence = float(torch.sigmoid(torch.tensor(score)).item())

            return translation, perplexity, confidence

    def __del__(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

@ProcessorRegistry.register("language_translator")
def create_language_translator(assume_english: bool = False) -> LanguageTranslator:
    return LanguageTranslator(assume_english=assume_english)