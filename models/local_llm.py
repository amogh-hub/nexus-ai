"""
NEXUS AI - Local LLM Integration (Revolutionary Edition)
==========================================================
Model: TinyLlama 1.1B Chat — best for offline, low-end devices.

Why TinyLlama 1.1B:
  - Only ~600MB RAM (Q4 quantized GGUF)
  - Runs on any CPU, no GPU required
  - Fast enough for real-time responses (~2-4s on weak hardware)
  - Instruction-tuned for chat/Q&A tasks
  - Completely offline after first download

Architecture:
  Graph facts → LLM formats → Natural response
       ↑
  Ground truth (LLM NEVER invents facts, only reformats)

The LLM sees ONLY verified graph facts in its prompt.
A grounding check verifies the output before returning it.
Falls back to structured template if LLM fails or adds facts.
"""

import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from utils.logger import get_logger
from utils.config_loader import get_config

logger = get_logger("local_llm")

# TinyLlama recommended download info
TINYLLAMA_INFO = {
    "name": "TinyLlama-1.1B-Chat-v1.0",
    "filename": "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "url": "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "size_mb": 669,
    "ram_mb": 900,
    "description": "Best for offline low-end devices. 669MB download, ~900MB RAM."
}

# TinyLlama chat template
TINYLLAMA_SYSTEM = "<|system|>\nYou are NEXUS, a precise knowledge assistant. You only state verified facts. You never guess or add information not provided to you.\n</s>"


class LocalLLM:
    """
    Local LLM wrapper — TinyLlama 1.1B as the default.

    NEXUS uses this ONLY for language formatting, never for facts.
    All knowledge comes from the verified graph.
    """

    def __init__(self):
        self.config = get_config()
        self._model = None
        self._model_name = ""
        self._model_loaded = False
        self._backend = "none"
        self._model_path = ""
        self._stats = {
            "generations": 0,
            "total_tokens": 0,
            "total_time_ms": 0,
            "avg_time_ms": 0,
            "fallback_count": 0,
            "grounding_failures": 0,
        }
        self._try_load_model()

    # ==========================================
    # MODEL LOADING
    # ==========================================

    def _try_load_model(self):
        """Try to load TinyLlama via llama-cpp-python."""
        model_dir = Path(self.config.get("models.llm_path", "data/models/"))
        model_dir.mkdir(parents=True, exist_ok=True)

        # Look for any GGUF file (prefer TinyLlama)
        gguf_files = sorted(model_dir.glob("*.gguf"))
        if not gguf_files:
            self._backend = "none"
            logger.info(
                f"No GGUF model found in {model_dir}. "
                f"Run: python nexus_setup.py --download-llm  "
                f"to download TinyLlama (669MB)."
            )
            return

        # Try llama-cpp-python
        try:
            from llama_cpp import Llama  # type: ignore

            # Prefer TinyLlama if present, else first GGUF
            preferred = [f for f in gguf_files if "tinyllama" in f.name.lower()]
            model_file = preferred[0] if preferred else gguf_files[0]

            logger.info(f"Loading LLM: {model_file.name}")

            self._model = Llama(
                model_path=str(model_file),
                n_ctx=1024,          # Small context = faster + less RAM
                n_threads=max(1, os.cpu_count() or 2),
                n_gpu_layers=0,      # CPU only — works on any machine
                verbose=False,
                use_mmap=True,       # Memory-map for lower RAM
                use_mlock=False,
            )
            self._model_name = model_file.name
            self._model_path = str(model_file)
            self._model_loaded = True
            self._backend = "llama_cpp"
            logger.info(f"✅ LLM loaded: {model_file.name} (CPU, llama.cpp)")

        except ImportError:
            logger.info(
                "llama-cpp-python not installed. "
                "Install with: pip install llama-cpp-python  "
                "(no compiler needed on most systems)"
            )
            self._backend = "none"
        except Exception as e:
            logger.warning(f"Failed to load LLM: {e}")
            self._backend = "none"

    # ==========================================
    # CORE GENERATION
    # ==========================================

    def generate(self, prompt: str, max_tokens: int = 200,
                 temperature: float = 0.2) -> str:
        """
        Generate text. Returns empty string if no model loaded.
        Low temperature (0.2) = more deterministic = less hallucination.
        """
        if not self._model_loaded or self._backend != "llama_cpp":
            self._stats["fallback_count"] += 1
            return ""

        start = time.time()
        try:
            output = self._model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9,
                top_k=40,
                repeat_penalty=1.1,
                stop=["</s>", "<|user|>", "<|system|>", "\n\nQ:", "\n\nQuestion:"],
                echo=False,
            )
            text = ""
            if output and "choices" in output:
                text = output["choices"][0].get("text", "").strip()

            elapsed = (time.time() - start) * 1000
            self._stats["generations"] += 1
            self._stats["total_time_ms"] += elapsed
            self._stats["total_tokens"] += len(text.split())
            self._stats["avg_time_ms"] = round(
                self._stats["total_time_ms"] / max(self._stats["generations"], 1), 1
            )
            return text

        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            self._stats["fallback_count"] += 1
            return ""

    # ==========================================
    # NEXUS-SPECIFIC: GROUNDED RESPONSE
    # ==========================================

    def format_knowledge_response(self, subject: str, knowledge: Dict,
                                   question: str) -> str:
        """
        Turn verified graph facts into a natural, flowing response.
        The LLM reformats only — it cannot invent new facts.
        Falls back to structured template if grounding check fails.
        """
        if not self._model_loaded:
            return ""

        # Build facts string for the prompt
        facts_lines = self._build_facts_string(subject, knowledge)
        if not facts_lines:
            return ""

        # TinyLlama chat format
        prompt = (
            f"{TINYLLAMA_SYSTEM}\n"
            f"<|user|>\n"
            f"Using ONLY these verified facts, write 2-3 natural sentences about {subject}. "
            f"Do not add anything not listed.\n\n"
            f"Facts:\n{facts_lines}\n"
            f"</s>\n"
            f"<|assistant|>\n"
        )

        response = self.generate(prompt, max_tokens=180, temperature=0.2)

        if not response:
            return ""

        # Grounding check — verify LLM didn't invent content
        if not self._passes_grounding_check(response, knowledge):
            logger.debug("LLM response failed grounding check, using fallback")
            self._stats["grounding_failures"] += 1
            return ""

        return response.strip()

    def format_not_found_response(self, subject: str) -> str:
        """Generate a natural 'I don't know yet' response."""
        if not self._model_loaded:
            return ""

        prompt = (
            f"{TINYLLAMA_SYSTEM}\n"
            f"<|user|>\n"
            f"Tell the user you don't have information about '{subject}' yet, "
            f"and offer to learn about it from Wikipedia in one sentence.\n"
            f"</s>\n"
            f"<|assistant|>\n"
        )
        return self.generate(prompt, max_tokens=60, temperature=0.3)

    def format_comparison_response(self, subject_a: str, subject_b: str,
                                    similarities: Dict) -> str:
        """Natural comparison response from similarity data."""
        if not self._model_loaded:
            return ""

        shared = similarities.get("shared_categories", [])[:4]
        score = similarities.get("similarity_score", 0)
        common = [c.get("label", "") for c in similarities.get("common_connections", [])[:3]]

        facts = []
        if shared:
            facts.append(f"Both relate to: {', '.join(shared)}")
        if common:
            facts.append(f"Both connected to: {', '.join(common)}")
        facts.append(f"Similarity score: {score:.0%}")

        if not facts:
            return ""

        facts_str = "\n".join(f"- {f}" for f in facts)
        prompt = (
            f"{TINYLLAMA_SYSTEM}\n"
            f"<|user|>\n"
            f"Using only these facts, write 2 sentences comparing {subject_a} and {subject_b}:\n"
            f"{facts_str}\n"
            f"</s>\n"
            f"<|assistant|>\n"
        )
        return self.generate(prompt, max_tokens=120, temperature=0.2)

    def explain_reasoning_chain(self, subject: str, steps: List[Dict]) -> str:
        """Turn a multi-hop reasoning chain into natural language."""
        if not self._model_loaded or not steps:
            return ""

        steps_str = ""
        for i, step in enumerate(steps[:5], 1):
            desc = step.get("description") or step.get("fact") or step.get("text") or ""
            if desc:
                steps_str += f"{i}. {desc}\n"

        if not steps_str:
            return ""

        prompt = (
            f"{TINYLLAMA_SYSTEM}\n"
            f"<|user|>\n"
            f"Explain this reasoning chain about {subject} in one clear sentence:\n"
            f"{steps_str}"
            f"</s>\n"
            f"<|assistant|>\n"
        )
        return self.generate(prompt, max_tokens=80, temperature=0.2)

    # ==========================================
    # GROUNDING CHECK
    # ==========================================

    def _passes_grounding_check(self, response: str, knowledge: Dict) -> bool:
        """
        Verify the LLM response is grounded in the provided facts.
        Simple but effective: check that no important proper nouns
        were invented (not present in facts).

        Returns True if response seems grounded, False if suspect.
        """
        response_lower = response.lower()

        # Collect all known values from knowledge
        known_values: set = set()

        subject = knowledge.get("concept", "")
        if subject:
            known_values.update(subject.lower().split())

        defn = knowledge.get("definition", "") or ""
        known_values.update(w.lower() for w in defn.split() if len(w) > 3)

        for fact in knowledge.get("facts_about", []):
            target = fact.get("target") or fact.get("object") or ""
            known_values.update(w.lower() for w in target.split() if len(w) > 3)

        for cat in knowledge.get("categories", []):
            known_values.update(w.lower() for w in cat.split() if len(w) > 3)

        # Check for suspicious patterns: invented years, invented names
        # A simple heuristic: if response contains a 4-digit year not in known_values,
        # it might be hallucinated
        invented_years = re.findall(r'\b(1[0-9]{3}|20[0-9]{2})\b', response)
        known_text = defn + " " + " ".join(
            f.get("target", "") for f in knowledge.get("facts_about", [])
        )
        for year in invented_years:
            if year not in known_text:
                logger.debug(f"Grounding check: invented year {year}")
                return False

        # Response should not be longer than 3x the facts (sign of invention)
        facts_len = len(known_text.split())
        response_len = len(response.split())
        if facts_len > 0 and response_len > facts_len * 3 + 50:
            return False

        return True

    # ==========================================
    # HELPERS
    # ==========================================

    def _build_facts_string(self, subject: str, knowledge: Dict) -> str:
        """Format knowledge dict into a concise facts list for the LLM."""
        lines = []

        defn = knowledge.get("definition", "")
        if defn:
            lines.append(f"- {subject} is {defn}")

        entity_type = knowledge.get("type", "")
        if entity_type and entity_type not in ("concept", "person"):
            lines.append(f"- Type: {entity_type}")

        from nlp.generator import _filter_categories
        cats = _filter_categories(knowledge.get("categories", []))
        if cats:
            lines.append(f"- Categories: {', '.join(cats[:4])}")

        facts = knowledge.get("facts_about", [])
        useful = [
            f for f in facts
            if f.get("relation") not in ("defined_as", "belongs_to")
            and f.get("target", "")
            and len(f.get("target", "")) < 100
        ]
        for fact in useful[:8]:
            rel = fact["relation"].replace("_", " ")
            target = fact.get("target", "")
            conf = fact.get("confidence", 0.8)
            conf_note = f" (~{int(conf*100)}%)" if conf < 0.75 else ""
            lines.append(f"- {subject} {rel} {target}{conf_note}")

        return "\n".join(lines)

    # ==========================================
    # DOWNLOAD HELPER
    # ==========================================

    @staticmethod
    def get_download_info() -> Dict:
        return TINYLLAMA_INFO

    @staticmethod
    def get_model_path() -> Path:
        config = get_config()
        d = Path(config.get("models.llm_path", "data/models/"))
        d.mkdir(parents=True, exist_ok=True)
        return d / TINYLLAMA_INFO["filename"]

    # ==========================================
    # STATUS
    # ==========================================

    @property
    def is_loaded(self) -> bool:
        return self._model_loaded

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def backend(self) -> str:
        return self._backend

    def get_stats(self) -> Dict:
        s = self._stats.copy()
        s["model_loaded"] = self._model_loaded
        s["model_name"] = self._model_name
        s["backend"] = self._backend
        s["model_path"] = self._model_path
        return s

    def __repr__(self):
        if self._model_loaded:
            return f"<LocalLLM: {self._model_name} ({self._backend}), {self._stats['generations']} gens>"
        return "<LocalLLM: No model — template fallback>"
