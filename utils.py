"""
Utility functions for transcript processing, timestamp conversion,
evidence verification, and context extraction for the Video Transcript Clipping Agent.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple


def load_transcript(file_path: str) -> Dict[str, Any]:
    """Load and validate a transcript JSON file."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "words" not in data or not isinstance(data["words"], list):
        raise ValueError("Invalid transcript format: missing 'words' list.")
    
    # Normalize words to ensure each has index, word, start, end
    for i, w in enumerate(data["words"]):
        if "index" not in w:
            w["index"] = w.get("id", i)
        if "start" not in w:
            w["start"] = float(w.get("start_time", 0.0))
        if "end" not in w:
            w["end"] = float(w.get("end_time", w["start"] + 0.3))
    return data


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS.ss string."""
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:05.2f}"


def clean_word(word: str) -> str:
    """Strip punctuation and lowercase a word."""
    return re.sub(r"[^\w]", "", word.lower())


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenization."""
    return re.findall(r"\b\w+\b", text.lower())


def get_word_id(word_obj: Dict[str, Any], fallback_idx: int) -> Any:
    """
    Extracts the transcript's actual word ID as the source of truth.
    Checks explicit ID fields: 'index', 'id', 'word_id', 'wordId'.
    Falls back to array index only when no explicit ID field exists.
    """
    for key in ["index", "id", "word_id", "wordId"]:
        if key in word_obj and word_obj[key] is not None:
            return word_obj[key]
    return fallback_idx


def get_word_text(word_obj: Dict[str, Any]) -> str:
    """Extracts exact word text from the word object."""
    for key in ["word", "text", "word_text"]:
        if key in word_obj and word_obj[key] is not None:
            return str(word_obj[key])
    return ""


def get_word_start(word_obj: Dict[str, Any]) -> float:
    """Extracts exact start timestamp from the word object."""
    for key in ["start", "start_time", "startTime"]:
        if key in word_obj and word_obj[key] is not None:
            return float(word_obj[key])
    return 0.0


def get_word_end(word_obj: Dict[str, Any]) -> float:
    """Extracts exact end timestamp from the word object."""
    for key in ["end", "end_time", "endTime"]:
        if key in word_obj and word_obj[key] is not None:
            return float(word_obj[key])
    return get_word_start(word_obj) + 0.3


def get_word_by_id(words: List[Dict[str, Any]], word_id: Any) -> Optional[Dict[str, Any]]:
    """
    Retrieves word dictionary from transcript using exact word_id match.
    Never calculates, shifts, or regenerates word IDs.
    """
    for i, w in enumerate(words):
        if get_word_id(w, i) == word_id:
            return w
    str_target = str(word_id)
    for i, w in enumerate(words):
        if str(get_word_id(w, i)) == str_target:
            return w
    if isinstance(word_id, int) and 0 <= word_id < len(words):
        return words[word_id]
    if isinstance(word_id, str) and word_id.isdigit():
        idx = int(word_id)
        if 0 <= idx < len(words):
            return words[idx]
    return None


def get_word_array_index(words: List[Dict[str, Any]], word_id: Any) -> Optional[int]:
    """Finds the array position corresponding to a given word_id."""
    for i, w in enumerate(words):
        if get_word_id(w, i) == word_id:
            return i
    str_target = str(word_id)
    for i, w in enumerate(words):
        if str(get_word_id(w, i)) == str_target:
            return i
    if isinstance(word_id, int) and 0 <= word_id < len(words):
        return word_id
    if isinstance(word_id, str) and word_id.isdigit():
        idx = int(word_id)
        if 0 <= idx < len(words):
            return idx
    return None


def get_text_slice(words: List[Dict[str, Any]], start_idx: int, end_idx: int) -> str:
    """Extract plain text from a slice of words [start_idx, end_idx] inclusive."""
    start_idx = max(0, start_idx)
    end_idx = min(len(words) - 1, end_idx)
    if start_idx > end_idx:
        return ""
    selected_words = words[start_idx : end_idx + 1]
    return " ".join(get_word_text(w) for w in selected_words)


def extract_context_window(
    words: List[Dict[str, Any]], start_idx: int, end_idx: int, window_size: int = 20
) -> Dict[str, Any]:
    """
    Extract words before, within, and after a candidate slice for boundary analysis.
    """
    pre_start = max(0, start_idx - window_size)
    pre_words = words[pre_start:start_idx]

    candidate_words = words[start_idx : end_idx + 1]

    post_end = min(len(words) - 1, end_idx + window_size)
    post_words = words[end_idx + 1 : post_end + 1]

    return {
        "pre_context": [
            {
                "index": get_word_id(w, i + pre_start),
                "word": get_word_text(w),
                "start": get_word_start(w),
                "speaker": w.get("speaker", "")
            }
            for i, w in enumerate(pre_words)
        ],
        "pre_text": " ".join(get_word_text(w) for w in pre_words),
        "candidate_words": candidate_words,
        "candidate_text": " ".join(get_word_text(w) for w in candidate_words),
        "post_context": [
            {
                "index": get_word_id(w, end_idx + 1 + i),
                "word": get_word_text(w),
                "start": get_word_start(w),
                "speaker": w.get("speaker", "")
            }
            for i, w in enumerate(post_words)
        ],
        "post_text": " ".join(get_word_text(w) for w in post_words),
    }


def verify_evidence(
    words: List[Dict[str, Any]],
    start_word_id: Any,
    end_word_id: Any
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Strict evidence verification step:
    Verifies that start_word_id and end_word_id exist in transcript words,
    retrieves exact word text and timestamps from the corresponding word objects,
    and returns exact verified mapping: word_id -> actual word -> actual timestamp.
    """
    start_idx = get_word_array_index(words, start_word_id)
    end_idx = get_word_array_index(words, end_word_id)

    if start_idx is None:
        return False, f"Start word ID '{start_word_id}' does not exist in transcript.", {}
    if end_idx is None:
        return False, f"End word ID '{end_word_id}' does not exist in transcript.", {}
    if start_idx > end_idx:
        return False, f"Start word ID '{start_word_id}' appears after End word ID '{end_word_id}' in transcript.", {}

    start_word_obj = words[start_idx]
    end_word_obj = words[end_idx]

    actual_start_id = get_word_id(start_word_obj, start_idx)
    actual_end_id = get_word_id(end_word_obj, end_idx)
    start_text = get_word_text(start_word_obj)
    end_text = get_word_text(end_word_obj)
    start_time = round(get_word_start(start_word_obj), 2)
    end_time = round(get_word_end(end_word_obj), 2)

    slice_words = words[start_idx : end_idx + 1]
    verified_data = {
        "start_word_id": actual_start_id,
        "start_word_text": start_text,
        "start_timestamp": start_time,
        "end_word_id": actual_end_id,
        "end_word_text": end_text,
        "end_timestamp": end_time,
        "start_array_idx": start_idx,
        "end_array_idx": end_idx,
        "word_count": len(slice_words),
        "exact_text": " ".join(get_word_text(w) for w in slice_words)
    }
    return True, "Verified against transcript evidence.", verified_data


def validate_and_reconcile_mapping(
    words: List[Dict[str, Any]],
    boundary_result: Dict[str, Any],
    auditable_explanation: Optional[Dict[str, Any]] = None
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Validates word_id -> actual word -> actual timestamp mapping consistency.
    If any mismatch or drift is detected, reconciles directly from the uploaded transcript word objects.
    """
    start_id = boundary_result.get("final_start_word")
    end_id = boundary_result.get("final_end_word")

    is_valid, _, verified = verify_evidence(words, start_id, end_id)
    if is_valid:
        boundary_result["final_start_word"] = verified["start_word_id"]
        boundary_result["final_start_word_text"] = verified["start_word_text"]
        boundary_result["start_timestamp"] = verified["start_timestamp"]
        boundary_result["final_end_word"] = verified["end_word_id"]
        boundary_result["final_end_word_text"] = verified["end_word_text"]
        boundary_result["end_timestamp"] = verified["end_timestamp"]
        boundary_result["selected_text"] = verified["exact_text"]
        boundary_result["word_count"] = verified["word_count"]
        boundary_result["evidence_verified"] = True

        if auditable_explanation:
            if "start_boundary" in auditable_explanation:
                auditable_explanation["start_boundary"]["word_index"] = verified["start_word_id"]
                auditable_explanation["start_boundary"]["word_text"] = verified["start_word_text"]
                auditable_explanation["start_boundary"]["timestamp"] = verified["start_timestamp"]
            if "end_boundary" in auditable_explanation:
                auditable_explanation["end_boundary"]["word_index"] = verified["end_word_id"]
                auditable_explanation["end_boundary"]["word_text"] = verified["end_word_text"]
                auditable_explanation["end_boundary"]["timestamp"] = verified["end_timestamp"]
            if "selected_candidate" in auditable_explanation:
                auditable_explanation["selected_candidate"]["resolved_range"] = f"Words {verified['start_word_id']}–{verified['end_word_id']}"
            auditable_explanation["final_clip_text"] = verified["exact_text"]
            auditable_explanation["final_timestamp_range"] = f"{verified['start_timestamp']}s – {verified['end_timestamp']}s"

    return boundary_result, auditable_explanation
