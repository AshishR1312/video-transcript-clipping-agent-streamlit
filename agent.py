"""
Agent Orchestrator for the Video Transcript Clipping Agent.

Orchestrates the 3-step tool pipeline with strict evidence verification:
1. search_transcript -> Generates multiple candidate sections from raw transcript
2. rank_candidates -> Scores candidates on relevance, completeness, and continuity
3. resolve_boundaries -> Precision word-by-word boundary refinement
4. Mandatory Validation & Auditable Decision Synthesis
"""

import json
import os
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from tools import rank_candidates, resolve_boundaries, search_transcript
from utils import (
    get_word_by_id,
    get_word_id,
    get_word_text,
    get_word_start,
    get_word_end,
    validate_and_reconcile_mapping,
    verify_evidence
)


class TranscriptClippingAgent:
    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-3.7-flash"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model_name = model
        self.client = None

        if self.api_key and self.api_key != "MY_GEMINI_API_KEY":
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
            except Exception as e:
                print(f"Notice: Google GenAI client initialization: {e}")

    def run(self, user_request: str, transcript_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes the full multi-step agent workflow:
        User Request -> search_transcript -> rank_candidates -> resolve_boundaries -> Validate -> Auditable Report
        """
        words = transcript_data.get("words", [])
        if not words:
            return {
                "success": False,
                "error": "Transcript has no words data.",
                "audit_trail": []
            }

        audit_trail: List[Dict[str, Any]] = []

        # --- STEP 1: search_transcript ---
        audit_trail.append({
            "step": 1,
            "tool": "search_transcript",
            "status": "invoking",
            "input": {"user_request": user_request, "total_words": len(words)}
        })

        candidates = search_transcript(user_request, transcript_data)

        audit_trail.append({
            "step": 1,
            "tool": "search_transcript",
            "status": "completed",
            "output_summary": f"Discovered {len(candidates)} candidate sections matching query concepts.",
            "candidates": candidates
        })

        if not candidates:
            return {
                "success": False,
                "error": "No matching candidate sections found in the transcript.",
                "audit_trail": audit_trail
            }

        # --- STEP 2: rank_candidates ---
        audit_trail.append({
            "step": 2,
            "tool": "rank_candidates",
            "status": "invoking",
            "input": {"user_request": user_request, "candidate_count": len(candidates)}
        })

        ranked_candidates = rank_candidates(user_request, candidates, transcript_data)
        top_candidate = ranked_candidates[0]

        audit_trail.append({
            "step": 2,
            "tool": "rank_candidates",
            "status": "completed",
            "output_summary": f"Ranked {len(ranked_candidates)} candidates. Top selection: {top_candidate['candidate_id']} (Score: {top_candidate['score']}/100).",
            "rankings": ranked_candidates
        })

        # --- STEP 3: resolve_boundaries ---
        audit_trail.append({
            "step": 3,
            "tool": "resolve_boundaries",
            "status": "invoking",
            "input": {
                "selected_candidate": top_candidate["candidate_id"],
                "candidate_range": f"Words {top_candidate['start_word']}–{top_candidate['end_word']}"
            }
        })

        boundary_result = resolve_boundaries(top_candidate, transcript_data, user_request)

        # --- STEP 4: Mandatory Evidence Verification & Validation ---
        boundary_result, _ = validate_and_reconcile_mapping(words, boundary_result)

        audit_trail.append({
            "step": 3,
            "tool": "resolve_boundaries",
            "status": "completed",
            "output_summary": (
                f"Resolved exact boundaries: Word {boundary_result['final_start_word']} ('{boundary_result['final_start_word_text']}') "
                f"to Word {boundary_result['final_end_word']} ('{boundary_result['final_end_word_text']}'). "
                f"Timestamps: {boundary_result['start_timestamp']}s – {boundary_result['end_timestamp']}s."
            ),
            "boundary_details": boundary_result
        })

        # --- STEP 5: Synthesize Auditable Explanation ---
        auditable_explanation = self._synthesize_explanation(
            user_request=user_request,
            candidates=ranked_candidates,
            winner=top_candidate,
            boundary_result=boundary_result,
            words=words
        )

        # Final validation pass across boundary_result and auditable_explanation
        boundary_result, auditable_explanation = validate_and_reconcile_mapping(
            words, boundary_result, auditable_explanation
        )

        return {
            "success": True,
            "user_request": user_request,
            "candidates": ranked_candidates,
            "selected_candidate_id": top_candidate["candidate_id"],
            "winner_score": top_candidate["score"],
            "boundary_result": boundary_result,
            "auditable_explanation": auditable_explanation,
            "audit_trail": audit_trail
        }

    def _synthesize_explanation(
        self,
        user_request: str,
        candidates: List[Dict[str, Any]],
        winner: Dict[str, Any],
        boundary_result: Dict[str, Any],
        words: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Assembles structured, auditable evidence for the final report.
        Retrieves exact word ID, text, and timestamps directly from transcript word objects.
        """
        other_candidates = [c for c in candidates if c["candidate_id"] != winner["candidate_id"]]
        strong_alternatives = [c for c in other_candidates if c["score"] >= 65]
        if strong_alternatives:
            strong_details = "; ".join([f"{c['candidate_id']} (Score {c['score']}/100 - {c['reason']})" for c in strong_alternatives])
            passing_candidates = [c for c in other_candidates if c["score"] < 65]
            passing_details = f" Lower-ranked candidates ({', '.join([c['candidate_id'] for c in passing_candidates])}) were ranked lower because they contain only passing mentions." if passing_candidates else ""
            ambiguity_justification = (
                f"The request '{user_request}' is broad and matches {len(candidates)} candidate sections. "
                f"{winner['candidate_id']} (Score {winner['score']}/100) was selected as the most direct discussion. "
                f"Alternative strong discussions considered: {strong_details}.{passing_details}"
            )
        elif other_candidates:
            other_reasons = "; ".join([f"{c['candidate_id']} (Score {c['score']}/100): {c['reason']}" for c in other_candidates])
            ambiguity_justification = (
                f"Found {len(candidates)} potential candidate sections mentioning query concepts. "
                f"{winner['candidate_id']} was chosen because it provides the substantive, complete explanation ({winner['reason']}). "
                f"Other candidates were ranked lower: {other_reasons}."
            )
        else:
            ambiguity_justification = "Single distinct candidate clearly isolated matching the query with high specificity."

        start_word_obj = get_word_by_id(words, boundary_result["final_start_word"])
        end_word_obj = get_word_by_id(words, boundary_result["final_end_word"])

        start_text = get_word_text(start_word_obj) if start_word_obj else boundary_result["final_start_word_text"]
        end_text = get_word_text(end_word_obj) if end_word_obj else boundary_result["final_end_word_text"]
        start_time = round(get_word_start(start_word_obj), 2) if start_word_obj else boundary_result["start_timestamp"]
        end_time = round(get_word_end(end_word_obj), 2) if end_word_obj else boundary_result["end_timestamp"]

        return {
            "request": user_request,
            "candidates_considered": [
                {
                    "candidate_id": c["candidate_id"],
                    "candidate_range": f"Words {c['start_word']}–{c['end_word']}",
                    "timestamp_range": f"{c['start_timestamp']}s – {c['end_timestamp']}s",
                    "score": c["score"],
                    "reason": c["reason"],
                    "snippet": c["text"][:110] + ("..." if len(c["text"]) > 110 else "")
                }
                for c in candidates
            ],
            "selected_candidate": {
                "candidate_id": winner["candidate_id"],
                "candidate_range": f"Words {winner['start_word']}–{winner['end_word']}",
                "resolved_range": f"Words {boundary_result['final_start_word']}–{boundary_result['final_end_word']}",
                "score": winner["score"],
                "justification": f"{winner['candidate_id']} scored highest ({winner['score']}/100) because {winner['reason']}"
            },
            "start_boundary": {
                "word_index": boundary_result["final_start_word"],
                "word_text": start_text,
                "timestamp": start_time,
                "reason": boundary_result["start_boundary_reason"],
                "rejected_preceding_content": boundary_result.get("rejected_pre_content", "")
            },
            "end_boundary": {
                "word_index": boundary_result["final_end_word"],
                "word_text": end_text,
                "timestamp": end_time,
                "reason": boundary_result["end_boundary_reason"],
                "rejected_following_content": boundary_result.get("rejected_post_content", "")
            },
            "ambiguity_analysis": ambiguity_justification,
            "final_clip_text": boundary_result["selected_text"],
            "final_timestamp_range": f"{start_time}s – {end_time}s"
        }
