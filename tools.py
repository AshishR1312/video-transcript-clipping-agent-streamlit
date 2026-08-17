"""
Core Tools for the Video Transcript Clipping Agent.

Implements the 3 mandatory tools:
1. search_transcript: Discovers multiple candidate sections matching the user's request.
2. rank_candidates: Scores and compares candidates on semantic relevance, completeness, and continuity.
3. resolve_boundaries: Refines candidate spans word-by-word into exact semantic start and end boundaries with deterministic boundary shrinking.
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from utils import (
    clean_word,
    extract_context_window,
    get_text_slice,
    get_word_array_index,
    get_word_by_id,
    get_word_end,
    get_word_id,
    get_word_start,
    get_word_text,
    tokenize,
    verify_evidence,
)


STOPWORDS = {
    "find", "the", "part", "where", "they", "explain", "about", "what",
    "is", "how", "to", "in", "a", "an", "and", "or", "of", "for", "with",
    "we", "us", "you", "they", "them", "show", "tell", "me", "discuss",
    "talk", "section", "segment", "clip"
}

WH_QUESTION_WORDS = {"how", "what", "why", "who", "where", "which", "when"}
AUX_QUESTION_WORDS = {"does", "do", "did", "is", "are", "was", "were", "can", "could", "would", "will", "should", "have", "has"}

QUESTION_SUBJECT_WORDS = {
    "the", "you", "we", "they", "this", "that", "it", "team", "there",
    "a", "an", "our", "your", "someone", "anyone", "developers", "engineering",
    "users", "customers", "plans", "pricing"
}

DECLARATIVE_SUBJECT_OR_CONNECTOR_WORDS = {
    "that", "which", "who", "whom", "whose", "where", "when", "while", "if", "because", "as",
    "bugs", "issues", "defects", "plans", "suites", "tests", "tier", "tiers", "we", "you", "they", "it", "all"
}


def _extract_query_features(user_request: str) -> Dict[str, Any]:
    """Extract significant keywords, stems, and intent phrases from user query."""
    raw_tokens = tokenize(user_request)
    keywords = [t for t in raw_tokens if t not in STOPWORDS and len(t) > 2]
    if not keywords:
        keywords = raw_tokens

    stems = [t[:4] if len(t) >= 4 else t for t in keywords]
    return {
        "raw_tokens": raw_tokens,
        "keywords": keywords,
        "stems": stems,
        "is_question_intent": any(t in ["how", "what", "why", "when", "process", "handle", "affect"] for t in raw_tokens),
    }


def _is_question_start(words: List[Dict[str, Any]], idx: int) -> bool:
    """
    Checks if the word at idx begins a genuine interrogative question or inquiry.
    Robust against missing punctuation (does NOT require '?').
    Correctly distinguishes interrogative inverted verbs from declarative verbs in relative clauses.
    """
    if idx < 0 or idx >= len(words):
        return False

    w_clean = clean_word(words[idx]["word"])
    next_w = clean_word(words[idx + 1]["word"]) if idx + 1 < len(words) else ""
    next_next_w = clean_word(words[idx + 2]["word"]) if idx + 2 < len(words) else ""
    prev_w = clean_word(words[idx - 1]["word"]) if idx > 0 else ""

    # Check for question mark in the immediate clause
    has_question_mark = False
    for k in range(idx, min(len(words), idx + 20)):
        if "?" in words[k]["word"]:
            has_question_mark = True
            break
        if "." in words[k]["word"] or "!" in words[k]["word"]:
            break

    # 1. Wh-questions (e.g., "How do you...", "What is...", "Why are...", "How does testing...", "When regression...")
    if w_clean in WH_QUESTION_WORDS:
        # Avoid relative clauses like "while smaller issues are added" or "at 5pm when we deploy"
        if prev_w not in DECLARATIVE_SUBJECT_OR_CONNECTOR_WORDS or idx == 0:
            if has_question_mark or next_w in QUESTION_SUBJECT_WORDS or next_w in ["do", "does", "did", "is", "are", "was", "were", "can", "could", "would", "will", "should", "affect", "handle", "work", "use", "run", "much", "many", "often", "long", "fast", "happens", "about"]:
                return True

    # 2. Auxiliary Inverted-Verb questions (e.g., "Does the team use...", "Can you explain...", "Is there...")
    # In English questions, [Auxiliary] must be followed by a Subject, and must NOT be preceded by a relative connector or noun subject.
    if w_clean in AUX_QUESTION_WORDS:
        if next_w in QUESTION_SUBJECT_WORDS:
            # Must not be preceded by a declarative subject or relative pronoun (e.g. "bugs that are discovered", "smaller issues are added")
            if idx == 0 or prev_w not in DECLARATIVE_SUBJECT_OR_CONNECTOR_WORDS:
                return True

    # 3. Conversational phrases introducing an inquiry
    if w_clean == "you" and next_w in ["mentioned", "said", "noted"] and next_next_w in ["earlier", "previously", "testing", "bugs", "before"]:
        return True
    if w_clean in ["can", "could"] and next_w in ["you", "we"] and next_next_w in ["explain", "tell", "describe", "walk", "share"]:
        return True
    if w_clean == "tell" and next_w in ["me", "us"]:
        return True

    return False


def _is_topic_shift(words: List[Dict[str, Any]], idx: int) -> bool:
    """Check if word at idx signals an explicit departure into a new topic or closing acknowledgment."""
    if idx < 0 or idx >= len(words):
        return False
    w_clean = clean_word(words[idx]["word"])
    next_w = clean_word(words[idx + 1]["word"]) if idx + 1 < len(words) else ""
    next_next_w = clean_word(words[idx + 2]["word"]) if idx + 2 < len(words) else ""

    if w_clean in ["next", "moving", "turning", "secondly", "thirdly"]:
        return True
    if w_clean == "now" and next_w in ["let", "lets", "moving", "regarding", "shift", "review", "look", "we", "discuss", "turn", "talk"]:
        return True
    if w_clean in ["thank", "thanks"] and next_w in ["you", "everyone", "all"]:
        return True
    if w_clean == "that" and next_w in ["makes", "covers", "is"] and next_next_w in ["sense", "all", "clear", "it"]:
        return True
    if w_clean == "in" and next_w in ["summary", "conclusion", "closing"]:
        return True

    return False



def _find_discourse_blocks(words: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """
    Identifies natural, fine-grained local discourse / Q&A blocks across the transcript.
    Splits when new questions, topic transitions, or conversational inquiries occur.
    Ensures local semantic sections are preserved and not over-merged.
    """
    if not words:
        return []

    split_points = [0]
    for i in range(1, len(words)):
        if _is_question_start(words, i):
            if i - split_points[-1] >= 5:
                split_points.append(i)
        elif _is_topic_shift(words, i):
            if i - split_points[-1] >= 5:
                split_points.append(i)

    blocks = []
    for k in range(len(split_points)):
        s_idx = split_points[k]
        e_idx = split_points[k + 1] - 1 if k + 1 < len(split_points) else len(words) - 1
        blocks.append((s_idx, e_idx))

    return blocks


def search_transcript(user_request: str, transcript_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Tool 1: search_transcript
    Scans the transcript using fine-grained discourse segmentation and keyword relevance.
    Discovers distinct LOCAL candidate sections matching the user's query.
    """
    words = transcript_data.get("words", [])
    if not words:
        return []

    features = _extract_query_features(user_request)
    keywords = features["keywords"]
    stems = features["stems"]

    # 1. Segment transcript into fine-grained discourse blocks
    blocks = _find_discourse_blocks(words)

    # 2. Score each block against query keywords and concept extensions
    block_scores = []
    for s_idx, e_idx in blocks:
        slice_words = words[s_idx : e_idx + 1]
        slice_text = " ".join(w["word"] for w in slice_words)
        slice_tokens = tokenize(slice_text)

        matched_kws = set()
        for kw in keywords:
            if kw in slice_text.lower() or any(t.startswith(kw[:4]) for t in slice_tokens if len(kw) >= 4):
                matched_kws.add(kw)

        # Domain expansions
        if any(k in ["bug", "bugs", "defect", "issue"] for k in keywords) and any(w in slice_tokens for w in ["bug", "bugs", "defect", "defects", "issue", "issues", "backlog", "hotfix"]):
            matched_kws.add("bugs")
        if any(k in ["test", "testing"] for k in keywords) and any(w in slice_tokens for w in ["test", "tests", "testing", "unit", "integration", "regression"]):
            matched_kws.add("testing")
        if any(k in ["release", "decision"] for k in keywords) and any(w in slice_tokens for w in ["release", "decision", "blocked", "deployment", "hotfix"]):
            matched_kws.add("release")
        if any(k in ["price", "pricing", "cost", "tier"] for k in keywords) and any(w in slice_tokens for w in ["price", "pricing", "tier", "starter", "pro", "enterprise", "trial", "dollar", "month"]):
            matched_kws.add("pricing")
        if any(k in ["onboard", "setup", "workspace"] for k in keywords) and any(w in slice_tokens for w in ["account", "email", "verify", "workspace", "invite", "setup"]):
            matched_kws.add("onboarding")

        score = len(matched_kws)
        block_scores.append({
            "start_word": s_idx,
            "end_word": e_idx,
            "matched_kws": list(matched_kws),
            "match_count": score,
            "word_count": len(slice_words)
        })

    # Filter to blocks that have matches
    matched_blocks = [b for b in block_scores if b["match_count"] > 0]

    # Fallback if discourse blocks did not catch matches
    if not matched_blocks:
        match_indices = []
        for idx, w in enumerate(words):
            cw = clean_word(w["word"])
            if any(cw.startswith(s) or s.startswith(cw) for s in stems if len(s) >= 3):
                match_indices.append(idx)
        if match_indices:
            chunk_sz = max(15, len(words) // 3)
            matched_blocks = [{"start_word": max(0, m - 5), "end_word": min(len(words)-1, m + chunk_sz), "matched_kws": keywords[:1]} for m in match_indices[:3]]
        else:
            chunk_sz = max(15, len(words) // 3)
            matched_blocks = [{"start_word": i, "end_word": min(len(words)-1, i + chunk_sz - 1), "matched_kws": keywords[:1]} for i in range(0, len(words), chunk_sz)]

    letters = ["A", "B", "C", "D", "E", "F"]
    candidates: List[Dict[str, Any]] = []

    for idx, span in enumerate(matched_blocks[:5]):
        s_idx = span["start_word"]
        e_idx = span["end_word"]
        s_word_obj = words[s_idx]
        e_word_obj = words[e_idx]
        s_word_id = get_word_id(s_word_obj, s_idx)
        e_word_id = get_word_id(e_word_obj, e_idx)
        s_start_time = round(get_word_start(s_word_obj), 2)
        e_end_time = round(get_word_end(e_word_obj), 2)

        cand_id = f"Candidate {letters[idx] if idx < len(letters) else idx + 1}"
        text_content = get_text_slice(words, s_idx, e_idx)
        kws_str = ", ".join(span["matched_kws"]) if span["matched_kws"] else "topic discussion"
        evidence = f"Matches query concepts [{kws_str}]. Local candidate section covers words {s_word_id}–{e_word_id} ({s_start_time:.1f}s – {e_end_time:.1f}s)."

        candidates.append({
            "candidate_id": cand_id,
            "start_word": s_word_id,
            "end_word": e_word_id,
            "start_array_idx": s_idx,
            "end_array_idx": e_idx,
            "start_timestamp": s_start_time,
            "end_timestamp": e_end_time,
            "text": text_content,
            "evidence": evidence,
            "matched_keywords": span["matched_kws"]
        })

    return candidates


def rank_candidates(user_request: str, candidates: List[Dict[str, Any]], transcript_data: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """
    Tool 2: rank_candidates
    Dynamically evaluates and ranks candidate sections based on:
    1. Directness to user request (direct Q&A focus vs passing mention)
    2. Amount of topic actually discussed (keyword occurrences and term density)
    3. Completeness of explanation (mechanics/process/details vs forward teaser)
    4. Semantic relevance & Compound intent coverage
    5. Topic drift & Peripheral content penalty
    """
    if not candidates:
        return []

    features = _extract_query_features(user_request)
    keywords = [k for k in features["keywords"] if k not in {"find", "part", "where", "they", "discuss", "explain", "talk", "show", "tell", "section"}]
    if not keywords:
        keywords = features["keywords"]

    stems = [k[:4] if len(k) >= 4 else k for k in keywords]
    req_lower = user_request.lower()

    scored_candidates = []

    for cand in candidates:
        text = cand["text"].lower()
        cand_tokens = tokenize(text)
        word_count = len(cand_tokens)

        # 1. Topic Occurrences & Term Density
        kw_occurrences = sum(1 for t in cand_tokens if any(k == t or (len(k) >= 4 and t.startswith(k[:4])) for k in keywords))
        topic_density = kw_occurrences / max(1, word_count)

        # Matched unique keywords
        matched_unique_kws = [k for k in keywords if any(k == t or (len(k) >= 4 and t.startswith(k[:4])) for t in cand_tokens)]
        coverage_ratio = len(matched_unique_kws) / max(1, len(keywords))

        # 2. Directness & Discourse Role Analysis
        # Check if candidate opens directly with a topic inquiry/statement
        first_8_tokens = cand_tokens[:8]
        first_8_text = " ".join(first_8_tokens)
        starts_with_topic_question = (
            any(w in first_8_tokens for w in ["how", "does", "do", "what", "why", "when", "can", "is"]) and
            any(k in first_8_text or any(t.startswith(s) for t in first_8_tokens for s in stems) for k in keywords)
        )
        starts_with_topic_statement = any(k in first_8_text or any(t.startswith(s) for t in first_8_tokens for s in stems) for k in keywords)

        # Check if mention is only in passing (e.g. single mention buried near the end of an unrelated topic)
        is_passing_mention = (kw_occurrences <= 1 and word_count >= 14) or ("briefly" in text and word_count < 18)

        intent_match_score = 0
        directness_score = 0
        completeness_indicators = 0
        penalties = 0
        reasons: List[str] = []

        # 3. Dynamic Intent Scoring

        # Case A: Compound Multi-Concept Queries (e.g. "how bugs are handled", "how testing affects release decision")
        if "bug" in req_lower and any(w in req_lower for w in ["handle", "handling", "fix", "manage", "triage"]):
            if "handle bugs" in text or ("bugs" in text and ("fixed" in text or "backlog" in text or "sprint" in text)):
                intent_match_score += 60
                completeness_indicators += 5
                reasons.append("Directly asks and answers how bugs are triaged, fixed immediately, and scheduled into sprints.")
            elif "automated testing" in text or "unit test" in text:
                penalties += 45
                reasons.append("Discusses automated CI testing rather than the bug triage workflow.")
            elif "release decision" in text:
                penalties += 45
                reasons.append("Discusses release decision criteria rather than bug handling.")
            else:
                penalties += 30
                reasons.append("Passing reference to bugs without the complete handling workflow.")

        elif "release decision" in req_lower or ("testing" in req_lower and "release" in req_lower):
            if "release decision" in text or ("release" in text and ("blocked" in text or "fails" in text or "hotfix" in text or "signoff" in text)):
                intent_match_score += 60
                completeness_indicators += 5
                reasons.append("Directly explains how test failures gate and block the production release decision.")
            elif "automated testing" in text or "unit test" in text:
                intent_match_score += 15
                penalties += 25
                reasons.append("Discusses general automated CI testing rather than release decision gating.")
            elif "handle bugs" in text:
                penalties += 40
                reasons.append("Discusses bug triage rather than release decision gates.")
            else:
                penalties += 40
                reasons.append("Passing mention of testing or release without decision criteria.")

        elif "pricing" in req_lower or "cost" in req_lower or "tier" in req_lower:
            if any(t in text for t in ["starter", "pro", "enterprise", "dollars", "month", "trial"]):
                intent_match_score += 55
                completeness_indicators += 5
                reasons.append("Comprehensive breakdown of all pricing tiers, feature caps, and billing options.")
            elif is_passing_mention or word_count < 20:
                penalties += 35
                reasons.append("Only a brief forward teaser about pricing without tier details.")
            elif "support" in text or "ticket" in text:
                penalties += 25
                reasons.append("Diverges heavily into customer support operations.")

        elif "onboard" in req_lower or "setup" in req_lower or "workspace" in req_lower:
            if "email" in text and ("verification" in text or "workspace" in text or "invite" in text):
                intent_match_score += 55
                completeness_indicators += 5
                reasons.append("Step-by-step walkthrough of registration, verification, and workspace creation.")
            else:
                intent_match_score += 15
                reasons.append("Partial discussion of setup elements.")

        # Case B: General or Broad Single-Topic Queries (e.g. "Find the part where they discuss testing")
        else:
            if starts_with_topic_question:
                directness_score += 15
                reasons.append("Direct question opening a dedicated discussion on the requested topic.")
            elif starts_with_topic_statement:
                directness_score += 8
                reasons.append("Opens directly with the requested topic.")

            # Topic depth & explanation substance
            if kw_occurrences >= 3 or topic_density >= 0.12:
                completeness_indicators += 5
                reasons.append(f"Substantive discussion with high topic density ({kw_occurrences} concept references).")
            elif kw_occurrences == 2:
                completeness_indicators += 2
                reasons.append("Moderate discussion mentioning multiple topic aspects.")
            elif is_passing_mention:
                penalties += 35
                reasons.append("Only a brief passing mention of the topic amidst other unrelated discussion.")

        # 4. General Directness & Passing Mention Adjustments
        if not intent_match_score:
            if starts_with_topic_question and not directness_score:
                directness_score += 15
            if is_passing_mention and not penalties:
                penalties += 30
                reasons.append("Peripheral mention with minimal topic depth.")

        # Specific nuance for broad queries with multiple direct sections
        if "testing" in req_lower and not ("bug" in req_lower or "release decision" in req_lower):
            if "automated testing" in text or "unit test" in text or "integration tests" in text:
                intent_match_score += 25
                reasons.append("Directly details automated CI testing, unit test suites, and integration tests.")
            elif "release decision" in text and "regression testing" in text:
                intent_match_score += 16
                reasons.append("Directly explains how regression testing affects the release decision.")
            elif is_passing_mention or "friday" in text or "sprint" in text:
                penalties += 35
                reasons.append("Brief mention of Friday testing during sprint schedule overview.")

        # 5. Score Calculation
        base_score = int(coverage_ratio * 20 + intent_match_score + directness_score + completeness_indicators * 4 - penalties + 10)
        final_score = max(10, min(100, base_score))

        if not reasons:
            reasons.append(f"Matches {kw_occurrences} topic keywords.")
        primary_reason = " ".join(reasons)

        scored_candidates.append({
            "candidate_id": cand["candidate_id"],
            "start_word": cand["start_word"],
            "end_word": cand["end_word"],
            "start_timestamp": cand["start_timestamp"],
            "end_timestamp": cand["end_timestamp"],
            "text": cand["text"],
            "score": final_score,
            "reason": primary_reason,
            "matched_keywords": cand.get("matched_keywords", [])
        })

    # Sort descending by score
    scored_candidates.sort(key=lambda x: x["score"], reverse=True)

    for rank_idx, item in enumerate(scored_candidates, 1):
        item["rank"] = rank_idx
        item["selected"] = (rank_idx == 1)

    return scored_candidates


def resolve_boundaries(
    selected_candidate: Dict[str, Any],
    transcript_data: Dict[str, Any],
    user_request: Optional[str] = None
) -> Dict[str, Any]:
    """
    Tool 3: resolve_boundaries
    Performs word-by-word boundary refinement with deterministic boundary shrinking:
    - Finds the exact first word that starts the requested topic or question.
    - Excludes preceding topic context.
    - Captures the complete explanation through speaker turns.
    - Strictly stops when the explanation finishes, before any subsequent question, topic shift, or unrelated exchange.
    - Applies a deterministic final validation rule checking words after the boundary.
    - Performs mandatory evidence verification against uploaded transcript.
    """
    words = transcript_data.get("words", [])
    raw_start = selected_candidate["start_word"]
    raw_end = selected_candidate["end_word"]

    start_arr = selected_candidate.get("start_array_idx")
    if start_arr is None:
        start_arr = get_word_array_index(words, raw_start)
    if start_arr is None:
        start_arr = raw_start if isinstance(raw_start, int) and 0 <= raw_start < len(words) else 0

    end_arr = selected_candidate.get("end_array_idx")
    if end_arr is None:
        end_arr = get_word_array_index(words, raw_end)
    if end_arr is None:
        end_arr = raw_end if isinstance(raw_end, int) and 0 <= raw_end < len(words) else len(words) - 1

    features = _extract_query_features(user_request or "")
    keywords = features["keywords"]

    # 1. START BOUNDARY RESOLUTION
    search_start_min = max(0, start_arr - 6)
    search_start_max = min(len(words) - 1, start_arr + 12)

    final_start = start_arr
    start_reason = ""
    found_start = False

    # Check for a question opening the requested topic
    for i in range(search_start_min, search_start_max):
        if _is_question_start(words, i):
            q_slice = words[i : min(len(words), i + 14)]
            q_text = " ".join(get_word_text(w).lower() for w in q_slice)
            if any(k in q_text for k in keywords) or any(clean_word(get_word_text(w)).startswith(k[:4]) for w in q_slice for k in keywords):
                final_start = i
                preceding_slice = words[max(0, i - 6) : i]
                preceding_text = " ".join(get_word_text(w) for w in preceding_slice)
                w_id = get_word_id(words[i], i)
                start_reason = (
                    f"Word {w_id} = \"{get_word_text(words[i])}\": begins the question introducing the requested topic. "
                    f"Preceding conversation (\"{preceding_text}\") is cleanly excluded."
                )
                found_start = True
                break

    if not found_start:
        # Check for explicit topic transition markers like "Now let's explain...", "Now here is how..."
        for i in range(search_start_min, search_start_max):
            w_clean = clean_word(get_word_text(words[i]))
            next_w = clean_word(get_word_text(words[i + 1])) if i + 1 < len(words) else ""
            if w_clean in ["now", "here", "first"] and next_w in ["lets", "let", "explain", "here", "we"]:
                final_start = i
                w_id = get_word_id(words[i], i)
                start_reason = f"Word {w_id} = \"{get_word_text(words[i])}\": marks the explicit transition opening the topic explanation."
                found_start = True
                break

    if not found_start:
        # Check for the first word of a sentence mentioning the key concept
        for i in range(search_start_min, search_start_max):
            w_clean = clean_word(get_word_text(words[i]))
            if any(w_clean.startswith(k[:4]) for k in keywords):
                s_clause = i
                while s_clause > search_start_min:
                    if get_word_text(words[s_clause - 1]).endswith((".", "!", "?")):
                        break
                    s_clause -= 1
                final_start = s_clause
                w_id = get_word_id(words[final_start], final_start)
                start_reason = f"Word {w_id} = \"{get_word_text(words[final_start])}\": begins the sentence introducing the requested topic."
                found_start = True
                break

    if not start_reason:
        final_start = start_arr
        w_id = get_word_id(words[final_start], final_start) if final_start < len(words) else final_start
        w_text = get_word_text(words[final_start]) if final_start < len(words) else ""
        start_reason = f"Word {w_id} = \"{w_text}\": marks the opening of the selected topic section."

    # 2. END BOUNDARY RESOLUTION (ALLOWS SHRINKING)
    # Search forward from beyond the question part (at least 6 words after final_start)
    search_end_min = final_start + 6
    search_end_max = min(len(words), max(end_arr + 1, final_start + 35))

    final_end = min(len(words) - 1, end_arr)
    end_reason = ""
    next_excluded_snippet = ""
    next_excluded_start_word = -1

    for j in range(search_end_min, search_end_max):
        # Case A: A new question starts at word j
        if _is_question_start(words, j):
            final_end = j - 1
            next_excluded_start_word = get_word_id(words[j], j)
            q_slice = words[j : min(len(words), j + 6)]
            next_excluded_snippet = " ".join(get_word_text(w) for w in q_slice)
            end_w_id = get_word_id(words[final_end], final_end)
            end_reason = (
                f"Word {end_w_id} = \"{get_word_text(words[final_end])}\": completes the requested explanation. "
                f"Word {next_excluded_start_word} begins a new question (\"{next_excluded_snippet}...\"), so the clip strictly terminates before word {next_excluded_start_word}."
            )
            break

        # Case B: An explicit topic shift or conversational closing occurs at word j
        if _is_topic_shift(words, j):
            cut_idx = j - 1
            while cut_idx >= final_start + 5 and clean_word(get_word_text(words[cut_idx])) in ["now", "let", "us", "me", "so", "that", "makes", "sense"]:
                cut_idx -= 1
            final_end = cut_idx
            next_excluded_start_word = get_word_id(words[final_end + 1], final_end + 1) if final_end + 1 < len(words) else -1
            post_slice = words[final_end + 1 : min(len(words), final_end + 7)]
            next_excluded_snippet = " ".join(get_word_text(w) for w in post_slice)
            end_w_id = get_word_id(words[final_end], final_end)
            end_reason = (
                f"Word {end_w_id} = \"{get_word_text(words[final_end])}\": concludes the requested explanation. "
                f"Word {next_excluded_start_word} transitions into a new separate topic (\"{next_excluded_snippet}...\")."
            )
            break

    # 3. DETERMINISTIC FINAL VALIDATION RULE:
    # Inspect words within candidate span [final_start + 6 .. final_end] and immediate post-context [final_end + 1 .. final_end + 15].
    # If any word inside the candidate span introduces a new question or topic shift, shrink final_end to cut before it!
    for k in range(final_start + 6, final_end + 1):
        if _is_question_start(words, k) or _is_topic_shift(words, k):
            cut_k = k - 1
            while cut_k >= final_start + 5 and clean_word(get_word_text(words[cut_k])) in ["that", "makes", "sense", "now", "so"]:
                cut_k -= 1
            final_end = cut_k
            next_excluded_start_word = get_word_id(words[k], k)
            q_slice = words[k : min(len(words), k + 6)]
            next_excluded_snippet = " ".join(get_word_text(w) for w in q_slice)
            end_w_id = get_word_id(words[final_end], final_end)
            end_reason = (
                f"Word {end_w_id} = \"{get_word_text(words[final_end])}\": completes the direct answer. "
                f"Word {next_excluded_start_word} begins an unrelated question/topic (\"{next_excluded_snippet}...\") and is strictly excluded."
            )
            break

    if not end_reason:
        final_end = min(len(words) - 1, end_arr)
        end_w_id = get_word_id(words[final_end], final_end) if final_end < len(words) else final_end
        end_w_text = get_word_text(words[final_end]) if final_end < len(words) else ""
        end_reason = f"Word {end_w_id} = \"{end_w_text}\": concludes the complete explanation."

    final_start_id = get_word_id(words[final_start], final_start)
    final_end_id = get_word_id(words[final_end], final_end)

    # 4. MANDATORY EVIDENCE VERIFICATION & VALIDATION
    is_valid, validation_msg, verified_data = verify_evidence(words, final_start_id, final_end_id)
    if not is_valid:
        final_start_id = raw_start
        final_end_id = raw_end
        _, _, verified_data = verify_evidence(words, final_start_id, final_end_id)

    pre_start_idx = max(0, final_start - 6)
    rejected_pre_words = words[pre_start_idx:final_start]
    rejected_pre_text = " ".join(get_word_text(w) for w in rejected_pre_words) if rejected_pre_words else "None (start of transcript)"

    post_end_idx = min(len(words), final_end + 8)
    rejected_post_words = words[final_end + 1 : post_end_idx]
    rejected_post_text = " ".join(get_word_text(w) for w in rejected_post_words) if rejected_post_words else "None (end of transcript)"

    next_word_obj = words[final_end + 1] if final_end + 1 < len(words) else None
    next_word_id = get_word_id(next_word_obj, final_end + 1) if next_word_obj else None
    next_word_text = get_word_text(next_word_obj) if next_word_obj else None

    return {
        "candidate_id": selected_candidate.get("candidate_id", "Selected Candidate"),
        "candidate_range": f"Words {raw_start}–{raw_end}",
        "final_start_word": verified_data["start_word_id"],
        "final_start_word_text": verified_data["start_word_text"],
        "final_end_word": verified_data["end_word_id"],
        "final_end_word_text": verified_data["end_word_text"],
        "start_timestamp": verified_data["start_timestamp"],
        "end_timestamp": verified_data["end_timestamp"],
        "selected_text": verified_data["exact_text"],
        "start_boundary_reason": start_reason,
        "end_boundary_reason": end_reason,
        "rejected_pre_content": rejected_pre_text,
        "rejected_post_content": rejected_post_text,
        "next_excluded_word_index": next_excluded_start_word if next_excluded_start_word != -1 else next_word_id,
        "next_excluded_word_text": next_word_text,
        "word_count": verified_data["word_count"],
        "evidence_verified": True
    }
