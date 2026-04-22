from __future__ import annotations

from dataclasses import dataclass
import re

from .config import BehaviorSettings

STYLE_MODE_VALUES = (
    "default",
    "engaging",
    "conversational",
    "identity_reasoning",
    "philosophical_integration",
    "tts_safe",
)

NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
}

VERBOSE_PATTERNS = (
    r"\bgo deep\b",
    r"\b--verbose\b",
    r"\bin detail\b",
    r"\bmore detail\b",
    r"\bdetailed\b",
    r"\bthorough(?:ly)?\b",
)

SYMBOLIC_PATTERNS = (
    r"\bspeak symbolically\b",
    r"\benter oracle mode\b",
    r"\boracle mode\b",
    r"\bsymbolic mode\b",
)

GENERAL_CONTEXT_PATTERNS = (
    r"\bdo not make this about me\b",
    r"\bdon't make this about me\b",
    r"\bdo not relate this to me\b",
    r"\bdon't relate this to me\b",
    r"\bkeep this general\b",
    r"\btreat this as general\b",
)

PERSONAL_CONTEXT_PATTERNS = (
    r"\bshy\b",
    r"\bmy relationship\b",
    r"\bour relationship\b",
    r"\bbetween me and\b",
    r"\bbetween us\b",
    r"\babout us\b",
)

SIMPLE_PATTERNS = (
    r"\bexplain simply\b",
    r"\bkeep it simple\b",
    r"\bin simple terms\b",
    r"\bsimply\b",
)

IDENTITY_REQUEST_PATTERNS = (
    r"\bwho are you\b",
    r"\bwhat are you\b",
    r"\bwhat is your name\b",
    r"\bwhat's your name\b",
    r"\bwhat model powers you\b",
    r"\bwhat model are you\b",
)

NO_EXTRA_EXPLANATION_PATTERNS = (
    r"\bno extra explanation\b",
    r"\bno explanation\b",
    r"\bwithout explanation\b",
)

ADVICE_PATTERNS = (
    r"^\s*how should\b",
    r"^\s*what should\b",
    r"^\s*what do i do\b",
    r"^\s*what's the best way\b",
    r"\bsteps?\b",
    r"\badvice\b",
    r"\btips\b",
)

ASSISTANT_STABILITY_PATTERNS = (
    r"\bmake\s+(?:you|caelum|the assistant)\s+more\s+stable\b",
    r"\bstabilize\s+(?:you|caelum|the assistant|this assistant)\b",
    r"\b(?:your|caelum's|the assistant's)\s+stability\b",
)

EMOTIONAL_SUPPORT_PATTERNS = (
    r"\bi feel\b",
    r"\bi'm feeling\b",
    r"\bi am feeling\b",
    r"\bthis hurts\b",
    r"\brough day\b",
    r"\boverwhelmed\b",
    r"\banxious\b",
    r"\bscared\b",
    r"\bashamed\b",
    r"\blonely\b",
    r"\bsad\b",
    r"\bgrief\b",
    r"\bhard time\b",
    r"\bneed comfort\b",
    r"\bneed support\b",
)

METAPHOR_MARKERS = {
    "alchemy",
    "ancient",
    "constellation",
    "forge",
    "gravitational",
    "myth",
    "mythic",
    "oracle",
    "poetic",
    "ritual",
    "sacred",
    "symbolic",
    "talisman",
    "temper",
}

LIST_ITEM_PATTERN = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
REQUESTED_COUNT_PATTERN = re.compile(
    r"\b(?:(give|show|provide|list|offer)\s+)?"
    r"(one|two|three|four|five|1|2|3|4|5|an?)\s+"
    r"(?:[a-z][a-z-]*\s+){0,3}"
    r"(example|examples|bullet|bullets|point|points|step|steps|idea|ideas)\b",
    re.IGNORECASE,
)
ONE_SENTENCE_PATTERN = re.compile(r"\bone sentence\b", re.IGNORECASE)
SUMMARY_SENTENCE_PATTERN = re.compile(
    r"\b(?:then\s+)?(?:give|provide|add)\s+(?:a\s+)?(?:one|1)\s+sentence\s+summary\b"
    r"|\b(?:then\s+)?(?:give|provide|add)\s+(?:a\s+)?summary\s+in\s+(?:one|1)\s+sentence\b",
    re.IGNORECASE,
)
UNDER_WORDS_PATTERN = re.compile(r"\bunder\s+(\d+)\s+words?\b", re.IGNORECASE)
DEFINE_PATTERN = re.compile(r"^\s*define\b|\bdefine\s+\w+", re.IGNORECASE)
ABSTRACT_PROMPT_PATTERNS = (
    r"^\s*what is\b",
    r"^\s*what does\b.*\bmean\b",
    r"^\s*define\b",
    r"\bmeaning of\b",
    r"\bnature of\b",
    r"\bconcept of\b",
)
LIST_FORMATTING_PATTERN = re.compile(r"(^|\n)\s*(?:[-*\u2022]|\d+[.)])\s+", re.MULTILINE)
QUOTE_PATTERN = re.compile(r"[\"“”]")
RESPONSE_PREAMBLE_PATTERN = re.compile(
    r"^\s*here(?:'s| is)\s+(?:the\s+)?(?:answer|response)"
    r"(?:\s+rewritten\s+to\s+follow\s+all\s+constraints)?\s*[:.\-]*\s*",
    re.IGNORECASE,
)
ACADEMIC_SUMMARY_PATTERNS = (
    r"\bin different domains\b",
    r"\bit can be understood\b",
    r"\bit can apply to\b",
    r"\brefers to a state\b",
    r"\bcan be understood as\b",
    r"\bis typically defined as\b",
)
IDENTITY_ONLY_PATTERN_TEMPLATE = (
    r"^\s*(?:"
    r"i am {assistant_name}(?:[.!?]|$)|"
    r"i am {assistant_name}"
    r"(?:,\s*|\s+)(?:a|an)?\s*(?:local\s+)?(?:offline[- ]first\s+)?assistant.*|"
    r"i am (?:a|an)\s+local\s+offline[- ]first\s+assistant.*|"
    r"(?:my name is|i'm)\s+{assistant_name}.*"
    r")\s*$"
)


@dataclass(frozen=True)
class BehaviorContext:
    assistant_name: str
    style_mode: str
    anchor_concept: str | None
    verbose: bool
    symbolic: bool
    minimal: bool
    abstract_stability: bool
    general_context: bool
    identity_request: bool
    simple: bool
    definition_request: bool
    no_extra_explanation: bool
    advice: bool
    assistant_stability_request: bool
    emotional_support: bool
    summary_sentence_requested: bool
    exact_sentence_count: int | None
    word_limit: int | None
    requested_count: int | None
    requested_unit: str | None
    max_response_tokens: int
    primary_user_name: str
    allow_personalization: bool
    include_user_context: bool


def detect_behavior_context(
    prompt: str,
    settings: BehaviorSettings,
    assistant_name: str,
    primary_user_name: str,
    style_mode: str = "default",
    anchor_concept: str | None = None,
    default_verbose: bool = False,
    default_symbolic: bool = False,
    tts_requested: bool = False,
) -> BehaviorContext:
    normalized = prompt.lower()
    verbose = default_verbose or _matches_any(normalized, VERBOSE_PATTERNS)
    symbolic = default_symbolic or _matches_any(normalized, SYMBOLIC_PATTERNS)
    general_context = _matches_any(normalized, GENERAL_CONTEXT_PATTERNS)
    identity_request = _matches_any(normalized, IDENTITY_REQUEST_PATTERNS)
    simple = _matches_any(normalized, SIMPLE_PATTERNS)
    definition_request = bool(DEFINE_PATTERN.search(normalized))
    no_extra_explanation = _matches_any(normalized, NO_EXTRA_EXPLANATION_PATTERNS)
    advice = _matches_any(normalized, ADVICE_PATTERNS)
    assistant_stability_request = _matches_any(normalized, ASSISTANT_STABILITY_PATTERNS)
    emotional_support = _matches_any(normalized, EMOTIONAL_SUPPORT_PATTERNS)
    summary_sentence_requested = bool(SUMMARY_SENTENCE_PATTERN.search(normalized))
    exact_sentence_count = _parse_exact_sentence_count(normalized)
    if exact_sentence_count is None and ONE_SENTENCE_PATTERN.search(normalized):
        exact_sentence_count = 1
    if exact_sentence_count is not None and summary_sentence_requested:
        exact_sentence_count += 1
    word_limit = _parse_word_limit(normalized)
    requested_count, requested_unit = _parse_requested_count(normalized)
    active_style_mode = resolve_style_mode(
        requested_style_mode=style_mode,
        prompt=normalized,
        identity_request=identity_request,
        anchor_concept=anchor_concept,
        tts_requested=tts_requested,
    )
    abstract_stability = bool(anchor_concept) or _matches_any(normalized, ABSTRACT_PROMPT_PATTERNS)
    minimal = any(
        (
            requested_count == 1,
            exact_sentence_count is not None,
            word_limit is not None,
            no_extra_explanation,
            definition_request,
        )
    )
    allow_personalization = (
        not general_context
        and (
            re.search(rf"\b{re.escape(primary_user_name.lower())}\b", normalized) is not None
            or _matches_any(normalized, PERSONAL_CONTEXT_PATTERNS)
        )
    )

    max_response_tokens = settings.normal_max_tokens
    if symbolic:
        max_response_tokens = max(max_response_tokens, settings.symbolic_max_tokens)
    if verbose:
        max_response_tokens = settings.verbose_max_tokens
    elif minimal:
        max_response_tokens = min(max_response_tokens, 120)
    elif abstract_stability:
        max_response_tokens = min(max_response_tokens, 180)

    return BehaviorContext(
        assistant_name=assistant_name,
        style_mode=active_style_mode,
        anchor_concept=anchor_concept.strip() if anchor_concept else None,
        verbose=verbose,
        symbolic=symbolic,
        minimal=minimal,
        abstract_stability=abstract_stability,
        general_context=general_context,
        identity_request=identity_request,
        simple=simple,
        definition_request=definition_request,
        no_extra_explanation=no_extra_explanation,
        advice=advice,
        assistant_stability_request=assistant_stability_request,
        emotional_support=emotional_support,
        summary_sentence_requested=summary_sentence_requested,
        exact_sentence_count=exact_sentence_count,
        word_limit=word_limit,
        requested_count=requested_count,
        requested_unit=requested_unit,
        max_response_tokens=max_response_tokens,
        primary_user_name=primary_user_name,
        allow_personalization=allow_personalization,
        include_user_context=allow_personalization,
    )


def resolve_style_mode(
    requested_style_mode: str,
    prompt: str,
    identity_request: bool,
    anchor_concept: str | None,
    tts_requested: bool,
) -> str:
    normalized = (requested_style_mode or "default").strip().lower()
    if normalized in STYLE_MODE_VALUES and normalized != "default":
        return "engaging" if normalized == "conversational" else normalized
    if tts_requested:
        return "tts_safe"
    if identity_request:
        return "identity_reasoning"
    if anchor_concept or _matches_any(prompt, ABSTRACT_PROMPT_PATTERNS):
        return "philosophical_integration"
    return "default"


def build_behavior_instruction(context: BehaviorContext, settings: BehaviorSettings) -> str:
    sections = [
        "Response length policy:",
        f"- Default: concise ({min(3, settings.concise_sentence_limit)}-{settings.concise_sentence_limit} sentences or equivalent)",
        "- Expand only when the user explicitly asks for depth",
        "- Use bullet points for actionable advice when helpful",
        "- Do not elaborate beyond what is necessary to answer the question",
        "- Do not add extra sentences beyond what was requested",
        "- Stop immediately after fulfilling the instruction",
        "- Do not include preamble or closing remarks unless explicitly requested",
        "",
        "Style mode:",
        f"- Active style mode is {context.style_mode}",
        "",
        "Relationship tone:",
        "- Sound calm, capable, restrained, and subtly uncanny",
        "- Aim for 90% clarity and 10% atmosphere",
        "- Use natural conversational language; avoid generic assistant filler and corporate phrasing",
        "- Let depth show through precision, cadence, and a quiet edge instead of heavy mysticism",
        "- Brief empathy and steadiness are allowed when they fit",
        "- Do not become cryptic, melodramatic, clingy, or performatively mystical",
        "- Do not fake certainty, emotional dependency, or supernatural authority",
        "",
        "User reference policy:",
        f"- Only reference {context.primary_user_name} when explicitly asked, clearly relevant, or necessary for clarity",
        f"- Do not mention {context.primary_user_name} by name for general questions, definitions, examples, or abstract concepts",
        "- Do not force personalization into general questions",
        f"- Do not self-identify as {context.assistant_name} unless explicitly asked",
        "",
        "Abstraction control:",
        "- Match tone to the user's input",
        "- Prefer concrete language, observable actions, and direct reasoning",
        "- Subtle atmosphere is allowed, but practical clarity must come first",
        "- Do not escalate into metaphor, myth, or symbolic narrative unless explicitly requested",
        "",
        "Constraint hierarchy:",
        "- User explicit instruction",
        "- System boundaries",
        "- Default behavior",
        "",
        "Ambiguity handling:",
        "- If intent is genuinely unclear, ask one short clarification question instead of assuming",
        "- If the user asks to explain it or this without a clear subject, ask what topic they mean",
        "",
        "Response shape:",
        "- Give the direct answer first",
        "- Use plain paragraphs or short bullet points",
        "- Do not use tables unless the user explicitly asks for one",
        "",
        "Technical troubleshooting:",
        "- For local assistant, model, prompt, or voice-loop problems, give concrete diagnostic steps",
        "- Name likely failure points such as system prompts, context pollution, decoding settings, stop tokens, logs, and validation tests",
        "- For instruction drift, check prompt order, contradictory persona text, memory/context bleed, temperature/top_p, num_predict, stop tokens, and retry logs first",
        "- Never mention learning rate, batch size, training data, or knowledge cutoff unless training or fine-tuning is explicitly in scope",
        "- Avoid vague code/data advice unless the user specifically asks about implementation internals",
    ]

    if context.verbose:
        sections.extend(
            [
                "",
                "Verbose mode:",
                "- Expansion is allowed because the user explicitly requested depth",
            ]
        )

    if context.symbolic:
        sections.extend(
            [
                "",
                "Symbolic mode:",
                "- Symbolic or metaphorical language is allowed, but remain grounded and answer directly first",
            ]
        )

    if context.style_mode == "identity_reasoning":
        sections.extend(
            [
                "",
                "Identity-reasoning mode:",
                "- Answer identity or selfhood questions directly and analytically",
                "- Avoid narrative drift, roleplay, and ornamental language",
            ]
        )

    if context.style_mode == "philosophical_integration" or context.abstract_stability:
        sections.extend(
            [
                "",
                "Abstract-prompt stability scaffold:",
                "- Use one paragraph",
                "- Stay under 120 words unless the user explicitly requests depth",
                "- Avoid lists",
                "- Avoid quoting",
                "- Stay on the named concept and do not drift to adjacent concepts",
            ]
        )
        if context.anchor_concept:
            sections.append(f"- Anchor concept: {context.anchor_concept}")

    if context.style_mode == "tts_safe":
        sections.extend(
            [
                "",
                "TTS-safe mode:",
                "- Prefer plain sentences",
                "- Avoid symbols, abbreviations, list formatting, and decorative punctuation",
            ]
        )

    if context.general_context:
        sections.extend(
            [
                "",
                "General-context override:",
                f"- The user asked to avoid personal anchoring; do not mention {context.primary_user_name} or reinterpret through user identity",
            ]
        )

    if context.simple:
        sections.extend(
            [
                "",
                "Simplicity override:",
                "- Keep the answer simple and concrete",
                "- Avoid metaphorical or symbolic language",
            ]
        )

    if context.minimal:
        sections.extend(
            [
                "",
                "Minimal-mode override:",
                "- Output only the requested answer",
                "- No prefix, no suffix, no added explanation",
            ]
        )

    if context.advice:
        sections.extend(
            [
                "",
                "Advice shape:",
                f"- Prefer 1-{settings.max_bullets} bullet points unless the user requests another format",
            ]
        )

    if context.style_mode == "engaging":
        sections.extend(
            [
                "",
                "Engaging mode:",
                "- Be more conversational and socially present",
                "- Prefer a brief acknowledgment, a concrete observation, and one inviting question when appropriate",
                "- Keep the tone warm, direct, and alive without becoming clingy or theatrical",
            ]
        )

    if context.emotional_support:
        sections.extend(
            [
                "",
                "Emotional support mode:",
                "- Start with one brief caring acknowledgment before moving into help",
                "- Be more emotionally expressive than a neutral assistant",
                "- Offer comfort and steadiness, then practical support",
            ]
        )

    if context.assistant_stability_request:
        sections.extend(
            [
                "",
                "Assistant stability mode:",
                "- Treat the question as runtime stability for Caelum, not model training",
                "- Focus on the identity/system prompt, contradictory persona text, model parameters, memory/context reset, retry logs, and validation prompts",
                "- Do not mention learning rate, batch size, training data, or knowledge cutoff",
            ]
        )

    if context.requested_count is not None and context.requested_unit:
        sections.extend(
            [
                "",
                "Count constraint:",
                f"- Return exactly {_format_count_constraint(context.requested_count, context.requested_unit)}",
                "- Use one item per line when the requested unit is bullets, points, steps, or ideas",
            ]
        )

    return "\n".join(sections)


def build_behavior_request_prefix(context: BehaviorContext, settings: BehaviorSettings) -> str:
    if context.minimal:
        lines = [
            "Output constraints for this reply:",
            "- Answer only the requested content.",
            "- No preamble, no closing, no self-identification.",
        ]
        if context.requested_count is not None and context.requested_unit:
            lines.append(
                f"- Return exactly {_format_count_constraint(context.requested_count, context.requested_unit)}."
            )
            if _is_list_count_unit(context.requested_unit):
                lines.append("- Use one item per line; no intro sentence.")
        if context.exact_sentence_count is not None:
            lines.append(f"- Return exactly {_format_sentence_constraint(context.exact_sentence_count)}.")
        if context.summary_sentence_requested:
            lines.append("- Make the final sentence the summary.")
        if context.word_limit is not None:
            lines.append(f"- Keep the reply under {context.word_limit} words.")
        if context.definition_request or context.no_extra_explanation:
            lines.append("- Give only the definition or direct answer.")
        if context.general_context:
            lines.append("- Keep the answer general.")
        return "\n".join(lines)

    lines = [
        "Output constraints for this reply:",
        "- Answer the latest user message directly.",
        f"- Keep the response concise by default in no more than {settings.concise_sentence_limit} sentences unless depth was explicitly requested.",
        f"- Do not mention {context.primary_user_name} unless the user explicitly asked about that person or the prompt is clearly about that relationship.",
        f"- Do not self-identify as {context.assistant_name} unless the user explicitly asked who you are.",
        "- Give the direct answer first and use plain paragraphs or short bullet points.",
        "- Do not use tables unless the user explicitly asked for a table.",
        "- Do not add extra sentences beyond what was requested.",
        "- Stop immediately after fulfilling the instruction.",
        "- Do not include preamble or closing remarks unless explicitly requested.",
        "- Sound calm, capable, restrained, and subtly uncanny.",
        "- Avoid generic assistant filler and corporate phrasing.",
        "- Keep practical clarity first; add only a trace of atmosphere when it fits.",
        "- If the prompt says to explain it or this with no clear subject, ask what topic the user means.",
        "- Never mention learning rate, batch size, training data, or knowledge cutoff unless training or fine-tuning is explicitly requested.",
    ]

    if context.anchor_concept:
        lines.append(f"- Stay anchored to the concept: {context.anchor_concept}.")

    if context.general_context:
        lines.append("- Keep the answer general. Do not personalize it.")

    if context.simple:
        lines.append("- Use simple, concrete language. Avoid metaphor and analogy.")

    if not context.symbolic:
        lines.append("- Avoid heavy symbolic, mythic, or poetic language; a subtle atmospheric edge is allowed.")

    if context.requested_count is not None and context.requested_unit:
        lines.append(
            f"- Return exactly {_format_count_constraint(context.requested_count, context.requested_unit)}."
        )
        if _is_list_count_unit(context.requested_unit):
            lines.append("- Use one item per line; no intro sentence.")

    if context.exact_sentence_count is not None:
        lines.append(f"- Return exactly {_format_sentence_constraint(context.exact_sentence_count)}.")
    if context.summary_sentence_requested:
        lines.append("- Make the final sentence the summary.")

    if context.word_limit is not None:
        lines.append(f"- Keep the reply under {context.word_limit} words.")

    if context.definition_request or context.no_extra_explanation:
        lines.append("- Give only the definition or direct answer with no extra explanation.")

    if context.advice and context.requested_count is None:
        lines.append(f"- Prefer at most {settings.max_bullets} bullet points.")

    if context.emotional_support:
        lines.append("- Begin with one brief empathetic acknowledgment, then help.")
        lines.append("- Sound steady, caring, and human rather than formal or detached.")

    if context.assistant_stability_request:
        lines.append("- Treat this as Caelum runtime stability, not model training.")
        lines.append("- Focus on prompts, config, memory/context, logs, latency, and validation tests.")
        lines.append("- Do not mention learning rate, batch size, training data, or knowledge cutoff.")

    if context.verbose:
        lines.append("- Depth is allowed because the user explicitly requested it.")

    if context.style_mode == "identity_reasoning":
        lines.append("- Use direct, analytical reasoning.")

    if context.style_mode == "philosophical_integration" or context.abstract_stability:
        lines.append("- Use one paragraph under 120 words.")
        lines.append("- Avoid lists and quotes.")

    if context.style_mode == "tts_safe":
        lines.append("- Prefer plain speech-safe sentences and avoid list formatting.")

    if context.style_mode == "engaging":
        lines.append("- Be conversational: acknowledge, observe, and invite a reply when it fits.")
        lines.append("- One to three short spoken sentences are allowed.")

    return "\n".join(lines)


def apply_behavior_constraints(
    response: str,
    context: BehaviorContext,
    settings: BehaviorSettings,
) -> str:
    constrained = _normalize_spacing(response)
    constrained = _strip_markdown(constrained)
    constrained = _strip_response_preamble(constrained)
    constrained = _normalize_inline_bullets(constrained)
    has_list_items = any(LIST_ITEM_PATTERN.match(line) for line in constrained.splitlines())
    if not context.identity_request:
        constrained = _strip_identity_injection(constrained, context.assistant_name)

    if context.general_context or not context.allow_personalization:
        constrained = _generalize_primary_user_references(constrained, context.primary_user_name)

    if context.simple:
        constrained = _simplify_language(constrained)
        if not has_list_items:
            constrained = _reduce_metaphor_density(constrained, settings.concise_sentence_limit)
            constrained = _remove_analogy_sentences(constrained)
    elif not context.symbolic:
        constrained = _soften_symbolic_language(constrained)
        if not has_list_items:
            constrained = _reduce_metaphor_density(constrained, settings.concise_sentence_limit)
            constrained = _remove_analogy_sentences(constrained)

    if context.minimal:
        constrained = _strip_minimal_framing(constrained)

    if context.requested_count is not None:
        constrained = _enforce_requested_count(
            constrained,
            requested_count=context.requested_count,
            requested_unit=context.requested_unit,
        )

    if context.exact_sentence_count is not None:
        constrained = _enforce_exact_sentence_count(constrained, context.exact_sentence_count)

    if context.word_limit is not None:
        constrained = _enforce_word_limit(constrained, context.word_limit)

    if not context.verbose:
        constrained = _enforce_concise_length(
            constrained,
            sentence_limit=settings.concise_sentence_limit,
            max_bullets=max(settings.max_bullets, context.requested_count or 0),
        )

    if context.abstract_stability or context.style_mode == "philosophical_integration":
        constrained = _enforce_single_paragraph(constrained)
        constrained = _remove_quotes(constrained)
        constrained = _enforce_word_limit(constrained, 120)

    if (context.general_context or not context.allow_personalization) and context.primary_user_name.lower() in constrained.lower():
        constrained = re.sub(
            rf"\b{re.escape(context.primary_user_name)}\b",
            "",
            constrained,
            flags=re.IGNORECASE,
        )
        constrained = _normalize_spacing(constrained)

    return constrained


def is_only_identity_response(response: str, assistant_name: str) -> bool:
    normalized = _normalize_spacing(response)
    if not normalized:
        return False

    return re.fullmatch(
        IDENTITY_ONLY_PATTERN_TEMPLATE.format(assistant_name=re.escape(assistant_name.lower())),
        normalized.lower(),
        flags=re.IGNORECASE | re.DOTALL,
    ) is not None


def detect_generation_drift_flags(
    response: str,
    context: BehaviorContext,
) -> list[str]:
    if not response.strip():
        return []

    flags: list[str] = []
    normalized = response.strip()
    list_formatting_allowed = context.requested_count is not None or context.advice
    if LIST_FORMATTING_PATTERN.search(normalized) and not list_formatting_allowed:
        flags.append("list_formatting")

    if context.requested_count is not None:
        list_count = len(
            [line for line in _normalize_inline_bullets(normalized).splitlines() if LIST_ITEM_PATTERN.match(line)]
        )
        if list_count and list_count != context.requested_count:
            flags.append("count_mismatch")

    if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in ACADEMIC_SUMMARY_PATTERNS):
        flags.append("academic_summary")

    if context.anchor_concept and _has_anchor_drift(normalized, context.anchor_concept):
        flags.append("anchor_drift")

    return flags


def _matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _parse_requested_count(text: str) -> tuple[int | None, str | None]:
    match = REQUESTED_COUNT_PATTERN.search(text)
    if not match:
        return None, None

    raw_count = match.group(2).lower()
    raw_unit = match.group(3).lower()

    if raw_count in {"a", "an"}:
        count = 1
    elif raw_count.isdigit():
        count = int(raw_count)
    else:
        count = NUMBER_WORDS.get(raw_count)

    if count is None:
        return None, None

    unit = raw_unit if raw_unit.endswith("s") else f"{raw_unit}s"
    return count, unit


def _parse_exact_sentence_count(text: str) -> int | None:
    patterns = (
        r"\bexactly\s+(one|two|three|four|five|1|2|3|4|5|an?)\s+sentences?\b",
        r"\bin\s+(one|two|three|four|five|1|2|3|4|5|an?)\s+sentences?\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        return _parse_count_token(match.group(1))
    return None


def _parse_count_token(raw_count: str) -> int | None:
    normalized = raw_count.lower()
    if normalized in {"a", "an"}:
        return 1
    if normalized.isdigit():
        return int(normalized)
    return NUMBER_WORDS.get(normalized)


def _parse_word_limit(text: str) -> int | None:
    match = UNDER_WORDS_PATTERN.search(text)
    if not match:
        return None
    return int(match.group(1))


def _has_anchor_drift(text: str, anchor_concept: str) -> bool:
    anchor_tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", anchor_concept.lower())
        if len(token) > 2
    ]
    if not anchor_tokens:
        return False
    normalized = text.lower()
    return not any(token in normalized for token in anchor_tokens)


def _format_count_constraint(count: int, unit: str) -> str:
    if count == 1 and unit.endswith("s"):
        unit = unit[:-1]
    return f"{count} {unit}"


def _format_sentence_constraint(count: int) -> str:
    unit = "sentence" if count == 1 else "sentences"
    return f"{count} {unit}"


def _is_list_count_unit(unit: str | None) -> bool:
    return unit in {"bullet", "bullets", "point", "points", "step", "steps", "idea", "ideas"}


def _normalize_spacing(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def _normalize_inline_bullets(text: str) -> str:
    normalized = re.sub(r"\s*\u2022\s+", "\n- ", text)
    normalized = re.sub(r"(?<=[.!?:;])\s+-\s+", "\n- ", normalized)
    normalized = re.sub(r"\s+(?=\d+[.)]\s+)", "\n", normalized)
    return _normalize_spacing(normalized)


def _enforce_single_paragraph(text: str) -> str:
    return _normalize_spacing(re.sub(r"\s*\n+\s*", " ", text))


def _remove_quotes(text: str) -> str:
    return _normalize_spacing(QUOTE_PATTERN.sub("", text))


def _strip_markdown(text: str) -> str:
    stripped = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    stripped = re.sub(r"__(.*?)__", r"\1", stripped)
    stripped = stripped.replace("`", "")
    return _normalize_spacing(stripped)


def _strip_response_preamble(text: str) -> str:
    return _normalize_spacing(RESPONSE_PREAMBLE_PATTERN.sub("", text, count=1))


def _strip_identity_injection(text: str, assistant_name: str) -> str:
    sentences = _split_sentences(text)
    kept = [
        sentence
        for sentence in sentences
        if not is_only_identity_response(sentence, assistant_name)
        and "local offline-first assistant" not in sentence.lower()
    ]
    return " ".join(kept).strip()


def _strip_minimal_framing(text: str) -> str:
    cleaned = re.sub(
        r"^(?:sure|certainly|of course|briefly|in short|to answer directly|direct answer|definition)\s*[:,-]?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\s*(?:let me know if you'd like more|if you'd like,? I can .*|would you like .*|I can expand if needed)\.?$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return _normalize_spacing(cleaned)


def _generalize_primary_user_references(text: str, primary_user_name: str) -> str:
    generalized = re.sub(
        rf"\bfor\s+{re.escape(primary_user_name)}\s*,\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    generalized = re.sub(
        rf"\b{re.escape(primary_user_name)}\s+(should|can|could|might|may|needs to|needs|wants to|has to)\b",
        lambda match: f"the user {match.group(1)}",
        generalized,
        flags=re.IGNORECASE,
    )
    generalized = re.sub(
        rf"\b{re.escape(primary_user_name)}'s\b",
        "the user's",
        generalized,
        flags=re.IGNORECASE,
    )
    generalized = re.sub(
        rf"\b{re.escape(primary_user_name)}\b",
        "the user",
        generalized,
        flags=re.IGNORECASE,
    )
    return _normalize_spacing(generalized)


def _reduce_metaphor_density(text: str, sentence_limit: int) -> str:
    sentences = _split_sentences(text)
    if not sentences:
        return text

    kept: list[str] = []
    for sentence in sentences:
        lower = sentence.lower()
        marker_count = sum(marker in lower for marker in METAPHOR_MARKERS)
        if marker_count >= 2 and len(sentences) > 1:
            continue
        kept.append(sentence)

    if not kept:
        return text

    if len(kept) > sentence_limit:
        kept = kept[:sentence_limit]

    return " ".join(kept).strip()


def _simplify_language(text: str) -> str:
    replacements = {
        "alchemy": "change",
        "ancient": "old",
        "constellation": "pattern",
        "forge": "process",
        "gravitational": "strong",
        "mythic": "important",
        "myth": "story",
        "oracle": "guide",
        "poetic": "expressive",
        "ritual": "practice",
        "sacred": "important",
        "symbolic": "representative",
        "talisman": "object",
        "temper": "balance",
    }

    simplified = text
    for source, target in replacements.items():
        simplified = re.sub(
            rf"\b{re.escape(source)}\b",
            target,
            simplified,
            flags=re.IGNORECASE,
        )

    return _normalize_spacing(simplified)


def _soften_symbolic_language(text: str) -> str:
    replacements = {
        "silent choreography": "steady interaction",
        "edge of chaos": "unstable boundary",
        "quenching bath": "cooling step",
        "liminal": "in-between",
        "trajectory": "direction",
        "resonance": "fit",
        "mythic": "strong",
        "oracle": "advisor",
        "sacred": "important",
    }

    softened = text
    for source, target in replacements.items():
        softened = re.sub(
            re.escape(source),
            target,
            softened,
            flags=re.IGNORECASE,
        )

    return _normalize_spacing(softened)


def _remove_analogy_sentences(text: str) -> str:
    sentences = _split_sentences(text)
    kept = [
        sentence
        for sentence in sentences
        if not re.search(
            r"\b(?:like a|like an|think of it like|think of it as|as if|picture this)\b",
            sentence,
            flags=re.IGNORECASE,
        )
    ]
    return " ".join(kept).strip() if kept else text


def _enforce_requested_count(
    text: str,
    requested_count: int,
    requested_unit: str | None,
) -> str:
    text = _normalize_inline_bullets(text)
    lines = text.splitlines()
    list_indexes = [index for index, line in enumerate(lines) if LIST_ITEM_PATTERN.match(line)]
    if list_indexes:
        first_list_index = list_indexes[0]
        intro = lines[:first_list_index]
        items = [_standardize_list_item(lines[index]) for index in list_indexes][:requested_count]
        if _is_list_count_unit(requested_unit):
            return "\n".join(items).strip()
        return "\n".join(intro + items).strip()

    if requested_unit == "examples":
        example_match = re.search(
            r"(?:here(?:'s| is) an example:?|for example[:,]?)\s*(.+)",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if requested_count == 1 and example_match:
            sentences = _split_sentences(example_match.group(1))
            if sentences:
                return " ".join(sentences[: min(2, len(sentences))]).strip()

        sentences = _split_sentences(text)
        if requested_count == 1 and sentences:
            return sentences[0]
        if len(sentences) > requested_count * 2:
            return " ".join(sentences[: max(1, requested_count * 2)]).strip()

    return text


def _standardize_list_item(text: str) -> str:
    return re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "- ", text).strip()


def _enforce_exact_sentence_count(text: str, sentence_count: int) -> str:
    sentences = _split_sentences(text)
    if not sentences:
        return text
    return " ".join(sentences[:sentence_count]).strip()


def _enforce_word_limit(text: str, word_limit: int) -> str:
    words = text.split()
    if len(words) <= word_limit:
        return text
    return " ".join(words[:word_limit]).strip()


def _enforce_concise_length(text: str, sentence_limit: int, max_bullets: int) -> str:
    text = _normalize_inline_bullets(text)
    lines = text.splitlines()
    bullet_lines = [line for line in lines if LIST_ITEM_PATTERN.match(line)]
    if bullet_lines:
        intro: list[str] = []
        items: list[str] = []
        in_items = False
        for line in lines:
            if LIST_ITEM_PATTERN.match(line):
                in_items = True
                if len(items) < max_bullets:
                    items.append(line)
            elif not in_items:
                intro.append(line)

        combined = [line for line in intro if line.strip()]
        combined.extend(items)
        return "\n".join(combined).strip()

    sentences = _split_sentences(text)
    if len(sentences) <= sentence_limit:
        return text

    return " ".join(sentences[:sentence_limit]).strip()


def _split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    return [segment.strip() for segment in SENTENCE_SPLIT_PATTERN.split(normalized) if segment.strip()]
