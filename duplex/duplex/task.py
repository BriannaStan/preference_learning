import json
from google.genai import types
from story.state import STATE_PARAMETERS, STATE_TOOL_NAME
from story.task import LIVE_SYSTEM_PROMPT, SYSTEM_PROMPT


TOOL_NAME = "report_turn"
PREFERENCE_TOOL_NAME = "update_preferences"
HYPOTHESIS_COUNT = 5

PREFERENCE_PARAMETERS = {
    "type": "object",
    "properties": {
        "key": {
            "type": "string",
            "description": "Stable preference key, such as response_length.",
        },
        "value": {
            "type": "string",
            "description": "The interaction preference to follow.",
        },
        "reason": {
            "type": "string",
            "description": "Conversation evidence supporting this preference.",
        },
    },
    "required": ["key", "value", "reason"],
}


def session_config(preferences):
    fn_decl = types.FunctionDeclaration(
        name=TOOL_NAME,
        description=(
            "Call report_turn once per turn. "
            "For SPEAK, put the English words Shutter should say in speech. "
            "For STAY_SILENT, use an empty string for speech."
        ),
        parameters_json_schema={
            "type": "object",
            "properties": {
                "speech": {"type": "string"},
                "action": {"type": "string", "enum": ["SPEAK", "STAY_SILENT"]},
            },
            "required": ["speech", "action"],
        },
    )
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=preferences_system_instruction(LIVE_SYSTEM_PROMPT, preferences),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        tools=[types.Tool(function_declarations=[fn_decl])],
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(disabled=True),
            activity_handling="NO_INTERRUPTION",
            turn_coverage="TURN_INCLUDES_ALL_INPUT",
        ),
    )


def single_call_feedback_config(count=HYPOTHESIS_COUNT):
    candidate = {
        "type": "object",
        "properties": {
            **PREFERENCE_PARAMETERS["properties"],
            "score": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["key", "value", "reason", "score"],
    }
    tool = types.FunctionDeclaration(
        name="assess_feedback",
        description="Return scored hypotheses to save the strongest one, or an empty list to save none.",
        parameters_json_schema={
            "type": "object",
            "properties": {
                "hypotheses": {"type": "array", "items": candidate},
            },
            "required": ["hypotheses"],
        },
    )
    return types.GenerateContentConfig(
        system_instruction=f"""
You interpret button feedback for Shutter, a robot facilitating a two-person
storytelling session. Given the dialogue timeline, accepted preferences, and
unresolved hypotheses, infer what interaction preference the latest button
press supports.

Consider up to {count} candidate explanations, combining new candidates with
still-plausible unresolved hypotheses. If an existing accepted preference was
violated or needs to be strengthened/revised based on this press, return an
updated version using the same key. Return an empty hypotheses list only if
the evidence is completely inconclusive. For each candidate, provide a stable
key, concrete behavior to follow, supporting reason from the dialogue, and a
score from 0 to 1.
""".strip(),
        tools=[types.Tool(function_declarations=[tool])],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode="ANY")
        ),
    )


def reasoning_config(preferences, *, state_enabled=False):
    declarations = [
        types.FunctionDeclaration(
            name=TOOL_NAME,
            description=(
                'Report what to say this turn ("" for nothing). Call this every turn '
                'instead of speaking or replying with text.'
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {"speech": {"type": "string"}},
                "required": ["speech"],
            },
        ),
        types.FunctionDeclaration(
            name=PREFERENCE_TOOL_NAME,
            description=(
                'Save an interaction preference supported by conversation '
                'or feedback. Reuse an existing key when revising it.'
            ),
            parameters_json_schema=PREFERENCE_PARAMETERS,
        ),
    ]
    if state_enabled:
        declarations.append(types.FunctionDeclaration(
            name=STATE_TOOL_NAME,
            description=(
                "Preserve story decisions, proposals, questions, and stage progress. "
                "Keep suggestions tentative until participants adopt them."
            ),
            parameters_json_schema=STATE_PARAMETERS,
        ))
    return types.GenerateContentConfig(
        system_instruction=preferences_system_instruction(SYSTEM_PROMPT, preferences),
        tools=[types.Tool(function_declarations=declarations)],
    )


def preferences_system_instruction(system_prompt, preferences):
    return (
        system_prompt
        + '\n\nInferred interaction preferences for this session:\n'
        + json.dumps(preferences, ensure_ascii=False)
    )
