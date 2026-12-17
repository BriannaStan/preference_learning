
def transcript(dialogue):
    assistant = dialogue[0]["speaker"]
    lines = []
    action = None
    for event in dialogue:
        minutes, seconds = divmod(int(event["timestamp"]), 60)
        if "positive" in event:
            line = "A participant pressed " + ("+" if event["positive"] else "-")
        elif event.get("silent"):
            line = f"{assistant}: (silent)"
            action = f"{assistant} stayed silent this turn."
        else:
            speaker = event["speaker"]
            recipient = event.get("addressee") or "both"
            text = event["text"]
            line = f"{speaker} (to {recipient}): {text}"
            if speaker == assistant:
                action = f'{assistant} said (to {recipient}): "{text}"'
        lines.append(f"[{minutes}:{seconds:02d}] {line}")

    return "\n".join(lines), action


def public_context(prompts, dialogue):
    history, action = transcript(dialogue)
    return prompts["forecast"] + "\n" + history, action


def interaction_log(prompts, dialogue, preferences):
    context, action = public_context(prompts, dialogue)
    rules = "\n".join(f"- {p.value}" for p in preferences)
    return prompts["interaction_log"].format(
        context=context,
        rules=rules or prompts["empty_preferences"],
        action=action,
    )
