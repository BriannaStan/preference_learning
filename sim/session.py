from sim.behavior import Judgment
from sim.conversation import Conversation
from sim.participant import Participant
from sim.providers import open_provider
from sim.reference_actors import ReferenceParticipant, ReferenceRobot
from sim.robot import Robot
from sim.scenario import select_targets
from sim.turns import TurnSelector


def rate_scripted_action(participant, provider, conversation, targets):
    index = conversation.round_index
    if index == 0:
        check = participant.get("opening_check")
    else:
        check = participant["script"][index - 1].get("reply_check")

    if check is None or check["target"] not in targets:
        return None

    action = conversation.robot_actions[-1]
    if action["action"] in check["by_action"]:
        return check["by_action"][action["action"]]

    data = {
        "preference": targets[check["target"]],
        "situation": check["situation"],
        "text": action["text"],
    }
    rating = provider.generate(participant["system_prompt"], data, Judgment)
    if rating.verdict == "unassessed":
        return None
    return rating.verdict == "credit"


def run_session(config, robot_provider, participant_provider, accepted=(), *, learner=None):
    conversation = Conversation(
        config["scenario"],
        config.get("min_duration_seconds"),
        stage_clock=config.get("stage_clock", False),
    )
    targets = select_targets(config)
    script = config["participant"].get("script")
    actor_format = config.get("actor_format", "structured")
    if actor_format == "reference":
        robot = ReferenceRobot(robot_provider, config["robot"])
        participant_type = ReferenceParticipant
    elif actor_format == "structured":
        robot = Robot(robot_provider, config["robot"]["system_prompt"])
        participant_type = Participant
    else:
        raise ValueError(f"Unknown actor format: {actor_format}")

    if script is None:
        selector = TurnSelector(
            config["turn_policy"], config["seed"], turn_choices=config.get("turn_choices")
        )
        prompt = config["participant"]["system_prompt"]
        participants = {}
        for name in config["scenario"]["participants"]:
            participants[name] = participant_type(name, participant_provider, prompt, targets)

    while not conversation.is_over():
        preferences = learner.preferences if learner is not None else accepted
        turn = robot.act(conversation, preferences)
        conversation.robot_turn(turn.text, turn.addressee, turn.stage)

        if script is not None:
            index = conversation.round_index
            if index == len(script) or conversation.is_over():
                break

            line = script[index]
            feedback = rate_scripted_action(
                config["participant"], participant_provider, conversation, targets
            )
            conversation.participant_turn(
                line["speaker"], line["text"], feedback=feedback, addressee=line["addressee"]
            )
        else:
            name = selector.choose(conversation)
            if name is None:
                break

            reply = participants[name].act(conversation)
            feedback = reply.feedback
            conversation.participant_turn(
                name,
                reply.text,
                feedback=feedback,
                finished=reply.finished,
                addressee=reply.addressee,
            )

        if learner is not None and feedback is not None:
            learner.update(conversation.events, public_log=conversation.public_log)

    return conversation, targets


def role_config(config, role):
    settings = config[role].copy()
    settings["sample_id"] = config.get("sample_id", 1)
    settings["cache_only"] = config.get("cache_only", False)
    return settings


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    from sim.run_files import save_run, write_json

    source = Path(sys.argv[1])
    raw = source.read_bytes()
    config = json.loads(raw)

    robot = role_config(config, "robot")
    participant = role_config(config, "participant")

    with (
        open_provider(robot) as robot_provider,
        open_provider(participant) as participant_provider,
    ):
        conversation, targets = run_session(config, robot_provider, participant_provider)

    run_dir = save_run(source, raw, conversation.events)
    write_json(run_dir / "targets.json", targets)
    write_json(run_dir / "robot_actions.json", conversation.robot_actions)

    print("Run directory:", run_dir)
    print("Rounds", conversation.round_index)
    print("Events", len(conversation.events))
    print("Elapsed seconds", conversation.elapsed)
