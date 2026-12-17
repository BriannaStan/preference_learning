from py_trees.behaviours import Running
from py_trees.common import ParallelPolicy, Status
from py_trees.composites import Parallel, Selector, Sequence

from .events import AbortWhenFlagged, BargeInMonitor, ResetWhenFlagged
from .say import SpeakActionClient
from .trees import TreeRunner
from .turn import FlagCondition, TurnSubscriber


def build_speech_branch():
    selector = Selector(
        name="SpeechBranch",
        memory=True,
        children=[
            FlagCondition("IsCancel?", "/turn/cancel_speech", True),
            FlagCondition("IsSilent?", "/turn/speech", ""),
            SpeakActionClient("/turn/speech"),
        ],
    )
    return AbortWhenFlagged(selector, flag_key="/turn/barge_in")


def build_tree():
    turn_sequence = Sequence(
        name="ActiveTurn",
        memory=True,
        children=[
            FlagCondition("HasTurn?", "/turn/event", True),
            ResetWhenFlagged(build_speech_branch(), flag_key="/turn/event"),
        ],
    )
    dispatcher = Selector(
        name="Dispatcher",
        memory=False,
        children=[turn_sequence, Running(name="Standby")],
    )
    return Parallel(
        name="SpeechRoot",
        policy=ParallelPolicy.SuccessOnAll(synchronise=False),
        children=[
            TurnSubscriber(busy_check=lambda: turn_sequence.status == Status.RUNNING),
            BargeInMonitor(),
            dispatcher,
        ],
    )


def main():
    TreeRunner(build_tree()).spin()
