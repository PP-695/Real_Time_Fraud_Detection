from kafka.structs import TopicPartition

from common.kafka_utils import OffsetTracker

TP = TopicPartition("ground_truth", 0)


def committed(tracker):
    out = tracker.commit_offsets()
    tracker.mark_committed(out)
    return {tp: om.offset for tp, om in out.items()}


def test_commit_waits_for_oldest_unfinished_offset():
    t = OffsetTracker()
    for off in (10, 11, 12):
        t.track(TP, off)
    t.done(TP, 10)
    t.done(TP, 12)  # 11 is still waiting for its prediction
    assert committed(t) == {TP: 11}
    t.done(TP, 11)
    assert committed(t) == {TP: 13}
    assert committed(t) == {}  # nothing new -> no redundant commit


def test_unassigned_partitions_are_forgotten():
    t = OffsetTracker()
    other = TopicPartition("ground_truth", 1)
    t.track(TP, 0)
    t.track(other, 0)
    t.forget_unassigned({TP})
    assert set(t.commit_offsets()) == {TP}
