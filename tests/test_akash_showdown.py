from scripts.train_akash_showdown import logging_step, step_keeps_update


def test_logging_and_update_rules():
    assert logging_step(1, True)
    assert logging_step(50, True)
    assert logging_step(10, True)
    assert not logging_step(2, True)
    assert logging_step(2, False)
    assert step_keeps_update(True, True)
    assert not step_keeps_update(False, True)
    assert not step_keeps_update(True, False)


if __name__ == "__main__":
    test_logging_and_update_rules()
    print("ok")
