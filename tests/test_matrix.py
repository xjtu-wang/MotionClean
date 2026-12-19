import sys
from pathlib import Path

import pytest

from motionclean.matrix import commands, main, steps

R, C, H = map(Path, ("runs/fresh", "runs/compare", "dummy/root with spaces"))


def test_handoff_all_modules_and_resume(monkeypatch, capsys):
    order = list(steps(R, C, H, 2))
    cmds = dict(commands(R, C, H, 2))
    assert len(order) == len(cmds)
    assert list(cmds)[-1] == "draw"
    for argv in cmds.values():
        mod = argv[2]
        assert mod == "motionclean" or Path(mod.replace(".", "/") + ".py").is_file()
    assert list(dict(commands(R, C, H, 2, "fusion", "verify-fusion"))) == ["fusion", "verify-fusion"]
    for a, b in [("unknown", "draw"), ("fast", "scene")]:
        with pytest.raises(ValueError):
            list(commands(R, C, H, 3, a, b))
    with pytest.raises(ValueError):
        list(commands(R, R, H))
    monkeypatch.setattr(sys, "argv", ["matrix", str(R), str(C), "--show", "--root", str(H)])

    def no_execution(*args, **kwargs):
        raise AssertionError("unexpected execution")

    monkeypatch.setattr("subprocess.run", no_execution)
    main()
    msg = capsys.readouterr().out
    assert "motionclean.study hold 'dummy/root with spaces'" in msg
    assert "motionclean.assess" not in msg
    assert "motionclean.replay_check" in msg
    assert "motionclean.public_results" not in msg
