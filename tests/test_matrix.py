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


@pytest.mark.filterwarnings("ignore:.*found in sys.modules after import of package.*:RuntimeWarning")
def test_every_planned_argv_is_accepted_without_executing_a_stage(monkeypatch, tmp_path):
    """Stop at the real argument parser, before any scene, motion or sensor I/O."""
    import argparse
    import runpy

    class Parsed(Exception):
        pass

    env = {}
    parse = argparse.ArgumentParser.parse_args

    def parse_and_stop(parser, *args, **kwargs):
        values = parse(parser, *args, **kwargs)
        raise Parsed(vars(values))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_and_stop)
    run, comparison, root = [tmp_path / s for s in ("first run", "measurements", "source")]
    for name, command in commands(run, comparison, root):
        _, _, module, *argv = command
        monkeypatch.setattr(sys, "argv", [module, *argv])
        with pytest.raises(Parsed) as done:
            runpy.run_module(module, run_name="__main__")
        env[name] = done.value.args[0]
        cfg = env[name]
        if "workers" in cfg:
            assert cfg["workers"] == 6, name
        if "root" in cfg:
            assert cfg["root"] == root, name
        if "run" in cfg:
            assert cfg["run"] == run, name
    assert len(env) == 32 and not list(tmp_path.iterdir())
    assert env["thresholds"]["folder"] == env["quality"]["out"]
    assert env["fusion"]["previous"] == env["pairedA1"]["tag"]
    assert env["fusion035"]["mu"] == 0.35
    assert env["fusion_cold"]["previous"] is None
    assert env["report"]["previous"] == "v3"
    assert env["quality"]["tag"] == "v3"
    assert env["draw"]["comparison"] == env["scene"]["out"]
    assert env["draw"]["tag"] == "fusion"
