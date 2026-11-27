"""Control barrier functions of the obstacles, used as reward terms and as a safety filter.

- `barrier.py` defines the barrier h = d - r_safe of the obstacles once, and every part evaluates it
  with its own safety margin.
- `model.py` reads the acceleration model of the drone from its `so_rpy` parameters and converts
  commands into the accelerations they settle at and back.
- `constraints.py` turns the barrier into linear constraints on the commanded acceleration, of
  order 2 or of order 3 with the attitude lag, and rates a command against the constraints of the
  nearest obstacles (`check_command`).
- `filter.py` replaces unsafe commands by the closest safe ones.
- `reward.py` adds the barrier reward terms.

A reward term on the barrier conditions of a command takes `check_command` with its own rates and
order: `CommandCheck.violation` is the sum of the violated constraints, zero for a safe command.
"""
